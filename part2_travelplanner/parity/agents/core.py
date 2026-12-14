"""Shared agent primitives. Every topology is wired from these same pieces.

Fairness contract: one ReAct loop, one plan-drafting routine, one review
prompt family and one finalization rule - only the LangGraph wiring differs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from ..budget import BudgetExhausted, TokenLedger
from ..data import Task
from ..faults import FaultInjector
from ..llm import LLMGateway
from ..prompts import FINALIZE_PROMPT, REPAIR_PROMPT, VERIFIER_SYSTEM
from ..schema import parse_plan
from ..tools import ToolGateway

FINDING_LINE = re.compile(r"^-\s.+", re.M)
NEED_RE = re.compile(r"NEED\s+(transport|stay|dining|sights)\s*:\s*(.+)", re.I)


@dataclass
class Settings:
    refine_rounds: int = 3
    specialist_steps: int = 6
    single_steps: int = 24  # = 4 specialists x 6, so tool-step headroom is equal
    review_steps: int = 6
    verify_steps: int = 4
    step_max_out: int = 1024
    plan_max_out: int = 4096
    plan_min_out: int = 1500  # a plan call needs at least this much output room, else finalize
    route_max_out: int = 300
    verify: str = "none"  # none | llm | guardrail


@dataclass
class EpisodeContext:
    task: Task
    llm: LLMGateway
    tools: ToolGateway
    ledger: TokenLedger
    settings: Settings
    faults: FaultInjector
    condition: str
    snapshots: list = field(default_factory=list)
    events: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    final_plan: list | None = None
    stop_reason: str = ""
    planner_messages: list = field(default_factory=list)

    def event(self, kind: str, **kw) -> None:
        self.events.append({"event": kind, "tokens": self.ledger.used, **kw})

    def snapshot(self, plan: list[dict], round_: int, source: str) -> None:
        self.snapshots.append({"round": round_, "tokens": self.ledger.used, "source": source, "plan": plan})


# --------------------------------------------------------------------- ReAct
def react(
    ctx: EpisodeContext,
    role: str,
    messages: list[BaseMessage],
    tool_role: str,
    max_steps: int,
    phase: str,
    max_out: int,
) -> str:
    """Tool-calling loop (mutates `messages`). Returns 'answer' | 'budget' | 'max_steps'."""
    tools = ctx.tools.tools_for(tool_role)
    for _ in range(max_steps):
        try:
            ai = ctx.llm.call(messages, role=role, phase=phase, tools=tools, max_tokens=max_out)
        except BudgetExhausted:
            return "budget"
        messages.append(ai)
        if not ai.tool_calls:
            return "answer"
        for tc in ai.tool_calls:
            out = ctx.tools.execute(tool_role, tc["name"], tc.get("args") or {})
            messages.append(ToolMessage(content=out, tool_call_id=tc["id"], name=tc["name"]))
    return "max_steps"


def last_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and isinstance(m.content, str) and m.content.strip():
            return m.content
    return ""


def tool_digest(messages: list[BaseMessage], max_chars: int) -> str:
    """Deterministic, zero-token fallback: the most recent tool outputs, newest first, within a char cap."""
    parts, total = [], 0
    for m in reversed(messages):
        if isinstance(m, ToolMessage) and not str(m.content).startswith(("Error", "No ")):
            text = str(m.content)
            if total + len(text) > max_chars:
                break
            parts.append(text)
            total += len(text)
    return "\n".join(reversed(parts))


# ----------------------------------------------------------------- plans
def accept_reply(
    ctx: EpisodeContext, messages: list[BaseMessage], role: str, round_: int, source: str, tool_role: str | None = None
) -> tuple[list | None, str]:
    """Parse the last reply as a plan; one repair attempt (counted in budget). Returns (plan, status)."""
    text = last_text(messages)
    plan, err = parse_plan(text, ctx.task.days)
    if plan is None and err:
        messages.append(HumanMessage(content=REPAIR_PROMPT.format(error=err)))
        try:
            if tool_role:
                status = react(ctx, role, messages, tool_role, 2, "repair", ctx.settings.plan_max_out)
                if status != "answer":
                    return None, status
            else:
                messages.append(
                    ctx.llm.call(
                        messages,
                        role=role,
                        phase="repair",
                        max_tokens=ctx.settings.plan_max_out,
                        min_tokens=ctx.settings.plan_min_out,
                    )
                )
        except BudgetExhausted:
            return None, "budget"
        plan, err = parse_plan(last_text(messages), ctx.task.days)
    if plan is not None:
        ctx.snapshot(plan, round_, source)
        return plan, "ok"
    ctx.event("invalid_plan", role=role, error=err)
    return None, "invalid"


def draft_from_notes(ctx: EpisodeContext, system: str, header: str) -> list | None:
    """Planner draft (round 0) from the specialists' findings."""
    notes = "\n\n".join(f"{ctx.notes[r]}" for r in ("transport", "stay", "dining", "sights") if ctx.notes.get(r))
    ctx.planner_messages = [
        SystemMessage(content=system),
        HumanMessage(content=f"Request: {ctx.task.query}\n\n{header}\n\n{notes or '(no findings were returned)'}"),
    ]
    try:
        ctx.planner_messages.append(
            ctx.llm.call(
                ctx.planner_messages,
                role="planner",
                phase="plan",
                max_tokens=ctx.settings.plan_max_out,
                min_tokens=ctx.settings.plan_min_out,
            )
        )
    except BudgetExhausted:
        ctx.stop_reason = "budget"
        return None
    plan, _ = accept_reply(ctx, ctx.planner_messages, "planner", 0, "planner")
    return plan


def finalize(ctx: EpisodeContext, messages: list[BaseMessage] | None = None, system: str | None = None) -> None:
    """Use the newest valid snapshot; otherwise one last drafting call from the reserve."""
    if ctx.snapshots:
        ctx.final_plan = ctx.snapshots[-1]["plan"]
        return
    if messages and system:
        budget_chars = int(max(ctx.ledger.remaining - ctx.settings.plan_max_out - 600, 0) * 3.2)
        info = tool_digest(messages, budget_chars) or "\n\n".join(ctx.notes.values())
        msgs = [
            SystemMessage(content=system),
            HumanMessage(content=f"Request: {ctx.task.query}\n\nInformation gathered:\n{info}\n\n{FINALIZE_PROMPT}"),
        ]
        try:
            msgs.append(
                ctx.llm.call(
                    msgs,
                    role="finalizer",
                    phase="finalize",
                    max_tokens=ctx.settings.plan_max_out,
                    use_reserve=True,
                    min_tokens=ctx.settings.plan_min_out,
                )
            )
            plan, _ = parse_plan(last_text(msgs), ctx.task.days)
            if plan is not None:
                ctx.snapshot(plan, -1, "finalize")
                ctx.final_plan = plan
                return
        except BudgetExhausted:
            pass
    ctx.final_plan = None
    ctx.stop_reason = ctx.stop_reason or "no_plan"


# ------------------------------------------------------------ specialists
def run_specialist(ctx: EpisodeContext, role: str, system: str, user: str) -> str:
    msgs: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=user)]
    status = react(ctx, role, msgs, role, ctx.settings.specialist_steps, "gather", ctx.settings.step_max_out)
    note = last_text(msgs) if status == "answer" else ""
    if not FINDING_LINE.search(note or ""):
        # zero-token fallback so a budget/step stop still hands over what was found
        digest = tool_digest(msgs, 2500)
        note = (note + "\n" if note else "") + digest
    header = f"FINDINGS ({role})"
    if not note.lstrip().startswith("FINDINGS"):
        note = f"{header}\n{note}"
    ctx.event("specialist_done", role=role, status=status, lines=len(FINDING_LINE.findall(note)))
    note = ctx.faults.on_note(role, note)
    if ctx.settings.verify == "llm":
        note = verify_llm(ctx, role, note)
    elif ctx.settings.verify == "guardrail":
        note = verify_guardrail(ctx, note)
    return note


def verify_llm(ctx: EpisodeContext, role: str, note: str) -> str:
    msgs: list[BaseMessage] = [
        SystemMessage(content=VERIFIER_SYSTEM),
        HumanMessage(content=f"Request: {ctx.task.query}\n\nFindings to verify:\n{note}"),
    ]
    status = react(ctx, "verifier", msgs, role, ctx.settings.verify_steps, "verify", ctx.settings.step_max_out)
    checked = last_text(msgs) if status == "answer" else ""
    ctx.event("verified", role=role, status=status)
    return checked if FINDING_LINE.search(checked or "") else note


def verify_guardrail(ctx: EpisodeContext, note: str) -> str:
    """Deterministic ablation: drop finding lines whose entity is not in the sandbox (0 tokens)."""
    kept = []
    sb = ctx.tools.sb
    for line in note.split("\n"):
        if not line.startswith("- "):
            kept.append(line)
            continue
        m = re.match(r"^-\s(?:Flight\s)?(F\d{7})", line)
        if m:
            if sb.flight_by_number(m.group(1)):
                kept.append(line)
            continue
        m = re.match(r"^-\s(.+?),\s*([^,|]+?)\s*\|", line) or re.match(r"^-\s(.+),\s*([^,|]+?)\s*$", line)
        if not m or line.startswith(("- Self-driving", "- Taxi")):
            kept.append(line)
            continue
        name, city = m.group(1).strip(), m.group(2).strip()
        if any(sb.entity_exists(k, name, city) for k in ("accommodation", "restaurant", "attraction")):
            kept.append(line)
    ctx.event("guardrail", dropped=len(note.split("\n")) - len(kept))
    return "\n".join(kept)


def parse_need(text: str) -> tuple[str, str] | None:
    m = NEED_RE.search(text or "")
    return (m.group(1).lower(), m.group(2).strip()) if m else None


def is_final(text: str) -> bool:
    """Reviewer accepted its plan: the word FINAL and no new plan JSON."""
    from ..schema import extract_json

    return bool(re.search(r"\bFINAL\b", text or "")) and extract_json(text) is None
