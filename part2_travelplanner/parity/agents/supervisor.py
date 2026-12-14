"""C3/C4 - supervisor hub. An LLM supervisor routes work to the four specialists,
then the planner drafts; during review the planner can request more options
(NEED <role>: ...), which the hub relays back to that specialist.

C4 (`supervisor_verify`) is the same graph with a verification step on every
specialist hand-off: an LLM verifier with the specialist's tools, or the
zero-token deterministic guardrail ablation.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .. import SPECIALISTS
from ..budget import BudgetExhausted
from ..prompts import PLANNER_SYSTEM, REVIEW_PROMPT, SUPERVISOR_SYSTEM, specialist_system
from ..schema import extract_json
from .core import EpisodeContext, accept_reply, draft_from_notes, finalize, is_final, parse_need, run_specialist

MAX_DECISIONS = 8


class SupState(TypedDict, total=False):
    next: str
    instruction: str
    decisions: int
    round: int
    done: bool
    need_role: str | None
    need_text: str


def build_supervisor(ctx: EpisodeContext):
    s = ctx.settings
    q = ctx.task.query

    def supervisor(state: SupState) -> SupState:
        decisions = state.get("decisions", 0) + 1
        remaining = [r for r in SPECIALISTS if r not in ctx.notes]
        if decisions > MAX_DECISIONS:
            return {"next": "planner", "instruction": "", "decisions": decisions}
        notes = "\n\n".join(ctx.notes[r] for r in SPECIALISTS if r in ctx.notes) or "(none yet)"
        msgs = [
            SystemMessage(content=SUPERVISOR_SYSTEM),
            HumanMessage(
                content=f"Request: {q}\n\nAlready reported: {[r for r in SPECIALISTS if r in ctx.notes] or 'none'}. "
                f"Not yet asked: {remaining or 'none'}.\n\nFindings so far:\n{notes}"
            ),
        ]
        try:
            ai = ctx.llm.call(msgs, role="supervisor", phase="route", max_tokens=s.route_max_out)
        except BudgetExhausted:
            ctx.stop_reason = "budget"
            return {"next": "planner", "instruction": "", "decisions": decisions}
        data = extract_json(ai.content) if isinstance(ai.content, str) else None
        nxt = str((data or {}).get("next", "")).strip().lower() if isinstance(data, dict) else ""
        instr = str((data or {}).get("instruction", "")) if isinstance(data, dict) else ""
        valid = set(SPECIALISTS) | {"planner"}
        overridden = False
        if nxt not in valid or (nxt in SPECIALISTS and nxt in ctx.notes and remaining):
            nxt, overridden = (remaining[0] if remaining else "planner"), True
        elif nxt in SPECIALISTS and nxt in ctx.notes:
            nxt, overridden = "planner", True  # no blind repeats during gathering
        ctx.event("route", next=nxt, overridden=overridden)
        return {"next": nxt, "instruction": instr, "decisions": decisions}

    def specialist(role: str):
        def node(state: SupState) -> SupState:
            user = f"Request: {q}\n\nSupervisor instruction: {state.get('instruction') or 'Do your part for this trip.'}\n\n"
            if role != "transport" and "transport" in ctx.notes:
                user += f"Route and transport findings:\n{ctx.notes['transport']}\n\n"
            user += f"Do your part now ({role})."
            ctx.notes[role] = run_specialist(ctx, role, specialist_system(role), user)
            return {}

        return node

    def planner(state: SupState) -> SupState:
        p = draft_from_notes(ctx, PLANNER_SYSTEM, "Specialist findings (collected by the supervisor):")
        return {"round": 0, "done": p is None, "need_role": None}

    def review(state: SupState) -> SupState:
        r = state["round"] + 1
        ctx.planner_messages.append(HumanMessage(content=REVIEW_PROMPT["supervisor"]))
        try:
            ai = ctx.llm.call(
                ctx.planner_messages,
                role="planner",
                phase="review",
                max_tokens=s.plan_max_out,
                min_tokens=s.plan_min_out,
            )
        except BudgetExhausted:
            ctx.stop_reason = "budget"
            return {"round": r, "done": True}
        ctx.planner_messages.append(ai)
        text = ai.content if isinstance(ai.content, str) else ""
        if is_final(text):
            ctx.stop_reason = "final"
            return {"round": r, "done": True}
        need = parse_need(text)
        if need and extract_json(text) is None:
            ctx.event("need", role=need[0], text=need[1][:200])
            return {"round": r, "need_role": need[0], "need_text": need[1]}
        _, st = accept_reply(ctx, ctx.planner_messages, "planner", r, "planner")
        return {"round": r, "done": st == "budget", "need_role": None}

    def redo(state: SupState) -> SupState:
        role, ask = state["need_role"], state.get("need_text", "")
        user = f"Request: {q}\n\nThe planner needs more options: {ask}\n\nYour earlier findings:\n{ctx.notes.get(role, '(none)')}\n\n"
        if role != "transport" and "transport" in ctx.notes:
            user += f"Route and transport findings:\n{ctx.notes['transport']}\n\n"
        user += f"Do your part now ({role})."
        ctx.notes[role] = run_specialist(ctx, role, specialist_system(role), user)
        ctx.planner_messages.append(
            HumanMessage(
                content=f"Updated findings from {role}:\n{ctx.notes[role]}\n\nRevise the plan with these options. "
                "Reply with the corrected complete plan JSON."
            )
        )
        try:
            ctx.planner_messages.append(
                ctx.llm.call(
                    ctx.planner_messages,
                    role="planner",
                    phase="revise",
                    max_tokens=s.plan_max_out,
                    min_tokens=s.plan_min_out,
                )
            )
        except BudgetExhausted:
            ctx.stop_reason = "budget"
            return {"done": True, "need_role": None}
        _, st = accept_reply(ctx, ctx.planner_messages, "planner", state["round"], "planner")
        return {"done": st == "budget", "need_role": None}

    def after_supervisor(state: SupState) -> str:
        return state["next"]

    def after_review(state: SupState) -> str:
        if state.get("done") or not ctx.snapshots:
            return "finalize"
        if state.get("need_role"):
            return "redo"
        return "finalize" if state.get("round", 0) >= s.refine_rounds else "review"

    def fin(state: SupState) -> SupState:
        finalize(ctx, ctx.planner_messages, PLANNER_SYSTEM)
        ctx.stop_reason = ctx.stop_reason or "rounds"
        return {}

    g = StateGraph(SupState)
    g.add_node("supervisor", supervisor)
    for role in SPECIALISTS:
        g.add_node(role, specialist(role))
        g.add_edge(role, "supervisor")
    g.add_node("planner", planner)
    g.add_node("review", review)
    g.add_node("redo", redo)
    g.add_node("finalize", fin)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor, list(SPECIALISTS) + ["planner"])
    g.add_conditional_edges("planner", after_review, ["review", "redo", "finalize"])
    g.add_conditional_edges("review", after_review, ["review", "redo", "finalize"])
    g.add_conditional_edges("redo", after_review, ["review", "redo", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
