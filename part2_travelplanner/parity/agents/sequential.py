"""C2 - fixed pipeline: transport -> stay -> dining -> sights -> planner (+ planner self-review).

This is the reference TripMate topology (a linear LangGraph chain), rebuilt on
the shared sandbox tools so it can be scored. Each specialist sees the
findings of the ones before it; nobody can send work back upstream.
"""

from __future__ import annotations

import itertools
from typing import TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from .. import SPECIALISTS
from ..budget import BudgetExhausted
from ..prompts import PLANNER_SYSTEM, REVIEW_PROMPT, specialist_system
from .core import EpisodeContext, accept_reply, draft_from_notes, finalize, is_final, run_specialist


class SeqState(TypedDict, total=False):
    round: int
    done: bool


def build_sequential(ctx: EpisodeContext):
    s = ctx.settings

    def specialist(role: str):
        def node(state: SeqState) -> SeqState:
            prior = "\n\n".join(ctx.notes[r] for r in SPECIALISTS if r in ctx.notes)
            user = f"Request: {ctx.task.query}\n\n"
            if prior:
                user += f"Findings so far from your teammates:\n{prior}\n\n"
            user += f"Do your part now ({role})."
            ctx.notes[role] = run_specialist(ctx, role, specialist_system(role), user)
            return {}

        return node

    def plan(state: SeqState) -> SeqState:
        p = draft_from_notes(ctx, PLANNER_SYSTEM, "Specialist findings:")
        return {"round": 0, "done": p is None}

    def review(state: SeqState) -> SeqState:
        r = state["round"] + 1
        ctx.planner_messages.append(HumanMessage(content=REVIEW_PROMPT["sequential"]))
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
        if is_final(ai.content):
            ctx.stop_reason = "final"
            return {"round": r, "done": True}
        _, st = accept_reply(ctx, ctx.planner_messages, "planner", r, "planner")
        return {"round": r, "done": st == "budget"}

    def route(state: SeqState) -> str:
        if state.get("done") or not ctx.snapshots or state.get("round", 0) >= s.refine_rounds:
            return "finalize"
        return "review"

    def fin(state: SeqState) -> SeqState:
        finalize(ctx, ctx.planner_messages, PLANNER_SYSTEM)
        ctx.stop_reason = ctx.stop_reason or "rounds"
        return {}

    g = StateGraph(SeqState)
    for role in SPECIALISTS:
        g.add_node(role, specialist(role))
    g.add_node("plan", plan)
    g.add_node("review", review)
    g.add_node("finalize", fin)
    g.add_edge(START, SPECIALISTS[0])
    for a, b in itertools.pairwise(SPECIALISTS):
        g.add_edge(a, b)
    g.add_edge(SPECIALISTS[-1], "plan")
    g.add_conditional_edges("plan", route, ["review", "finalize"])
    g.add_conditional_edges("review", route, ["review", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
