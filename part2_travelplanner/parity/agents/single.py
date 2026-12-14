"""C1 - single agent with all tools + self-refinement up to the shared token cap.

Addresses Prof. Rad's feedback: the baseline is not limited to one pass. It
gathers, drafts, then reviews/revises (with tool access) for up to
`refine_rounds` rounds or until the budget governor stops it - the same cap
every multi-agent condition gets.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from ..prompts import PLANNER_SYSTEM, REVIEW_PROMPT, SINGLE_SYSTEM
from .core import EpisodeContext, accept_reply, finalize, is_final, last_text, react


class SingleState(TypedDict, total=False):
    round: int
    done: bool


def build_single(ctx: EpisodeContext):
    s = ctx.settings
    msgs = [SystemMessage(content=SINGLE_SYSTEM), HumanMessage(content=f"Request: {ctx.task.query}")]

    def gather(state: SingleState) -> SingleState:
        status = react(ctx, "single", msgs, "single", s.single_steps, "gather", s.plan_max_out)
        ctx.event("gather_done", role="single", status=status)
        if status != "answer":
            ctx.stop_reason = status
            return {"round": 0, "done": True}
        _, st = accept_reply(ctx, msgs, "single", 0, "single", tool_role="single")
        return {"round": 0, "done": st == "budget"}

    def review(state: SingleState) -> SingleState:
        r = state["round"] + 1
        msgs.append(HumanMessage(content=REVIEW_PROMPT["single"]))
        status = react(ctx, "single", msgs, "single", s.review_steps, "review", s.plan_max_out)
        if status != "answer":
            ctx.stop_reason = status
            return {"round": r, "done": True}
        if is_final(last_text(msgs)):
            ctx.stop_reason = "final"
            return {"round": r, "done": True}
        _, st = accept_reply(ctx, msgs, "single", r, "single", tool_role="single")
        return {"round": r, "done": st == "budget"}

    def route(state: SingleState) -> str:
        if state.get("done") or not ctx.snapshots or state.get("round", 0) >= s.refine_rounds:
            return "finalize"
        return "review"

    def fin(state: SingleState) -> SingleState:
        finalize(ctx, msgs, PLANNER_SYSTEM)
        ctx.stop_reason = ctx.stop_reason or "rounds"
        return {}

    g = StateGraph(SingleState)
    g.add_node("gather", gather)
    g.add_node("review", review)
    g.add_node("finalize", fin)
    g.add_edge(START, "gather")
    g.add_conditional_edges("gather", route, ["review", "finalize"])
    g.add_conditional_edges("review", route, ["review", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
