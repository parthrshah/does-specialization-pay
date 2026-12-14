"""
core/graphs.py
==============
The three architectures compared in the project, all using the same agents,
prompts, tool data and model:

  1. build_pipeline_graph() - SEQUENTIAL PIPELINE (your existing design)
        flight -> hotel -> weather -> itinerary -> final

  2. build_hub_graph() - SUPERVISOR HUB (new, for RQ2)
        Every agent reports back to a supervisor. The supervisor decides which
        specialist works next and, once a plan exists, REVIEWS it and may send
        one agent back with feedback. One review = one "coordination round".

  3. run_single_agent() - SINGLE AGENT (new, baseline for RQ1)
        One LLM gets all the tool data, writes the whole plan, then checks and
        revises it while it still has token budget left (equal compute).
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from core import prompts
from core.agents import AGENT_FUNCTIONS, hotel_block, weather_block
from core.context import RunContext, get_ctx
from core.json_utils import extract_json

SPECIALISTS = ["flight_agent", "hotel_agent", "weather_agent"]
ALL_AGENTS = SPECIALISTS + ["itinerary_agent", "final_agent"]


# ======================================================================
# Shared state
# ======================================================================
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]   # chat history (web app)
    user_query: str
    tool_data: dict          # raw tool outputs: airports, airlines, hotels{city}, weather{city}
    flight_results: str      # Flight Agent output (JSON text)
    hotel_results: str       # Hotel Agent output (JSON text)
    weather_results: str     # Weather Agent output (JSON text)
    itinerary: str           # Itinerary Agent output (Markdown)
    final_plan: str          # Final Agent output (JSON summary + Markdown)
    done: list               # which agents have finished (hub uses this)
    next: str                # hub: who runs next
    round: int               # hub: review rounds used so far
    finished: bool           # hub: supervisor accepted the plan
    feedback: dict           # hub: {agent_name: feedback sentence}


def initial_state(user_query: str, tool_data: dict) -> dict:
    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query, "tool_data": tool_data,
        "flight_results": "", "hotel_results": "", "weather_results": "",
        "itinerary": "", "final_plan": "",
        "done": [], "next": "", "round": 0, "finished": False, "feedback": {},
    }


# ======================================================================
# 1. Sequential pipeline (existing design)
# ======================================================================
def build_pipeline_graph(checkpointer=None):
    graph = StateGraph(TravelState)
    for name in ALL_AGENTS:
        graph.add_node(name, AGENT_FUNCTIONS[name])
    graph.add_edge(START, "flight_agent")
    graph.add_edge("flight_agent", "hotel_agent")
    graph.add_edge("hotel_agent", "weather_agent")
    graph.add_edge("weather_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_agent")
    graph.add_edge("final_agent", END)
    return graph.compile(checkpointer=checkpointer)


# ======================================================================
# 2. Supervisor hub (RQ2)
# ======================================================================
SUPERVISOR_EST_TOKENS = 700   # rough cost of one routing decision
REVIEW_EST_TOKENS = 3500      # rough cost of one plan review


def _allowed_next(done: set) -> list:
    """Which agents may run now, respecting data dependencies:
    the itinerary needs all 3 specialists; the final agent needs the itinerary."""
    pending = [a for a in SPECIALISTS if a not in done]
    if pending:
        return pending
    if "itinerary_agent" not in done:
        return ["itinerary_agent"]
    if "final_agent" not in done:
        return ["final_agent"]
    return []


def supervisor_node(state, config):
    ctx = get_ctx(config)
    tracker = ctx.llm.tracker
    allowed = _allowed_next(set(state.get("done") or []))

    # Everything is done -> review the plan, or stop
    if not allowed:
        revision_cost = REVIEW_EST_TOKENS + tracker.agent_tokens("final_agent") + tracker.agent_tokens("itinerary_agent")
        if not state.get("finished") and state.get("round", 0) < ctx.max_rounds and tracker.can_afford(revision_cost):
            return {"next": "review"}
        return {"next": END}

    # Only one option -> no need to spend tokens asking the LLM
    if len(allowed) == 1:
        ctx.routing_log.append({"choice": allowed[0], "by": "rule"})
        return {"next": allowed[0]}

    # Several options -> ask the supervisor LLM (if budget allows)
    choice = allowed[0]
    by = "default"
    if tracker.can_afford(SUPERVISOR_EST_TOKENS):
        user = prompts.fill(prompts.SUPERVISOR_USER, query=state["user_query"],
                            done=", ".join(state.get("done") or []) or "nothing yet",
                            allowed=", ".join(allowed))
        answer = extract_json(ctx.llm.call("supervisor", prompts.SUPERVISOR_SYSTEM, user, 60)) or {}
        if answer.get("next") in allowed:
            choice, by = answer["next"], "llm"
        else:
            by = "fallback"     # LLM gave an invalid name -> use the default order
    ctx.routing_log.append({"choice": choice, "by": by})
    return {"next": choice}


"""One coordination round: the supervisor reviews the final plan and either
    accepts it or sends ONE agent back with feedback (then itinerary + final rerun)."""
def review_node(state, config):
    ctx = get_ctx(config)
    user = prompts.fill(prompts.REVIEW_USER, query=state["user_query"], plan=state["final_plan"][:6000])
    answer = extract_json(ctx.llm.call("review", prompts.REVIEW_SYSTEM, user, 200)) or {}
    new_round = state.get("round", 0) + 1

    agent = answer.get("agent")
    if answer.get("action") == "revise" and agent in SPECIALISTS + ["itinerary_agent"]:
        redo = {agent, "itinerary_agent", "final_agent"}
        done = [a for a in (state.get("done") or []) if a not in redo]
        feedback = dict(state.get("feedback") or {})
        feedback[agent] = str(answer.get("feedback", "Improve your part of the plan."))[:400]
        ctx.routing_log.append({"choice": f"revise:{agent}", "by": "review"})
        return {"done": done, "feedback": feedback, "round": new_round}

    ctx.routing_log.append({"choice": "finish", "by": "review"})
    return {"finished": True, "round": new_round}


def build_hub_graph(checkpointer=None):
    graph = StateGraph(TravelState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("review", review_node)
    for name in ALL_AGENTS:
        graph.add_node(name, AGENT_FUNCTIONS[name])
        graph.add_edge(name, "supervisor")        # every agent reports back to the supervisor
    graph.add_edge(START, "supervisor")
    graph.add_edge("review", "supervisor")
    routes = {name: name for name in ALL_AGENTS}
    routes["review"] = "review"
    routes[END] = END
    graph.add_conditional_edges("supervisor", lambda s: s["next"], routes)
    return graph.compile(checkpointer=checkpointer)


# ======================================================================
# 3. Single agent (RQ1 baseline)
# ======================================================================
SINGLE_MAX_TOKENS = 2400
SINGLE_MAX_ITERATIONS = 4   # 1 draft + up to 3 revisions


def _with_extra(final_format: str, extra: str) -> str:
    """RQ6 one-call controls: append one extra instruction to the shared format block."""
    return f"{final_format}- {extra}\n" if extra else final_format


def run_single_agent(ctx: RunContext, user_query: str, tool_data: dict,
                     max_iterations: int = SINGLE_MAX_ITERATIONS, extra_instruction: str = "") -> dict:
    """Draft the whole plan in one call, then keep checking/revising while the
    token budget allows. The budget equals the team's compute, so both sides
    spend about the same number of tokens."""
    tracker = ctx.llm.tracker
    plan = ctx.llm.call(
        "single_agent", prompts.SINGLE_SYSTEM,
        prompts.fill(prompts.SINGLE_USER, query=user_query,
                     airports=str(tool_data.get("airports", ""))[:3000],
                     airlines=str(tool_data.get("airlines", ""))[:3000],
                     hotel_data=hotel_block(tool_data), weather_data=weather_block(tool_data),
                     final_format=_with_extra(prompts.FINAL_FORMAT, extra_instruction)),
        SINGLE_MAX_TOKENS)
    iterations = 1

    while iterations < max_iterations:
        last_call = tracker.calls[-1]["in"] + tracker.calls[-1]["out"]
        if not tracker.can_afford(last_call):     # stop before going over budget
            break
        plan = ctx.llm.call(
            "single_revise", prompts.SINGLE_SYSTEM,
            prompts.fill(prompts.SINGLE_REVISE_USER, query=user_query,
                         hotel_data=hotel_block(tool_data), weather_data=weather_block(tool_data),
                         previous_plan=plan, final_format=_with_extra(prompts.FINAL_FORMAT, extra_instruction)),
            SINGLE_MAX_TOKENS)
        iterations += 1

    return {"final_plan": plan, "iterations": iterations}


# ======================================================================
# 4. Single agent, day by day (bridging experiment, Dec 14 2026)
# ======================================================================
DAYS_PER_CALL = 3
SKELETON_MAX_TOKENS = 2400
DAYS_MAX_TOKENS = 1500   # same output allowance per call as the pipeline's Itinerary Agent


def _section(plan: str, number: int) -> str:
    """Text of '## <number>. ...' up to the next '## ' heading ('' if missing)."""
    import re
    m = re.search(rf"^##\s*{number}\..*?(?=^##\s|\Z)", plan or "", flags=re.MULTILINE | re.DOTALL)
    return m.group(0).strip() if m else ""


def run_single_daybyday(ctx: RunContext, user_query: str, tool_data: dict, days: int,
                        days_per_call: int = DAYS_PER_CALL, days_max_tokens: int | None = None) -> dict:
    """ONE generalist agent (same system prompt as the single agent) that decomposes its own
    output: first a full plan skeleton with a one-line outline per day, then the detailed day
    sections a few days per call. No specialist roles, no hand-offs to other agents: this
    separates "decomposition" from "specialization". The final plan is assembled in code
    (no extra LLM call), so every word of it was written by the same agent."""
    from core.agents import hotel_block, weather_block
    skeleton = ctx.llm.call(
        "single_skeleton", prompts.SINGLE_SYSTEM,
        prompts.fill(prompts.SINGLE_SKELETON_USER, query=user_query,
                     airports=str(tool_data.get("airports", ""))[:3000],
                     airlines=str(tool_data.get("airlines", ""))[:3000],
                     hotel_data=hotel_block(tool_data), weather_data=weather_block(tool_data),
                     final_format=prompts.FINAL_FORMAT),
        SKELETON_MAX_TOKENS)
    chunks = []
    days_per_call = days_per_call or days          # 0 = all days in one call (RQ8 "kall" arm)
    for start in range(1, days + 1, days_per_call):
        end = min(days, start + days_per_call - 1)
        chunks.append(ctx.llm.call(
            "single_days", prompts.SINGLE_SYSTEM,
            prompts.fill(prompts.SINGLE_DAYS_USER, query=user_query, skeleton=skeleton,
                         start=str(start), end=str(end), total=str(days)),
            days_max_tokens or DAYS_MAX_TOKENS).strip())
    head = skeleton.split("## 5.")[0].rstrip() if "## 5." in skeleton else skeleton.rstrip()
    tail = "\n\n".join(x for x in (_section(skeleton, 6), _section(skeleton, 7)) if x)
    plan = f"{head}\n\n## 5. Day-by-Day Itinerary\n\n" + "\n\n".join(chunks) + (f"\n\n{tail}" if tail else "")
    return {"final_plan": plan, "iterations": 1 + len(chunks)}



# ======================================================================
# 5. Pipeline, day by day (RQ6 factorial cell: specialists + decomposition), Dec 14 2026
# ======================================================================
def _assemble(frame: str, chunks: list) -> str:
    """Frame (everything except the detailed days) + day chunks, joined in code (no LLM call)."""
    head = frame.split("## 5.")[0].rstrip() if "## 5." in frame else frame.rstrip()
    tail = "\n\n".join(x for x in (_section(frame, 6), _section(frame, 7)) if x)
    return f"{head}\n\n## 5. Day-by-Day Itinerary\n\n" + "\n\n".join(chunks) + (f"\n\n{tail}" if tail else "")


def run_pipeline_daybyday(ctx: RunContext, user_query: str, tool_data: dict, days: int,
                          days_per_call: int = DAYS_PER_CALL) -> dict:
    """The same five specialist roles and prompts as the pipeline, but the long output is decomposed:
    the Itinerary Agent outlines the days and then writes them a few per call (same wording and output
    allowance as the single agent's day-by-day calls), and the Final Agent writes only the frame.
    Crossing this with run_single_agent / run_single_daybyday / the pipeline gives the 2x2
    (roles x decomposition)."""
    from core.agents import AGENT_FUNCTIONS, MAX_TOKENS
    state = initial_state(user_query, tool_data)
    config = {"configurable": {"ctx": ctx}}
    for name in SPECIALISTS:
        state.update(AGENT_FUNCTIONS[name](state, config))
    inputs = dict(query=user_query, flights=state["flight_results"], hotels=state["hotel_results"],
                  weather=state["weather_results"])
    outline = ctx.llm.call("itinerary_agent", prompts.ITINERARY_SYSTEM,
                           prompts.fill(prompts.ITINERARY_OUTLINE_USER, **inputs), MAX_TOKENS["itinerary_agent"])
    chunks = []
    for start in range(1, days + 1, days_per_call):
        end = min(days, start + days_per_call - 1)
        chunks.append(ctx.llm.call(
            "itinerary_agent", prompts.ITINERARY_SYSTEM,
            prompts.fill(prompts.ITINERARY_DAYS_USER, outline=outline, start=str(start), end=str(end),
                         total=str(days), **inputs),
            DAYS_MAX_TOKENS).strip())
    frame = ctx.llm.call("final_agent", prompts.FINAL_SYSTEM,
                         prompts.fill(prompts.FINAL_FRAME_USER, outline=outline,
                                      final_format=prompts.FINAL_FORMAT, **inputs),
                         MAX_TOKENS["final_agent"])
    return {"final_plan": _assemble(frame, chunks), "iterations": 2 + len(chunks)}


# ======================================================================
# 6. Single agent, day by day in ONE conversation (RQ9: no context reset), Dec 14 2026
# ======================================================================
def run_single_conversation(ctx: RunContext, user_query: str, tool_data: dict, days: int,
                            days_per_call: int = DAYS_PER_CALL) -> dict:
    """Like run_single_daybyday, but every call continues one conversation: the first prompt (with the
    raw tool data), the skeleton and all days written so far stay in context. Each turn restates the trip
    request and gives the same day instruction as the day-by-day chunk prompt, so the instruction is as
    close to the point of use as in run_single_daybyday; only the context reset is removed."""
    first = prompts.fill(prompts.SINGLE_SKELETON_USER, query=user_query,
                         airports=str(tool_data.get("airports", ""))[:3000],
                         airlines=str(tool_data.get("airlines", ""))[:3000],
                         hotel_data=hotel_block(tool_data), weather_data=weather_block(tool_data),
                         final_format=prompts.FINAL_FORMAT)
    skeleton = ctx.llm.call("single_skeleton", prompts.SINGLE_SYSTEM, first, SKELETON_MAX_TOKENS)
    history, chunks = [(first, skeleton)], []
    for start in range(1, days + 1, days_per_call):
        end = min(days, start + days_per_call - 1)
        turn = prompts.fill(prompts.SINGLE_CONV_DAYS_USER, query=user_query, start=str(start), end=str(end),
                            total=str(days))
        out = ctx.llm.call("single_days", prompts.SINGLE_SYSTEM, turn, DAYS_MAX_TOKENS, history=history).strip()
        history.append((turn, out))
        chunks.append(out)
    return {"final_plan": _assemble(skeleton, chunks), "iterations": 1 + len(chunks)}
