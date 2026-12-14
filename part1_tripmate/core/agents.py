"""
core/agents.py
==============
The 5 specialist agents of TripMate, written as LangGraph nodes.
The SAME functions are used by:
  * the web app (backend.py)            -> sequential pipeline, live tool data
  * the experiment "pipeline" condition -> sequential pipeline, cached tool data
  * the experiment "hub" condition      -> supervisor decides the order

Order inside each specialist node:
    LLM answer  ->  maybe_inject (fake fact, RQ3 only)  ->  verify (if on)  ->  state
"""
import json

from langchain_core.messages import AIMessage

from core import prompts, verifier
from core.context import get_ctx
from core.injection import maybe_inject
from core.json_utils import extract_json

# Maximum answer length per agent (caps cost and keeps runs fast)
MAX_TOKENS = {
    "flight_agent": 500,
    "hotel_agent": 700,
    "weather_agent": 500,
    "itinerary_agent": 1500,
    "final_agent": 2200,
}


#  helpers
"""Supervisor feedback for this agent (hub condition only), else empty."""
def _feedback(state, agent) -> str:    
    text = (state.get("feedback") or {}).get(agent)
    return f"\nSupervisor feedback to address: {text}\n" if text else ""


def _mark_done(state, agent) -> list:
    done = list(state.get("done") or [])
    if agent not in done:
        done.append(agent)
    return done


"""Keep agent outputs as compact JSON text when possible (easier to verify)."""
def _clean_json(text: str) -> str:
    data = extract_json(text)
    return json.dumps(data, ensure_ascii=False) if isinstance(data, dict) else text


def hotel_block(tool_data: dict, limit_per_city: int = 3500) -> str:
    return "\n\n".join(f"=== CITY: {city} ===\n{text[:limit_per_city]}"
                       for city, text in tool_data.get("hotels", {}).items())


def weather_block(tool_data: dict) -> str:
    return "\n\n".join(f"=== CITY: {city} ===\nCurrent: {w.get('current', '')}\nForecast: {w.get('forecast', '')[:1500]}"
                       for city, w in tool_data.get("weather", {}).items())


# agents
def flight_agent(state, config):
    ctx = get_ctx(config)
    td = state["tool_data"]
    user = prompts.fill(prompts.FLIGHT_USER, query=state["user_query"],
                        airports=str(td.get("airports", ""))[:3000],   # same truncation as the original code
                        airlines=str(td.get("airlines", ""))[:3000],
                        feedback=_feedback(state, "flight_agent"))
    out = _clean_json(ctx.llm.call("flight_agent", prompts.FLIGHT_SYSTEM, user, MAX_TOKENS["flight_agent"]))
    out = maybe_inject(ctx, "flight_agent", out)
    if ctx.verify:
        out = verifier.verify_flight(out, ctx, td)          # checkpoint 1
    return {"flight_results": out, "done": _mark_done(state, "flight_agent"),
            "messages": [AIMessage(content="Flight recommendations generated.")]}


def hotel_agent(state, config):
    ctx = get_ctx(config)
    td = state["tool_data"]
    user = prompts.fill(prompts.HOTEL_USER, query=state["user_query"], hotel_data=hotel_block(td),
                        feedback=_feedback(state, "hotel_agent"))
    out = _clean_json(ctx.llm.call("hotel_agent", prompts.HOTEL_SYSTEM, user, MAX_TOKENS["hotel_agent"]))
    out = maybe_inject(ctx, "hotel_agent", out)              # RQ3: fake hotel goes in here
    if ctx.verify:
        out = verifier.verify_hotels(out, ctx, td)          # checkpoint 2
    return {"hotel_results": out, "done": _mark_done(state, "hotel_agent"),
            "messages": [AIMessage(content="Hotel suggestions generated.")]}


def weather_agent(state, config):
    ctx = get_ctx(config)
    td = state["tool_data"]
    user = prompts.fill(prompts.WEATHER_USER, query=state["user_query"], weather_data=weather_block(td),
                        feedback=_feedback(state, "weather_agent"))
    out = _clean_json(ctx.llm.call("weather_agent", prompts.WEATHER_SYSTEM, user, MAX_TOKENS["weather_agent"]))
    out = maybe_inject(ctx, "weather_agent", out)            # RQ3: fake weather goes in here
    if ctx.verify:
        out = verifier.verify_weather(out, ctx, td)         # checkpoint 3
    return {"weather_results": out, "done": _mark_done(state, "weather_agent"),
            "messages": [AIMessage(content="Weather summary generated.")]}


def itinerary_agent(state, config):
    ctx = get_ctx(config)
    user = prompts.fill(prompts.ITINERARY_USER, query=state["user_query"],
                        flights=state["flight_results"], hotels=state["hotel_results"],
                        weather=state["weather_results"],          # bug fix: weather now reaches the itinerary
                        feedback=_feedback(state, "itinerary_agent"))
    out = ctx.llm.call("itinerary_agent", prompts.ITINERARY_SYSTEM, user, MAX_TOKENS["itinerary_agent"])
    return {"itinerary": out, "done": _mark_done(state, "itinerary_agent"),
            "messages": [AIMessage(content="Itinerary drafted.")]}


def final_agent(state, config):
    ctx = get_ctx(config)
    user = prompts.fill(prompts.FINAL_USER, query=state["user_query"],
                        flights=state["flight_results"], hotels=state["hotel_results"],
                        weather=state["weather_results"], itinerary=state["itinerary"],
                        feedback=_feedback(state, "final_agent"), final_format=prompts.FINAL_FORMAT)
    out = ctx.llm.call("final_agent", prompts.FINAL_SYSTEM, user, MAX_TOKENS["final_agent"])
    if ctx.verify:
        verifier.check_final(out, ctx, state["tool_data"], state["hotel_results"])   # checkpoint 4
    return {"final_plan": out, "done": _mark_done(state, "final_agent"),
            "messages": [AIMessage(content=out)]}


AGENT_FUNCTIONS = {
    "flight_agent": flight_agent,
    "hotel_agent": hotel_agent,
    "weather_agent": weather_agent,
    "itinerary_agent": itinerary_agent,
    "final_agent": final_agent,
}
