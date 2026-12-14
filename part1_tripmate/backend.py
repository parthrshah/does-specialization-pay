"""
backend.py
==========
The WEB APP's LangGraph workflow (used by app.py / the browser page).

* The agents lives in core/agents.py and the graph in core/graphs.py, so
  the web app and the experiments run EXACTLY the same pipeline.
* Tool data is fetched live first (mcp_client.fetch_live_tool_data), then the
  sequential pipeline runs:  flight -> hotel -> weather -> itinerary -> final
* LLM usage is counted by a UsageTracker (real tokens + real number of calls)
  instead of the inaccurate llm_calls counter.
* PostgreSQL checkpointing stores conversation memory.

The experiments do NOT import this file (it needs the database). They use core/graphs.py directly with cached tool data.
"""
import asyncio
import os
import uuid

import certifi
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from core.context import RunContext
from core.graphs import build_pipeline_graph, initial_state
from core.llm_client import LLMClient, UsageTracker
from core.plan_checker import strip_summary
from llm_provider import DEFAULT_MODEL
from mcp_client import fetch_live_tool_data


def get_database_url():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is missing. Please add your PostgreSQL URL to .env")
    # Local PostgreSQL (localhost) usually has no SSL; remote databases (e.g. Render) need it.
    if "sslmode=" not in database_url and "localhost" not in database_url and "127.0.0.1" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"
    return database_url


# =========================
# PostgreSQL checkpointer + graph
# =========================
_conn = psycopg.connect(get_database_url(), autocommit=True, row_factory=dict_row)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
travel_graph = build_pipeline_graph(checkpointer=checkpointer)


# =========================
# Function for FastAPI
# =========================
def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    # 1) Fetch live tool data (AviationStack, Tavily, OpenWeather via MCP)
    tool_data = asyncio.run(fetch_live_tool_data(user_input))

    # 2) Run context for the web app: no injection, no verification
    tracker = UsageTracker()
    ctx = RunContext(
        llm=LLMClient(model=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL), tracker=tracker,
                      temperature=0.7, tags=["web-app"]),
    )

    config = {"configurable": {"thread_id": thread_id, "ctx": ctx}}

    # 3) Run the sequential pipeline
    result = travel_graph.invoke(initial_state(user_input, tool_data), config=config)

    return {
        "thread_id": thread_id,
        "answer": strip_summary(result.get("final_plan", "")),   # hide the JSON summary on the web page
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": tracker.llm_calls,
        "tokens": tracker.tokens_total,
    }
