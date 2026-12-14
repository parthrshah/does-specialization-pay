"""
mcp_client.py
=============
Connects to the three MCP tool servers and exposes simple async functions.

  * Tavily        (remote MCP)        -> hotel search
  * AviationStack (local MCP via uvx) -> airport + airline reference data
  * Weather       (your custom MCP)   -> current weather + forecast
"""
import asyncio
import os
import sys
from pathlib import Path

import certifi
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

from core.json_utils import to_text

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}",
        },
        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["aviationstack-mcp"],
            "env": {"AVIATION_STACK_API_KEY": AVIATION_STACK_API_KEY or ""},
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,   # the Python of your active environment (e.g. conda "travel")
            "args": [str(BASE_DIR / "custom_weather_mcp_server.py")],
            "env": {"OPENWEATHER_API_KEY": OPENWEATHER_API_KEY or ""},
        },
    }
)

_TOOLS = None   # {tool_name: tool}, filled on first use


"""Load all MCP tools a single time and reuse them afterwards."""
async def get_tools_once() -> dict:
    global _TOOLS
    if _TOOLS is None:
        tools = await client.get_tools()
        _TOOLS = {t.name: t for t in tools}
    return _TOOLS


"""Print every available tool (used by test.py to check the connections)."""
async def get_all_tools():
    tools = await get_tools_once()
    print("\nAvailable MCP Tools:\n")
    for name in tools:
        print(name)


# ----- raw tool calls
async def tavily_mcp_search(query: str) -> str:
    tools = await get_tools_once()
    return to_text(await tools["tavily_search"].ainvoke({"query": query}))


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None) -> str:
    tools = await get_tools_once()
    return to_text(await tools[tool_name].ainvoke(tool_args or {}))


async def weather_mcp_search(city: str) -> str:
    tools = await get_tools_once()
    return to_text(await tools["get_current_weather"].ainvoke({"city": city}))


async def forecast_mcp_search(city: str) -> str:
    tools = await get_tools_once()
    return to_text(await tools["get_forecast"].ainvoke({"city": city}))


# ----- grouped helpers
"""Airport + airline reference lists. These do NOT depend on the trip,
    so the experiments fetch them only once (saves AviationStack quota)."""
async def fetch_aviation_reference() -> dict:
    try:
        airports = await aviation_mcp_call("list_airports")
    except Exception as e:
        airports = f"Airport data unavailable: {e}"
    try:
        airlines = await aviation_mcp_call("list_airlines")
    except Exception as e:
        airlines = f"Airline data unavailable: {e}"
    return {"airports": airports, "airlines": airlines}


async def fetch_city_hotels(city: str) -> str:
    try:
        return await tavily_mcp_search(f"best hotels in {city} with price per night")
    except Exception as e:
        return f"Hotel search unavailable for {city}: {e}"


"""weather_query lets you pass e.g. 'Florence,IT' so OpenWeather finds the right city."""
async def fetch_city_weather(city: str, weather_query: str | None = None) -> dict:
    q = weather_query or city
    try:
        current = await weather_mcp_search(q)
    except Exception as e:
        current = f"Weather unavailable: {e}"
    try:
        forecast = await forecast_mcp_search(q)
    except Exception as e:
        forecast = f"Forecast unavailable: {e}"
    return {"current": current, "forecast": forecast}


# ------ web app helpers
"""Ask the LLM for the destination city/cities of a free-text request."""
def extract_destination(query: str) -> list[str]:
    from llm_provider import get_llm   # lazy import
    prompt = (
        "Extract the destination cities from this travel request.\n"
        f"Request: {query}\n"
        "Return only the city names separated by commas, nothing else."
    )
    answer = get_llm(temperature=0).invoke(prompt).content.strip()
    cities = [c.strip(" .\"'") for c in answer.split(",") if c.strip()]
    return cities[:4] or [answer]


"""Fetch everything the agents need for one web request (live APIs)."""
async def fetch_live_tool_data(query: str) -> dict:
    cities = extract_destination(query)
    aviation = await fetch_aviation_reference()
    hotels, weather = {}, {}
    for city in cities:
        hotels[city] = await fetch_city_hotels(city)
        weather[city] = await fetch_city_weather(city)
    return {"cities": cities, **aviation, "hotels": hotels, "weather": weather}


if __name__ == "__main__":
    asyncio.run(get_all_tools())
