"""Tool data (hotels, weather, airports, airlines) for a trip.

Two sources:
* frozen cache (default): the Tavily and OpenWeather results the experiments used (AviationStack's free plan
  returned no airport or airline data; the cache keeps that notice, so flight details are model estimates),
  for the 21 benchmark cities. Works offline and makes runs reproducible.
* live tools (optional): the TripMate MCP client fetches hotels and weather for any city when
  TAVILY_API_KEY and OPENWEATHER_API_KEY are set and TRIPMATE_LIVE_TOOLS=1.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

from . import core_path

CACHE_FILE = core_path.PART1 / "experiments" / "cache" / "tool_cache.json"


@lru_cache(maxsize=1)
def cache() -> dict:
    return json.loads(CACHE_FILE.read_text(encoding="utf-8"))


def known_cities() -> list[str]:
    return sorted(cache()["hotels"])


def live_tools_enabled() -> bool:
    return (os.environ.get("TRIPMATE_LIVE_TOOLS") == "1" and bool(os.environ.get("TAVILY_API_KEY"))
            and bool(os.environ.get("OPENWEATHER_API_KEY")))


class MissingToolData(Exception):
    pass


def tool_data_for(cities: list[str]) -> tuple[dict, str]:
    """Return (tool_data, source). Raises MissingToolData if a city has no data and live tools are off."""
    c = cache()
    missing = [city for city in cities if city not in c["hotels"]]
    if missing and not live_tools_enabled():
        raise MissingToolData(
            f"No cached hotel and weather data for {', '.join(missing)}. Offline mode covers: "
            f"{', '.join(known_cities())}. Set TAVILY_API_KEY, OPENWEATHER_API_KEY and TRIPMATE_LIVE_TOOLS=1 "
            "for live data.")
    hotels, weather = {}, {}
    if missing:
        import asyncio

        from mcp_client import fetch_city_hotels, fetch_city_weather  # optional dependency (MCP)

        async def fetch_all():
            for city in missing:
                hotels[city] = await fetch_city_hotels(city)
                weather[city] = await fetch_city_weather(city)

        asyncio.run(fetch_all())
    for city in cities:
        if city in c["hotels"]:
            hotels[city] = c["hotels"][city]
            weather[city] = c["weather"][city]
    data = {"cities": cities, "airports": c["airports"], "airlines": c["airlines"],
            "hotels": {city: hotels[city] for city in cities}, "weather": {city: weather[city] for city in cities}}
    return data, ("live + cache" if missing else "frozen cache")
