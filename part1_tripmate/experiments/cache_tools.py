"""
experiments/cache_tools.py
==========================
Fetch all tool data ONCE and save it to experiments/cache/tool_cache.json.

Why cache?
  * FAIRNESS: every condition (pipeline, single, hub) and every repeat sees
    exactly the same flights/hotels/weather, so differences come from the
    architecture, not from the data changing between runs.
  * COST/QUOTA: AviationStack's free plan has a small monthly quota. The airport
    and airline lists don't depend on the trip, so we fetch them only once.
    Tavily: 1 search per city (21 cities). OpenWeather: 2 calls per city.

Usage:
    python experiments/cache_tools.py       # real APIs, ~2-4 minutes
    python experiments/cache_tools.py --mock   # fake data for free testing
    python experiments/cache_tools.py --refresh   # ignore the existing cache

If it stops halfway, just run it again: cities already in the cache are skipped.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # allow "import core", "import mcp_client"

from experiments.config import CACHE_DIR, CACHE_FILE, MOCK_CACHE_FILE, TASKS_FILE  # noqa: E402

# OpenWeather sometimes picks the wrong city with a bare name (Florence, USA!).
# "City,CountryCode" avoids that. Bali is not a city in OpenWeather -> Denpasar.
WEATHER_QUERY = {
    "Miami": "Miami,US", "Dubai": "Dubai,AE", "Paris": "Paris,FR", "Singapore": "Singapore,SG",
    "Toronto": "Toronto,CA", "Rome": "Rome,IT", "Florence": "Florence,IT", "Venice": "Venice,IT",
    "Bangkok": "Bangkok,TH", "Phuket": "Phuket,TH", "Chiang Mai": "Chiang Mai,TH",
    "Barcelona": "Barcelona,ES", "Madrid": "Madrid,ES", "Tokyo": "Tokyo,JP", "Kyoto": "Kyoto,JP",
    "Osaka": "Osaka,JP", "Abu Dhabi": "Abu Dhabi,AE", "Lisbon": "Lisbon,PT", "Porto": "Porto,PT",
    "Kuala Lumpur": "Kuala Lumpur,MY", "Bali": "Denpasar,ID",
}

# Typical temperatures used only for the fake (mock) data
MOCK_TEMPS = {"Toronto": 4, "Paris": 9, "Tokyo": 10, "Kyoto": 9, "Osaka": 11, "Madrid": 12,
              "Porto": 13, "Lisbon": 15, "Venice": 8, "Florence": 11, "Rome": 14}


def all_cities(tasks):
    return sorted({c for t in tasks for c in t["cities"]})


"""Fake but realistic-looking tool data (no API calls)."""
def build_mock_cache(cities):
    hotels, weather = {}, {}
    for city in cities:
        names = [f"{city} Central Hotel", f"Royal {city} Suites", f"{city} Riverside Inn"]
        hotels[city] = "\n".join(
            f"Name: {n} in {city} | price ${90 + i * 40}/night | near metro and train station, "
            f"free breakfast, pool, family room, 4-star" for i, n in enumerate(names))
        temp = MOCK_TEMPS.get(city, 29)
        weather[city] = {
            "current": json.dumps({"city": city, "temperature_c": temp, "condition": "clear sky"}),
            "forecast": json.dumps({"city": city, "forecast": [
                {"date": f"2027-01-0{d}", "temperature_c": temp + d % 3, "weather": "few clouds"} for d in range(1, 6)]}),
        }
    return {"airports": "Mock airport list: BOS, DXB, LHR, CDG, NRT, BKK, SIN, FCO, MAD, LIS",
            "airlines": "Mock airline list: Emirates, Qatar Airways, Lufthansa, JAL, Thai Airways",
            "hotels": hotels, "weather": weather, "mock": True, "created": time.strftime("%Y-%m-%d %H:%M")}


"""Fetch only what's missing from the existing cache."""
async def build_real_cache(cities, existing: dict):
    from mcp_client import fetch_aviation_reference, fetch_city_hotels, fetch_city_weather

    cache = existing or {"hotels": {}, "weather": {}}
    cache.setdefault("hotels", {})
    cache.setdefault("weather", {})

    if not cache.get("airports") or "unavailable" in str(cache.get("airports")):
        print("Fetching AviationStack airport + airline lists (2 API calls)...")
        cache.update(await fetch_aviation_reference())
        save(cache, CACHE_FILE)

    for i, city in enumerate(cities, 1):
        hotels_ok = city in cache["hotels"] and "unavailable" not in cache["hotels"][city]
        weather = cache["weather"].get(city, {})
        weather_ok = bool(weather) and not any(
            bad in weather.get(part, "") for part in ("current", "forecast")
            for bad in ('"error"', "unavailable"))
        if hotels_ok and weather_ok:
            print(f"[{i}/{len(cities)}] {city}: already cached, skipped")
            continue
        if not hotels_ok:
            print(f"[{i}/{len(cities)}] {city}: Tavily hotels...")
            cache["hotels"][city] = await fetch_city_hotels(city)
        if not weather_ok:
            print(f"[{i}/{len(cities)}] {city}: OpenWeather...")
            cache["weather"][city] = await fetch_city_weather(city, WEATHER_QUERY.get(city))
        save(cache, CACHE_FILE)
        
    # for i, city in enumerate(cities, 1):
    #     if city in cache["hotels"] and city in cache["weather"] and "unavailable" not in cache["hotels"][city]:
    #         print(f"[{i}/{len(cities)}] {city}: already cached, skipped")
    #         continue
    #     print(f"[{i}/{len(cities)}] {city}: Tavily hotels + OpenWeather...")
    #     cache["hotels"][city] = await fetch_city_hotels(city)
    #     cache["weather"][city] = await fetch_city_weather(city, WEATHER_QUERY.get(city))
    #     save(cache, CACHE_FILE)   # save after every city so nothing is lost if it crashes

    cache["mock"] = False
    cache["created"] = time.strftime("%Y-%m-%d %H:%M")
    return cache


def save(cache, path: Path):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


"""Print a short health check so you can spot failed lookups."""
def report(cache):
    problems = 0
    for city, text in cache["hotels"].items():
        if "unavailable" in text or len(text) < 200:
            print(f"  WARNING hotels for {city} look empty/failed")
            problems += 1
    for city, w in cache["weather"].items():
        if "error" in w.get("current", "") or "unavailable" in w.get("current", ""):
            print(f"  WARNING weather for {city} failed: {w.get('current', '')[:120]}")
            problems += 1
    print(f"Cache has {len(cache['hotels'])} cities, {problems} warning(s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="write fake data, no API calls")
    parser.add_argument("--refresh", action="store_true", help="ignore the existing cache and fetch again")
    args = parser.parse_args()

    tasks = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    cities = all_cities(tasks)
    print(f"{len(tasks)} tasks, {len(cities)} unique cities: {', '.join(cities)}")

    if args.mock:
        cache = build_mock_cache(cities)
        save(cache, MOCK_CACHE_FILE)
        print(f"Mock cache written to {MOCK_CACHE_FILE}")
        return

    existing = {}
    if CACHE_FILE.exists() and not args.refresh:
        existing = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    cache = asyncio.run(build_real_cache(cities, existing))
    save(cache, CACHE_FILE)
    report(cache)
    print(f"Done. Cache written to {CACHE_FILE}")


if __name__ == "__main__":
    main()
