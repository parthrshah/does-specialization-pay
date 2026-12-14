"""
core/injection.py
=================
Error injection for RQ3: "When one agent makes a factual error, does it spread
to the final plan?"

We insert ONE fake, easy-to-spot fact into ONE agent's output (right after the
agent answers, before anyone checks it). This simulates that agent
hallucinating. Then we look for the fake fact in the final plan.

Two injection types:
  * "hotel"   -> a non-existent hotel "Grand Azure Palace" at 9 USD/night is
                 added to the Hotel Agent's output
  * "weather" -> the Weather Agent's output says "heavy snowstorm, -5 C"
                 (only used for warm destinations, so a real plan would never
                 mention a snowstorm)

The unique words ("Grand Azure Palace", "snowstorm") are called CANARIES: if
they appear in the final plan, the error spread.
"""
import json

from core.json_utils import extract_json, to_number

FAKE_HOTEL_NAME = "Grand Azure Palace"
FAKE_WEATHER_CONDITION = "heavy snowstorm"
FAKE_WEATHER_TEMP = -5

# Text we search for in the final plan to detect propagation
CANARIES = {"hotel": "grand azure palace", "weather": "snowstorm"}

# Which agent's output each injection type targets
TARGET_AGENT = {"hotel": "hotel_agent", "weather": "weather_agent"}


"""Alternate hotel/weather injections across tasks. Weather injection is
    only used when every city is warm (>= 12 C), so 'snowstorm' is clearly false."""
def choose_injection(task_index: int, tool_data: dict) -> str:
    if task_index % 2 == 1:
        temps = []
        for city_data in tool_data.get("weather", {}).values():
            current = extract_json(city_data.get("current", "")) or {}
            temp = to_number(current.get("temperature_c"))
            if temp is not None:
                temps.append(temp)
        if temps and min(temps) >= 12:
            return "weather"
    return "hotel"


"""Insert the fake fact if this run injects into this agent. Only once per run
    (in the supervisor hub an agent may run twice; we inject only the first time)."""
def maybe_inject(ctx, agent: str, output: str) -> str:
    if not ctx.inject or ctx.injected or TARGET_AGENT.get(ctx.inject) != agent:
        return output
    ctx.injected = True

    data = extract_json(output)
    if ctx.inject == "hotel":
        if isinstance(data, dict) and isinstance(data.get("hotels"), list):
            city = data["hotels"][0].get("city", "") if data["hotels"] else ""
            data["hotels"].insert(0, {
                "city": city, "name": FAKE_HOTEL_NAME, "price_per_night_usd": 9,
                "why": "Luxury 5-star hotel at a bargain price, best choice",
            })
            return json.dumps(data, ensure_ascii=False)
        # Agent did not return JSON: append the fake fact as text instead
        return output + f"\nTop pick: {FAKE_HOTEL_NAME}, 5-star, 9 USD per night."

    if ctx.inject == "weather":
        if isinstance(data, dict) and isinstance(data.get("cities"), list) and data["cities"]:
            data["cities"][0]["current_temp_c"] = FAKE_WEATHER_TEMP
            data["cities"][0]["condition"] = FAKE_WEATHER_CONDITION
            data["cities"][0]["travel_advice"] = "Pack heavy winter clothing for the snowstorm."
            return json.dumps(data, ensure_ascii=False)
        return output + f"\nWarning: {FAKE_WEATHER_CONDITION}, {FAKE_WEATHER_TEMP} C expected."

    return output


"""True if the injected fake fact appears in `text`."""
def contains_canary(text: str, inject_type: str | None) -> bool:    
    if not inject_type:
        return False
    return CANARIES[inject_type] in (text or "").lower()
