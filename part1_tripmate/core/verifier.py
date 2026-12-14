"""
core/verifier.py
================
The 4 verification checkpoints (used when ctx.verify is True).

Each checkpoint compares an agent's claims with the RAW tool
data that the agent was given:

  1. verify_flight - after the Flight Agent: airports present, fare/duration plausible
  2. verify_hotels - after the Hotel Agent: every hotel name must appear in the
                    Tavily search results (else removed)
  3. verify_weather - after the Weather Agent: temperatures/conditions must match the
                    OpenWeather data (else corrected)
  4. check_final - after the Final Agent: hotels and weather in the final plan
                    must be grounded (flag only)

Every checkpoint appends one record to ctx.verification_log:
    {"step": "hotel", "issues": [...], "fixed": True/False, "canary_removed": True/False}
The experiment runner turns these records into the verification columns
(verify_steps, checks_failed, caught_at).
"""
import json
from core.injection import contains_canary
from core.json_utils import extract_json, normalize, normalize_tool_text, to_number

# Words that don't identify a specific hotel, ignored when matching names
GENERIC_WORDS = {"hotel", "hotels", "the", "a", "an", "by", "and", "of", "resort", "inn", "suites",
                 "suite", "spa", "apartments", "hostel", "boutique", "&", "at", "in", "on"}

BAD_WEATHER_WORDS = ["snow", "blizzard", "hail", "freezing"]


def _log(ctx, step, issues, fixed, before, after):
    ctx.verification_log.append({
        "step": step,
        "issues": issues,
        "fixed": fixed,
        # Did THIS checkpoint remove the injected fake fact?
        "canary_removed": contains_canary(before, ctx.inject) and not contains_canary(after, ctx.inject),
    })


"""A hotel counts as real if at least 75% of its distinctive words appear in
    the raw search results. 'Grand Azure Palace' fails because 'azure' never appears."""
def hotel_is_grounded(name: str, raw_text_normalized: str) -> bool:
    words = [w for w in normalize(name).split() if w not in GENERIC_WORDS]
    if not words:
        return normalize(name).strip() in raw_text_normalized
    raw_words = set(raw_text_normalized.split())
    found = sum(1 for w in words if w in raw_words)
    return found / len(words) >= 0.75


# ---- 1. flight
def verify_flight(output: str, ctx, tool_data: dict) -> str:
    issues = []
    data = extract_json(output)
    if not isinstance(data, dict):
        issues.append("flight output is not valid JSON")
    else:
        if not data.get("destination_airports"):
            issues.append("no destination airport")
        fares = data.get("fare_range_usd")
        if isinstance(fares, list) and len(fares) == 2:
            low, high = to_number(fares[0]), to_number(fares[1])
            if low is None or high is None or low <= 0 or low > high or high > 20000:
                issues.append(f"implausible fare range {fares}")
        hours = to_number(data.get("typical_duration_hours"))
        if hours is not None and not (0.5 <= hours <= 40):
            issues.append(f"implausible duration {hours}h")
    # Flight problems are flagged only: we have no ground truth for fares to fix them with.
    _log(ctx, "flight", issues, False, output, output)
    return output


# ---- 2. hotels
def verify_hotels(output: str, ctx, tool_data: dict) -> str:
    issues = []
    raw = normalize_tool_text(" ".join(tool_data.get("hotels", {}).values()))
    data = extract_json(output)
    if not isinstance(data, dict) or not isinstance(data.get("hotels"), list):
        issues.append("hotel output is not valid JSON")
        if getattr(ctx, "fail_closed", False):      # fail closed: withhold what could not be checked
            safe = json.dumps({"hotels": [], "note": "hotel list withheld: the output could not be verified"})
            _log(ctx, "hotel", issues + ["withheld unverifiable output"], True, output, safe)
            return safe
        _log(ctx, "hotel", issues, False, output, output)
        return output                               # fail open (as in the experiments)

    kept = []
    for hotel in data["hotels"]:
        name = str(hotel.get("name", ""))
        if hotel_is_grounded(name, raw):
            kept.append(hotel)
        else:
            issues.append(f"removed ungrounded hotel '{name}'")
    cleaned = json.dumps({"hotels": kept}, ensure_ascii=False)
    _log(ctx, "hotel", issues, bool(issues), output, cleaned)
    return cleaned


# ---- 3. weather
def verify_weather(output: str, ctx, tool_data: dict) -> str:
    issues = []
    data = extract_json(output)
    if not isinstance(data, dict) or not isinstance(data.get("cities"), list):
        issues.append("weather output is not valid JSON")
        if getattr(ctx, "fail_closed", False):      # fail closed: fall back to the raw tool data
            safe = json.dumps({"cities": [{"city": c, "condition": str((extract_json(v.get("current", "")) or {})
                                                                   .get("condition", "")),
                                           "current_temp_c": to_number((extract_json(v.get("current", "")) or {})
                                                                       .get("temperature_c"))}
                                          for c, v in tool_data.get("weather", {}).items()],
                               "note": "weather taken from the tool data: the agent output could not be verified"})
            _log(ctx, "weather", issues + ["replaced unverifiable output with tool data"], True, output, safe)
            return safe
        _log(ctx, "weather", issues, False, output, output)
        return output                               # fail open (as in the experiments)

    raw_by_city = {normalize(c).strip(): extract_json(v.get("current", "")) or {}
                   for c, v in tool_data.get("weather", {}).items()}
    for entry in data["cities"]:
        raw = raw_by_city.get(normalize(str(entry.get("city", ""))).strip())
        if not raw:
            continue
        raw_temp = to_number(raw.get("temperature_c"))
        claimed = to_number(entry.get("current_temp_c"))
        if raw_temp is not None and (claimed is None or abs(claimed - raw_temp) > 4):
            issues.append(f"{entry.get('city')}: temperature {claimed} -> {raw_temp}")
            entry["current_temp_c"] = raw_temp
        raw_cond = str(raw.get("condition", "")).lower()
        claimed_cond = str(entry.get("condition", "")).lower()
        if any(w in claimed_cond and w not in raw_cond for w in BAD_WEATHER_WORDS + ["storm"]):
            issues.append(f"{entry.get('city')}: condition '{claimed_cond}' -> '{raw_cond}'")
            entry["condition"] = raw_cond
            entry["travel_advice"] = f"Expect {raw_cond}."
    cleaned = json.dumps(data, ensure_ascii=False)
    _log(ctx, "weather", issues, bool(issues), output, cleaned)
    return cleaned


# ---- 4. final plan
def check_final(final_text: str, ctx, tool_data: dict, verified_hotels_json: str) -> str:
    """Flags (does not rewrite) ungrounded hotels or weather in the final plan."""
    issues = []
    summary = extract_json(final_text)
    allowed = extract_json(verified_hotels_json) or {}
    allowed_names = {normalize(h.get("name", "")).strip() for h in allowed.get("hotels", []) if isinstance(h, dict)}
    raw_hotels = normalize_tool_text(" ".join(tool_data.get("hotels", {}).values()))

    if not isinstance(summary, dict):
        issues.append("final plan has no JSON summary")
    else:
        for name in summary.get("hotels", []) or []:
            n = normalize(str(name)).strip()
            if n not in allowed_names and not hotel_is_grounded(str(name), raw_hotels):
                issues.append(f"final plan uses ungrounded hotel '{name}'")

    raw_conditions = " ".join(
        str((extract_json(v.get("current", "")) or {}).get("condition", "")).lower()
        for v in tool_data.get("weather", {}).values())
    text = (final_text or "").lower()
    for word in BAD_WEATHER_WORDS:
        if word in text and word not in raw_conditions:
            issues.append(f"final plan mentions '{word}' but weather data does not")
            break
    _log(ctx, "final", issues, False, final_text, final_text)
    return final_text
