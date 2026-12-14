"""Final-plan contract shared by every condition (TravelPlanner day format)."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError, field_validator

PLAN_KEYS = ("days", "current_city", "transportation", "breakfast", "attraction", "lunch", "dinner", "accommodation")


class DayPlan(BaseModel):
    days: int = Field(ge=1, le=7)
    current_city: str
    transportation: str = "-"
    breakfast: str = "-"
    attraction: str = "-"
    lunch: str = "-"
    dinner: str = "-"
    accommodation: str = "-"

    @field_validator("*", mode="before")
    @classmethod
    def _clean(cls, v):
        if v is None:
            return "-"
        if isinstance(v, str):
            return v.strip() or "-"
        return v

    @field_validator("attraction")
    @classmethod
    def _attraction_format(cls, v: str) -> str:
        # The evaluator splits on ';' and drops the last piece, so a trailing ';' is required.
        if v != "-" and not v.endswith(";"):
            v = v + ";"
        return v


class TravelPlan(BaseModel):
    plan: list[DayPlan]

    def to_official(self) -> list[dict]:
        return [d.model_dump() for d in sorted(self.plan, key=lambda d: d.days)]


PLAN_FORMAT = """Return ONLY a JSON object: {"plan": [ {day 1}, ..., {day N} ]} with exactly one object per trip day.
Each day object has these string fields (use "-" when not applicable):
  "days": day number (integer)
  "current_city": "from <A> to <B>" on a travel day, otherwise "<City>"
  "transportation": "Flight Number: <F#######>, from <A> to <B>, Departure Time: <HH:MM>, Arrival Time: <HH:MM>"
                    | "Self-driving, from <A> to <B>, duration: <d>, distance: <x km>, cost: <n>"
                    | "Taxi, from <A> to <B>, duration: <d>, distance: <x km>, cost: <n>" | "-"
  "breakfast" / "lunch" / "dinner": "<Restaurant Name>, <City>" | "-"
  "attraction": "<Attraction>, <City>;<Attraction>, <City>;"  (each item ends with ';') | "-"
  "accommodation": "<Accommodation Name>, <City>" | "-" (use "-" on the last day)
Copy names exactly as the tools printed them.
Always reply with the complete plan JSON, even when some information is missing: use the best options you have and
fill every field you can. Never reply with an explanation or a refusal instead of the plan."""


def extract_json(text: str):
    """Pull the first JSON object/array out of a model reply (tolerates code fences)."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    candidates = fenced + [text]
    for cand in candidates:
        cand = cand.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            end = cand.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


def parse_plan(text: str, expected_days: int) -> tuple[list[dict] | None, str | None]:
    """Return (official-format plan, error). Structural validation only - no constraint checks."""
    data = extract_json(text)
    if data is None:
        return None, "no JSON object found"
    if isinstance(data, list):
        data = {"plan": data}
    if isinstance(data, dict) and "plan" not in data:
        return None, "JSON has no 'plan' key"
    try:
        plan = TravelPlan.model_validate(data).to_official()
    except ValidationError as e:
        return None, f"schema error: {e.errors()[0]['msg']} at {e.errors()[0]['loc']}"
    if len(plan) != expected_days:
        return None, f"plan has {len(plan)} days, expected {expected_days}"
    return plan, None
