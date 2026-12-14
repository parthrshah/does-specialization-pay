"""Turn a free-text trip request into the task spec the planner and the grader use.

Deterministic first (regular expressions over the phrasing TripMate users and the 15 benchmark
tasks use), so the same request always yields the same checks. The spec has the same keys as a
task in part1_tripmate/experiments/tasks.json: days, cities, budget_usd, must_mention.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Hotel / transport / food rules the grader can check, in the order they are tested.
# Each entry: (regex on the lower-cased request, keyword the plan must mention, label for the UI)
RULES: list[tuple[str, str, str]] = [
    (r"\b4[- ]star\b", "4-star", "4-star hotels"),
    (r"\bbreakfast\b", "breakfast", "Hotel with free breakfast"),
    (r"\btrain station\b", "train station", "Hotel near a train station"),
    (r"\bmetro\b", "metro", "Hotel near a metro station"),
    (r"\bfamily room\b", "family room", "Hotel with a family room"),
    (r"\bpool\b", "pool", "Hotel with a pool"),
    (r"\bbullet train\b", "bullet train", "Bullet train between cities"),
    (r"\bby train\b", "train", "Train between cities"),
    (r"\bdomestic flights?\b", "domestic flight", "Domestic flights between cities"),
    (r"\bbudget flights?\b", "flight", "Budget flights between cities"),
]
DIET_WORDS = ("vegetarian", "vegan", "halal", "gluten-free")

NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14}


@dataclass
class TripSpec:
    request: str
    days: int | None = None
    origin: str | None = None
    cities: list[str] = field(default_factory=list)
    budget_usd: float | None = None
    must_mention: list[str] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def tier(self) -> str:
        """Same tiers as the benchmark: hard = 3+ cities or 3+ extra rules, medium = 2 cities or 1+ rule."""
        if len(self.cities) >= 3 or len(self.must_mention) >= 3:
            return "hard"
        if len(self.cities) == 2 or self.must_mention:
            return "medium"
        return "easy"

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_task(self) -> dict:
        return {"id": "live", "tier": self.tier, "request": self.request, "days": self.days,
                "cities": self.cities, "budget_usd": self.budget_usd, "must_mention": self.must_mention}


def _split_places(segment: str) -> list[str]:
    parts = re.split(r",\s*|\s+and\s+|\s*&\s*", segment.strip())
    return [p.strip(" .") for p in parts if p.strip(" .")]


def parse_request(text: str, known_cities: list[str] | None = None) -> TripSpec:
    text = " ".join((text or "").split())
    spec = TripSpec(request=text)
    low = text.lower()
    if not text:
        spec.problems.append("The request is empty.")
        return spec

    m = re.search(r"\b(\d{1,2})[- ]?days?\b", low) or re.search(r"\b(\d{1,2})[- ]?nights?\b", low)
    if m:
        spec.days = int(m.group(1))
    else:
        m = re.search(r"\b(" + "|".join(NUMBER_WORDS) + r")[- ]days?\b", low)
        spec.days = NUMBER_WORDS[m.group(1)] if m else None
    if not spec.days:
        spec.problems.append("Say how long the trip is, e.g. '5-day trip'.")
    elif not 1 <= spec.days <= 14:
        spec.problems.append("Trips of 1 to 14 days are supported.")

    m = re.search(r"(?:under|below|less than|max(?:imum)?|budget of|within)\s*(?:us)?\$\s*([\d,]+(?:\.\d+)?)\s*(k)?",
                  low)
    if m:
        value = float(m.group(1).replace(",", ""))
        spec.budget_usd = value * 1000 if m.group(2) else value
    else:
        spec.problems.append("Give a budget in US dollars, e.g. 'under $2,500'.")

    m = re.search(r"\bfrom\s+([A-Z][\w .'-]*?)\s+to\s+", text)
    spec.origin = m.group(1).strip() if m else None

    # destinations: the place list after " to ", up to a date, a budget or the end of the sentence
    m = re.search(r"\bto\s+(.+?)(?:,\s*(?:in\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
                  r"|,?\s*(?:under|below|for|with|in\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec))\b|\.|$)",
                  text, flags=re.IGNORECASE)
    places = _split_places(m.group(1)) if m else []
    if known_cities:
        by_lower = {c.lower(): c for c in known_cities}
        found = [by_lower[p.lower()] for p in places if p.lower() in by_lower]
        # also catch known cities written anywhere after "to" (e.g. "to Japan: Tokyo and Kyoto")
        tail = text[m.start():] if m else text
        for city in known_cities:
            if re.search(rf"\b{re.escape(city)}\b", tail, flags=re.IGNORECASE) and city not in found:
                if not spec.origin or city.lower() != spec.origin.lower():
                    found.append(city)
        order = {c: tail.lower().find(c.lower()) for c in found}
        spec.cities = sorted(found, key=lambda c: order[c])
        unknown = [p for p in places if p.lower() not in by_lower and p[:1].isupper()]
        if unknown and not spec.cities:
            spec.cities = unknown
    else:
        spec.cities = places
    if not spec.cities:
        spec.problems.append("Name the destination city or cities, e.g. 'to Rome and Florence'.")
    elif len(spec.cities) > 4:
        spec.problems.append("Up to 4 destination cities are supported.")

    for pattern, keyword, label in RULES:
        if re.search(pattern, low) and keyword not in spec.must_mention:
            spec.must_mention.append(keyword)
            spec.labels[keyword] = label
    for word in DIET_WORDS:
        if re.search(rf"\b{word}\b", low):
            spec.must_mention.append(word)
            daily = re.search(rf"\b{word}\b[^.]*\b(every|each)\s+day\b", low) is not None
            spec.labels[word] = f"{word.capitalize()} food" + (" every day" if daily else "")
    return spec
