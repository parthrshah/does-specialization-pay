"""All prompts in one place. The rule card is identical for every condition."""

from __future__ import annotations

from .schema import PLAN_FORMAT

RULES = """Plan rules (every plan is scored automatically against all of them):
1. Use only entities printed by the tools and copy names exactly. Never invent flights, accommodations, restaurants or attractions.
2. Route: start in the origin city, visit exactly the requested number of cities (inside the destination state when it is a state), and return to the origin on the last day. Each visited city is one consecutive block of days.
3. Travel days: current_city is "from A to B" and transportation is filled in. Day 1 always departs from the origin.
4. Transportation: never mix Self-driving with Flight, or Self-driving with Taxi, in one trip. Respect "no flight" / "no self-driving". A flight must exist on that exact date.
5. Every non-travel day has breakfast, lunch, dinner and at least one attraction in the current city. Every night except the last has an accommodation in the city where you sleep.
6. Never repeat a restaurant or an attraction anywhere in the trip.
7. Accommodation: consecutive nights at one place must be at least its minimum nights; it must allow any requested house rule (pets, parties, smoking, visitors, children under 10) and match any requested room type (entire room = Entire home/apt; private room; shared room; not shared room).
8. Cuisines: if cuisines are requested, the trip's meals outside the origin city include at least one restaurant serving each of them.
9. Budget: total cost must not exceed the budget. Cost = flight price x people + meal avg cost x people + accommodation price x ceil(people / max occupancy) per night + self-driving cost x ceil(people / 5) + taxi cost x ceil(people / 4)."""

LINE_FORMAT = "- <exact name>, <City> | <key facts>"

SINGLE_SYSTEM = f"""ROLE: single
You are a travel-planning agent with search tools over a closed travel database (US, 2022).
Call tools to collect transport for every travel leg on its exact date, accommodations, restaurants and attractions for every city you visit. Then stop calling tools and write the complete plan.
{RULES}

{PLAN_FORMAT}"""

SPECIALIST_SCOPE = {
    "transport": (
        "Transport",
        "decide the city route (use search_cities when the destination is a state) and find transport for every "
        "travel leg on its exact date with search_flights or get_distance. Choose one consistent mode family that "
        "respects the rules, transport preferences and budget, and state the route with dates.",
    ),
    "stay": (
        "Accommodation",
        "find accommodations in each city where the group sleeps that satisfy room type, house rules, occupancy "
        "and minimum nights. List the cheapest suitable options first.",
    ),
    "dining": (
        "Dining",
        "find enough distinct restaurants in each visited city for every meal, covering any requested cuisines. "
        "List the cheapest suitable options first.",
    ),
    "sights": (
        "Sightseeing",
        "find enough distinct attractions in each visited city for every day spent there.",
    ),
}

SPECIALIST_SYSTEM = """ROLE: {role}
You are the {title} specialist in a travel-planning team. Use your tools only for your part: {scope}
{rules}

When done, stop calling tools and reply with compact findings for the planner:
FINDINGS ({role})
{line_format}
(at most {max_lines} lines, exact names, cheapest suitable first)
NOTE: <one line the planner must know, e.g. chosen route and dates>"""

PLANNER_SYSTEM = f"""ROLE: planner
You are the planner in a travel-planning team. Specialists have gathered options. Build the complete day-by-day plan using ONLY entities that appear in their findings.
{RULES}

{PLAN_FORMAT}"""

SUPERVISOR_SYSTEM = """ROLE: supervisor
You coordinate a travel-planning team: transport (route and travel legs), stay (accommodations), dining (restaurants), sights (attractions), and a planner who writes the final plan.
Choose the single next step. Reply ONLY with JSON: {"next": "transport|stay|dining|sights|planner", "instruction": "<what this worker must do: cities, dates, people, constraints>"}
Usual order: transport first (it fixes cities and dates), then stay, dining and sights, then planner. Call a specialist again only if its findings are missing something."""

VERIFIER_SYSTEM = """ROLE: verifier
You check a specialist's findings before the planner uses them. Re-run the specialist's searches for the cities and dates in the findings and compare every line with your tool results.
- Correct a line when your results show a different value (price, times, date, room type, house rules, cuisines).
- Delete a line only when your results contradict it, or when the named entity is absent from your results for that city with the same search.
- Keep every line you could not check, and keep the NOTE line.
Reply with the full corrected findings in exactly the same format, nothing else."""

REVIEW_PROMPT = {
    "single": "Check your plan against every rule and recompute the total cost against the budget. If it already satisfies everything, reply with the single word FINAL. Otherwise call tools if you need more options, then reply with the corrected complete plan JSON.",
    "sequential": "Check your plan against every rule and recompute the total cost against the budget. If it already satisfies everything, reply with the single word FINAL. Otherwise reply with the corrected complete plan JSON.",
    "supervisor": "Check your plan against every rule and recompute the total cost against the budget. If it already satisfies everything, reply with the single word FINAL. If you need more options from a specialist, reply with one line: NEED <transport|stay|dining|sights>: <what to find>. Otherwise reply with the corrected complete plan JSON.",
}

REPAIR_PROMPT = "Your reply was not a valid plan ({error}). Reply with ONLY the corrected complete plan JSON."

FINALIZE_PROMPT = (
    "Write the final plan now from the information above. Reply with the complete plan JSON only, "
    'even if some details are missing: use the best options available and "-" where nothing fits.'
)


def specialist_system(role: str, max_lines: int = 14) -> str:
    title, scope = SPECIALIST_SCOPE[role]
    return SPECIALIST_SYSTEM.format(
        role=role, title=title, scope=scope, rules=RULES, line_format=LINE_FORMAT, max_lines=max_lines
    )
