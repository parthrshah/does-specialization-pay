"""Tool gateway: the same six sandbox tools, output format and truncation for every condition.

Roles get least-privilege allowlists. The gateway logs every call and is the
only place where tool-output fault injection (RQ3, single-agent arm) happens.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .sandbox import Sandbox

MAX_LIMIT = 20

ROLE_TOOLS = {
    "transport": ["search_cities", "search_flights", "get_distance"],
    "stay": ["search_accommodations"],
    "dining": ["search_restaurants"],
    "sights": ["search_attractions"],
}
ALL_TOOLS = [t for names in ROLE_TOOLS.values() for t in names]
ROLE_TOOLS["single"] = ALL_TOOLS
TOOL_ROLE = {t: r for r, names in ROLE_TOOLS.items() if r != "single" for t in names}


class CitiesArgs(BaseModel):
    state: str = Field(description="US state name, e.g. 'Texas'")


class FlightArgs(BaseModel):
    origin: str = Field(description="departure city")
    destination: str = Field(description="arrival city")
    date: str = Field(description="YYYY-MM-DD")
    limit: int = Field(10, description="max rows (cheapest first)")


class DistanceArgs(BaseModel):
    origin: str
    destination: str
    mode: Literal["self-driving", "taxi"] = "self-driving"


class AccommodationArgs(BaseModel):
    city: str
    room_type: Literal["entire room", "private room", "shared room", "not shared room"] | None = None
    allow: Literal["smoking", "parties", "children under 10", "visitors", "pets"] | None = Field(
        None, description="house rule the stay must allow"
    )
    max_price: float | None = Field(None, description="max price per night")
    limit: int = 10


class RestaurantArgs(BaseModel):
    city: str
    cuisine: str | None = Field(None, description="e.g. 'Chinese', 'Italian', 'American'")
    limit: int = 10


class AttractionArgs(BaseModel):
    city: str
    limit: int = 10


def _money(x) -> str:
    x = float(x)
    return f"${int(x)}" if x.is_integer() else f"${x:.2f}"


class ToolGateway:
    def __init__(self, sandbox: Sandbox, faults=None, default_limit: int = 10):
        self.sb = sandbox
        self.faults = faults
        self.default_limit = default_limit
        self.calls: Counter = Counter()
        self.log: list[dict] = []
        self._tools = {
            "search_cities": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "search_cities", kw),
                name="search_cities",
                description="List the cities in a US state that the database covers.",
                args_schema=CitiesArgs,
            ),
            "search_flights": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "search_flights", kw),
                name="search_flights",
                description="Flights between two cities on one date, cheapest first. Price is per person.",
                args_schema=FlightArgs,
            ),
            "get_distance": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "get_distance", kw),
                name="get_distance",
                description="Ground travel (self-driving or taxi) between two cities: duration, distance and cost per vehicle.",
                args_schema=DistanceArgs,
            ),
            "search_accommodations": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "search_accommodations", kw),
                name="search_accommodations",
                description="Accommodations in a city, cheapest first, optionally filtered by room type, an allowed house rule and max price.",
                args_schema=AccommodationArgs,
            ),
            "search_restaurants": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "search_restaurants", kw),
                name="search_restaurants",
                description="Restaurants in a city, cheapest first, optionally only those serving a cuisine. Cost is per person.",
                args_schema=RestaurantArgs,
            ),
            "search_attractions": StructuredTool.from_function(
                func=lambda **kw: self.execute(None, "search_attractions", kw),
                name="search_attractions",
                description="Attractions in a city.",
                args_schema=AttractionArgs,
            ),
        }

    def tools_for(self, role: str) -> list[StructuredTool]:
        return [self._tools[n] for n in ROLE_TOOLS[role]]

    # ------------------------------------------------------------------ run
    def execute(self, role: str | None, name: str, args: dict) -> str:
        if role is not None and name not in ROLE_TOOLS.get(role, []):
            out = f"Error: tool '{name}' is not available to the {role} agent."
        elif name not in self._tools:
            out = f"Error: unknown tool '{name}'."
        else:
            try:
                out = self._run(name, dict(args or {}))
            except Exception as e:  # noqa: BLE001 - malformed args from the model go back to it as text
                out = f"Error: {type(e).__name__}: {e}"
        if self.faults is not None:
            out = self.faults.on_tool_output(name, args or {}, out)
        self.calls[name] += 1
        self.log.append({"role": role, "tool": name, "args": args, "chars": len(out)})
        return out

    def _lim(self, args: dict) -> int:
        try:
            return max(1, min(int(args.get("limit") or self.default_limit), MAX_LIMIT))
        except (TypeError, ValueError):
            return self.default_limit

    def _run(self, name: str, a: dict) -> str:
        sb = self.sb
        if name == "search_cities":
            cities = sb.cities(a["state"])
            return (
                f"Cities in {a['state']}: {', '.join(cities)}"
                if cities
                else f"No cities found for state '{a['state']}'."
            )
        if name == "search_flights":
            rows = sb.flights(a["origin"], a["destination"], a["date"], self._lim(a))
            if not rows:
                return f"No flights from {a['origin']} to {a['destination']} on {a['date']}."
            head = f"Flights {a['origin']} to {a['destination']} on {a['date']} (cheapest first):"
            return "\n".join(
                [head]
                + [
                    f"- Flight {r['flight_number']}, {a['origin']} to {a['destination']}, {a['date']} | "
                    f"{_money(r['price'])}/person | dep {r['dep_time']} arr {r['arr_time']} ({r['elapsed']})"
                    for r in rows
                ]
            )
        if name == "get_distance":
            mode = a.get("mode") or "self-driving"
            d = sb.distance(a["origin"], a["destination"], mode)
            if not d:
                return f"No {mode} route from {a['origin']} to {a['destination']}."
            label = "Self-driving" if d["mode"] == "self-driving" else "Taxi"
            seats = "5 seats per car" if d["mode"] == "self-driving" else "4 seats per taxi"
            return (
                f"- {label}, from {d['origin']} to {d['destination']} | duration: {d['duration']}, "
                f"distance: {d['distance']}, cost: {d['cost']} per vehicle ({seats})"
            )
        if name == "search_accommodations":
            rows = sb.accommodations(a["city"], a.get("room_type"), a.get("allow"), a.get("max_price"), self._lim(a))
            filt = ", ".join(f"{k}={a[k]}" for k in ("room_type", "allow", "max_price") if a.get(k))
            if not rows:
                return f"No accommodations in {a['city']}" + (f" matching {filt}." if filt else ".")
            head = f"Accommodations in {a['city']} (cheapest first{'; ' + filt if filt else ''}):"
            return "\n".join(
                [head]
                + [
                    f"- {r['name']}, {r['city']} | {_money(r['price'])}/night | {r['room_type']} | "
                    f"max occupancy {int(r['max_occupancy'])} | min nights {int(r['min_nights'])} | rules: {r['house_rules']}"
                    for r in rows
                ]
            )
        if name == "search_restaurants":
            rows = sb.restaurants(a["city"], a.get("cuisine"), self._lim(a))
            if not rows:
                return f"No restaurants in {a['city']}" + (f" serving {a['cuisine']}." if a.get("cuisine") else ".")
            head = (
                f"Restaurants in {a['city']} (cheapest first{'; cuisine=' + a['cuisine'] if a.get('cuisine') else ''}):"
            )
            return "\n".join(
                [head]
                + [
                    f"- {r['name']}, {r['city']} | avg {_money(r['avg_cost'])}/person | cuisines: {r['cuisines']} | rating {r['rating']}"
                    for r in rows
                ]
            )
        if name == "search_attractions":
            rows = sb.attractions(a["city"], self._lim(a))
            if not rows:
                return f"No attractions in {a['city']}."
            return "\n".join([f"Attractions in {a['city']}:"] + [f"- {r['name']}, {r['city']}" for r in rows])
        raise KeyError(name)
