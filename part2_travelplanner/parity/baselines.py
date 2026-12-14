"""Greedy symbolic planner (no LLM).

Purpose: (1) validate the sandbox -> plan schema -> official evaluator pipeline
end to end on all 180 queries, and (2) give the scripted test model realistic
plans. It is a harness check, not one of the experimental conditions.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

from .data import Task
from .sandbox import Sandbox

MAX_CANDIDATE_CITIES = 12


class GreedyPlanner:
    def __init__(self, sandbox: Sandbox):
        self.sb = sandbox

    # ------------------------------------------------------------ helpers
    def _leg(self, a: str, b: str, date: str, family: str, people: int, lc: dict):
        """Cheapest feasible way to travel a->b on `date` within a mode family. Returns (cost, text) or None."""
        options = []
        if family == "air_taxi":
            if lc.get("transportation") != "no flight":
                fl = self.sb.flights(a, b, date, limit=1)
                if fl:
                    f = fl[0]
                    options.append(
                        (
                            f["price"] * people,
                            f"Flight Number: {f['flight_number']}, from {a} to {b}, Departure Time: {f['dep_time']}, Arrival Time: {f['arr_time']}",
                        )
                    )
            d = self.sb.distance(a, b, "taxi")
            if d:
                options.append(
                    (
                        d["cost"] * math.ceil(people / 4),
                        f"Taxi, from {a} to {b}, duration: {d['duration']}, distance: {d['distance']}, cost: {d['cost']}",
                    )
                )
        else:  # self-driving only
            if lc.get("transportation") == "no self-driving":
                return None
            d = self.sb.distance(a, b, "self-driving")
            if d:
                options.append(
                    (
                        d["cost"] * math.ceil(people / 5),
                        f"Self-driving, from {a} to {b}, duration: {d['duration']}, distance: {d['distance']}, cost: {d['cost']}",
                    )
                )
        return min(options) if options else None

    def _stay(self, city: str, nights: int, task: Task):
        lc = task.local_constraint
        best = None
        for r in self.sb.accommodations(city, lc.get("room type"), lc.get("house rule"), limit=20):
            if r["min_nights"] > nights:
                continue
            nightly = r["price"] * self.sb.rooms_needed(task.people_number, r["max_occupancy"])
            if best is None or nightly < best[0]:
                best = (nightly, r)
        return best

    # --------------------------------------------------------------- plan
    def plan(self, task: Task) -> list[dict] | None:
        n = task.visiting_city_number
        if n == 1:
            candidates = [task.dest]
        else:
            candidates = [c for c in self.sb.cities(task.dest) if c != task.org]
        lc = task.local_constraint
        stays = {}
        for c in candidates:
            s = self._stay(c, 2, task)
            meals = self.sb.restaurants(c, limit=20)
            sights = self.sb.attractions(c, limit=5)
            if s and len(meals) >= 3 and sights:
                stays[c] = s
        usable = sorted(stays, key=lambda c: stays[c][0])[:MAX_CANDIDATE_CITIES]
        if len(usable) < n:
            return None

        leg = lru_cache(maxsize=None)(lambda a, b, d, fam: self._leg(a, b, d, fam, task.people_number, lc))
        dates = task.dates
        best = None
        for route in itertools.permutations(usable, n):
            stops = [task.org, *route, task.org]
            leg_dates = [dates[min(2 * i, len(dates) - 1)] for i in range(n + 1)]
            for fam in ("air_taxi", "self"):
                legs = [leg(stops[i], stops[i + 1], leg_dates[i], fam) for i in range(n + 1)]
                if any(leg is None for leg in legs):
                    continue
                cost = sum(leg[0] for leg in legs) + sum(stays[c][0] * 2 for c in route)
                if best is None or cost < best[0]:
                    best = (cost, route, legs)
        if best is None:
            return None
        _, route, legs = best
        return self._assemble(task, list(route), legs, {c: stays[c][1] for c in route})

    def _assemble(self, task: Task, route: list[str], legs: list, stays: dict) -> list[dict]:
        lc = task.local_constraint
        cuisines = list(lc.get("cuisine") or [])
        used_rest, used_sight = set(), set()
        # city for each day: travel days on 1,3,5,..; the last day returns to origin
        days = []
        for d in range(1, task.days + 1):
            block = min((d - 1) // 2, len(route) - 1)
            city = route[block]
            travel = d % 2 == 1  # days 1,3,5,7 are travel days
            if d == task.days:
                frm, to = route[-1], task.org
            elif travel:
                frm, to = (task.org if block == 0 else route[block - 1]), city
            days.append(
                {"day": d, "city": city, "travel": travel, "frm": frm if travel else None, "to": to if travel else None}
            )

        # restaurants: cover requested cuisines first, then cheapest unused
        need = list(cuisines)

        def pick_restaurant(city: str) -> str:
            nonlocal need
            for cu in list(need):
                for r in self.sb.restaurants(city, cu, limit=20):
                    if r["name"] not in used_rest:
                        used_rest.add(r["name"])
                        need = [x for x in need if x not in r["cuisines"]]
                        return f"{r['name']}, {city}"
            for r in self.sb.restaurants(city, limit=30):
                if r["name"] not in used_rest:
                    used_rest.add(r["name"])
                    need = [x for x in need if x not in r["cuisines"]]
                    return f"{r['name']}, {city}"
            return "-"

        def pick_sight(city: str) -> str:
            for a in self.sb.attractions(city, limit=20):
                if a["name"] not in used_sight:
                    used_sight.add(a["name"])
                    return f"{a['name']}, {city};"
            return "-"

        plan, leg_i = [], 0
        for info in days:
            d, city = info["day"], info["city"]
            if info["travel"]:
                transport = legs[leg_i][1]
                leg_i += 1
                current = f"from {info['frm']} to {info['to']}"
                meals = ("-", "-", "-")
                sight = "-"
            else:
                transport, current = "-", city
                meals = (pick_restaurant(city), pick_restaurant(city), pick_restaurant(city))
                sight = pick_sight(city)
            sleep_city = None if d == task.days else (info["to"] if info["travel"] else city)
            acc = f"{stays[sleep_city]['name']}, {sleep_city}" if sleep_city else "-"
            plan.append(
                {
                    "days": d,
                    "current_city": current,
                    "transportation": transport,
                    "breakfast": meals[0],
                    "attraction": sight,
                    "lunch": meals[1],
                    "dinner": meals[2],
                    "accommodation": acc,
                }
            )
        # cuisines still uncovered: add meals on travel days in a visited (non-origin) city
        for info, day in zip(days, plan, strict=True):
            if not need:
                break
            if info["travel"]:
                c = info["frm"] if info["to"] == task.org else info["to"]
                for slot in ("lunch", "dinner", "breakfast"):
                    if need and day[slot] == "-":
                        before = list(need)
                        pick = pick_restaurant(c)
                        if pick != "-" and need != before:
                            day[slot] = pick
                        elif pick != "-":
                            used_rest.discard(pick.rsplit(", ", 1)[0])
        return plan
