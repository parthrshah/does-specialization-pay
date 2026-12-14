"""Closed-world TravelPlanner sandbox backed by DuckDB.

Rows are filtered exactly like the official TravelPlanner tools
(`read_csv().dropna()`), so an agent can never see an entity that the
official "Within Sandbox" check would reject. Cost formulas mirror
`evaluation/hard_constraint.py`.
"""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path

import duckdb
import pandas as pd

ROOM_TYPES = {
    "entire room": ["Entire home/apt"],
    "private room": ["Private room"],
    "shared room": ["Shared room"],
    "not shared room": ["Entire home/apt", "Private room"],
}
HOUSE_RULES = ("smoking", "parties", "children under 10", "visitors", "pets")


def strip_state(name: str) -> str:
    """'Pittsburgh(Pennsylvania)' -> 'Pittsburgh' (same rule as the evaluator)."""
    m = re.search(r"^(.*?)\([^)]*\)", name or "")
    return (m.group(1) if m else (name or "")).strip()


def _km(distance: str) -> float | None:
    try:
        return float(str(distance).replace("km", "").replace(",", "").strip())
    except ValueError:
        return None


FLIGHTS_SQL = """
CREATE TABLE flights AS
SELECT "Flight Number" AS flight_number, CAST(Price AS INTEGER) AS price,
       DepTime AS dep_time, ArrTime AS arr_time, ActualElapsedTime AS elapsed,
       CAST(FlightDate AS VARCHAR) AS date, OriginCityName AS origin,
       DestCityName AS destination, Distance AS distance
FROM read_csv('{path}', header=true, all_varchar=true)
WHERE "Flight Number" IS NOT NULL AND Price IS NOT NULL AND DepTime IS NOT NULL
  AND ArrTime IS NOT NULL AND ActualElapsedTime IS NOT NULL AND FlightDate IS NOT NULL
  AND OriginCityName IS NOT NULL AND DestCityName IS NOT NULL AND Distance IS NOT NULL
"""


class Sandbox:
    def __init__(self, data_dir: str | Path = "data", db_path: str | Path | None = None):
        self.data_dir = Path(data_dir)
        self.src = self.data_dir / "database"
        self.db_path = Path(db_path) if db_path else self.data_dir / "sandbox.duckdb"
        if not self.db_path.exists():
            self._build()
        self._con = duckdb.connect(str(self.db_path), read_only=True)
        self._local = threading.local()
        self.city_state: dict[str, str] = {}
        for line in (self.src / "background/citySet_with_states.txt").read_text().strip().split("\n"):
            city, state = line.split("\t")
            self.city_state[city] = state
        self.state_cities: dict[str, list[str]] = {}
        for city, state in self.city_state.items():
            self.state_cities.setdefault(state, []).append(city)

    # ---------------------------------------------------------------- build
    def _build(self) -> None:
        tmp = self.db_path.with_suffix(".building")
        if tmp.exists():
            tmp.unlink()
        con = duckdb.connect(str(tmp))
        acc = pd.read_csv(self.src / "accommodations/clean_accommodations_2022.csv").dropna()[
            [
                "NAME",
                "price",
                "room type",
                "house_rules",
                "minimum nights",
                "maximum occupancy",
                "review rate number",
                "city",
            ]
        ]
        acc.columns = ["name", "price", "room_type", "house_rules", "min_nights", "max_occupancy", "rating", "city"]
        rest = pd.read_csv(self.src / "restaurants/clean_restaurant_2022.csv").dropna()[
            ["Name", "Average Cost", "Cuisines", "Aggregate Rating", "City"]
        ]
        rest.columns = ["name", "avg_cost", "cuisines", "rating", "city"]
        attr = pd.read_csv(self.src / "attractions/attractions.csv").dropna()[
            ["Name", "Latitude", "Longitude", "Address", "Phone", "Website", "City"]
        ]
        attr = attr[["Name", "Address", "City"]]
        attr.columns = ["name", "address", "city"]
        dist = pd.read_csv(self.src / "googleDistanceMatrix/distance.csv")[
            ["origin", "destination", "duration", "distance"]
        ]
        for name, df in {"accommodations": acc, "restaurants": rest, "attractions": attr, "distances": dist}.items():
            con.register("df_tmp", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM df_tmp")  # noqa: S608 - fixed table names
            con.unregister("df_tmp")
        flights = str(self.src / "flights/clean_Flights_2022.csv")
        con.execute(FLIGHTS_SQL.replace("{path}", flights.replace("'", "''")))  # internal path, quoted
        con.execute("CREATE INDEX flights_route ON flights(origin, destination, date)")
        con.execute("CREATE INDEX flights_number ON flights(flight_number)")
        con.close()
        tmp.rename(self.db_path)

    def _cur(self) -> duckdb.DuckDBPyConnection:
        cur = getattr(self._local, "cur", None)
        if cur is None:
            cur = self._local.cur = self._con.cursor()
        return cur

    def _rows(self, sql: str, params: list) -> list[dict]:
        cur = self._cur()
        res = cur.execute(sql, params)
        cols = [d[0] for d in res.description]
        return [dict(zip(cols, r, strict=True)) for r in res.fetchall()]

    # ---------------------------------------------------------------- tools
    def cities(self, state: str) -> list[str]:
        return sorted(self.state_cities.get(state.strip(), []))

    def flights(self, origin: str, destination: str, date: str, limit: int = 10) -> list[dict]:
        return self._rows(
            "SELECT flight_number, price, dep_time, arr_time, elapsed FROM flights "
            "WHERE origin = ? AND destination = ? AND date = ? ORDER BY price, dep_time LIMIT ?",
            [strip_state(origin), strip_state(destination), date.strip(), int(limit)],
        )

    def distance(self, origin: str, destination: str, mode: str) -> dict | None:
        """Mirrors GoogleDistanceMatrix.run_for_evaluation: None when no valid route."""
        o, d = strip_state(origin), strip_state(destination)
        rows = self._rows(
            "SELECT duration, distance FROM distances WHERE origin = ? AND destination = ? LIMIT 1", [o, d]
        )
        if not rows or rows[0]["duration"] is None or rows[0]["distance"] is None:
            return None
        duration, distance = str(rows[0]["duration"]), str(rows[0]["distance"])
        if duration == "nan" or distance == "nan" or "day" in duration:
            return None
        km = _km(distance)
        if km is None:
            return None
        mode = "taxi" if "taxi" in mode.lower() else "self-driving"
        cost = int(km * 0.05) if mode == "self-driving" else int(km)
        return {"mode": mode, "origin": o, "destination": d, "duration": duration, "distance": distance, "cost": cost}

    def accommodations(
        self,
        city: str,
        room_type: str | None = None,
        allow: str | None = None,
        max_price: float | None = None,
        limit: int = 10,
    ) -> list[dict]:
        sql = "SELECT name, price, room_type, house_rules, min_nights, max_occupancy, rating, city FROM accommodations WHERE city = ?"
        params: list = [strip_state(city)]
        if room_type and room_type.lower() in ROOM_TYPES:
            types = ROOM_TYPES[room_type.lower()]
            sql += f" AND room_type IN ({','.join('?' * len(types))})"
            params += types
        if allow and allow.lower() in HOUSE_RULES:
            sql += " AND house_rules NOT LIKE ?"
            params.append(f"%No {allow.lower()}%")
        if max_price:
            sql += " AND price <= ?"
            params.append(float(max_price))
        sql += " ORDER BY price, name LIMIT ?"
        params.append(int(limit))
        return self._rows(sql, params)

    def restaurants(self, city: str, cuisine: str | None = None, limit: int = 10) -> list[dict]:
        sql = "SELECT name, avg_cost, cuisines, rating, city FROM restaurants WHERE city = ?"
        params: list = [strip_state(city)]
        if cuisine:
            sql += " AND cuisines LIKE ?"
            params.append(f"%{cuisine.strip()}%")
        sql += " ORDER BY avg_cost, name LIMIT ?"
        params.append(int(limit))
        return self._rows(sql, params)

    def attractions(self, city: str, limit: int = 10) -> list[dict]:
        return self._rows(
            "SELECT name, city FROM attractions WHERE city = ? ORDER BY name LIMIT ?",
            [strip_state(city), int(limit)],
        )

    # ------------------------------------------------------- lookups / costs
    def entity_exists(self, kind: str, name: str, city: str) -> bool:
        """Grounding check used only by the optional guardrail ablation."""
        city = strip_state(city)
        if kind == "flight":
            return bool(self._rows("SELECT 1 FROM flights WHERE flight_number = ? LIMIT 1", [name]))
        table, col = {
            "accommodation": ("accommodations", "name"),
            "restaurant": ("restaurants", "name"),
            "attraction": ("attractions", "name"),
        }[kind]
        # table/column come from the fixed mapping above; values are bound parameters
        sql = f"SELECT 1 FROM {table} WHERE {col} = ? AND city = ? LIMIT 1"  # noqa: S608
        return bool(self._rows(sql, [name.strip(), city]))

    def flight_by_number(self, number: str) -> dict | None:
        rows = self._rows(
            "SELECT flight_number, price, dep_time, arr_time, date, origin, destination FROM flights WHERE flight_number = ? LIMIT 1",
            [number],
        )
        return rows[0] if rows else None

    @staticmethod
    def rooms_needed(people: int, max_occupancy: float) -> int:
        return math.ceil(people / max(float(max_occupancy), 1.0))
