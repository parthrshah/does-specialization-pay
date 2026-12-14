"""TravelPlanner task loading (validation split = 180 queries, 60 per tier)."""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

LEVELS = ("easy", "medium", "hard")
DURATIONS = (3, 5, 7)


@dataclass(frozen=True)
class Task:
    idx: int  # 1-based position in the split (the official evaluator's order)
    split: str
    query: str
    org: str
    dest: str
    days: int
    visiting_city_number: int
    dates: tuple[str, ...]
    people_number: int
    local_constraint: dict = field(hash=False, compare=False)
    budget: int = 0
    level: str = "easy"

    @property
    def cell(self) -> tuple[str, int]:
        return (self.level, self.days)

    @property
    def n_hard_constraints(self) -> int:
        """Budget plus every non-null local constraint."""
        return 1 + sum(v is not None for v in self.local_constraint.values())

    def query_data(self) -> dict:
        """Dict in the exact shape the official evaluator expects."""
        return {
            "org": self.org,
            "dest": self.dest,
            "days": self.days,
            "visiting_city_number": self.visiting_city_number,
            "date": list(self.dates),
            "people_number": self.people_number,
            "local_constraint": dict(self.local_constraint),
            "budget": self.budget,
            "query": self.query,
            "level": self.level,
        }


def _parse(value):
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def load_tasks(split: str = "validation", data_dir: str | Path = "data") -> list[Task]:
    path = Path(data_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/download_data.py` first")
    df = pd.read_csv(path)
    tasks = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        tasks.append(
            Task(
                idx=i,
                split=split,
                query=row.query,
                org=row.org,
                dest=row.dest,
                days=int(row.days),
                visiting_city_number=int(row.visiting_city_number),
                dates=tuple(_parse(row.date)),
                people_number=int(row.people_number),
                local_constraint=_parse(row.local_constraint),
                budget=int(row.budget),
                level=row.level,
            )
        )
    return tasks


def load_gold_plans(data_dir: str | Path = "data") -> dict[int, list[dict]]:
    """Human-annotated plans from the 45-query training split, keyed by task idx."""
    df = pd.read_csv(Path(data_dir) / "train.csv")
    gold = {}
    for i, raw in enumerate(df["annotated_plan"], start=1):
        parsed = _parse(raw)
        plan = parsed[1] if isinstance(parsed, list) and len(parsed) == 2 else parsed
        gold[i] = [d for d in plan if d]
    return gold


def select_tasks(
    tasks: list[Task],
    levels: list[str] | None = None,
    days: list[int] | None = None,
    per_cell: int | None = None,
    seed: int = 0,
    indices: list[int] | None = None,
) -> list[Task]:
    """Filter, then optionally take a stratified sample of `per_cell` per (level, days)."""
    out = [t for t in tasks if (levels is None or t.level in levels) and (days is None or t.days in days)]
    if indices:
        wanted = set(indices)
        out = [t for t in out if t.idx in wanted]
    if per_cell:
        rng = random.Random(seed)
        by_cell: dict[tuple, list[Task]] = {}
        for t in out:
            by_cell.setdefault(t.cell, []).append(t)
        picked = []
        for cell in sorted(by_cell):
            group = by_cell[cell]
            picked += rng.sample(group, min(per_cell, len(group)))
        out = sorted(picked, key=lambda t: t.idx)
    return out


def interleave_cells(tasks: list[Task], seed: int = 0) -> list[Task]:
    """Seeded shuffle within each (tier, length) cell, then round-robin across cells.

    Any prefix of the result is (nearly) balanced across the 3 x 3 design, so a run stopped
    early by the spend cap still yields a stratified, paired subset.
    """
    rng = random.Random(seed)
    cells: dict[tuple, list[Task]] = {}
    for t in sorted(tasks, key=lambda t: t.idx):
        cells.setdefault(t.cell, []).append(t)
    for group in cells.values():
        rng.shuffle(group)
    order, keys = [], sorted(cells)
    while any(cells[k] for k in keys):
        for k in keys:
            if cells[k]:
                order.append(cells[k].pop(0))
    return order
