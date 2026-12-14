"""Routing policy: which topology to run for a request, derived from the experiment's results.

Rule (transparent and auditable): within each (tier, trip length) cell, pick the cheapest
topology whose mean constraint satisfaction is within `tolerance` of the best topology in that
cell; break ties by mean tokens. Cells without data fall back to the tier, then to the default.
The policy file stores the per-candidate evidence so every routing decision can be traced back
to measured episodes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .schemas import RouteDecision, TripRequest

DURATIONS = (3, 5, 7)


def nearest_days(days: int) -> int:
    return min(DURATIONS, key=lambda d: (abs(d - days), d))


@dataclass
class Policy:
    cells: dict[str, dict] = field(default_factory=dict)  # "hard-7" -> {"strategy", "candidates"}
    tiers: dict[str, dict] = field(default_factory=dict)  # "hard" -> {"strategy", "candidates"}
    default: str = "single"
    rule: str = "default policy (no results loaded): single agent"
    source: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text())
        return cls(
            cells=d.get("cells", {}),
            tiers=d.get("tiers", {}),
            default=d.get("default", "single"),
            rule=d.get("rule", ""),
            source=d.get("source", {}),
        )

    def to_json(self) -> dict:
        return {
            "rule": self.rule,
            "default": self.default,
            "source": self.source,
            "tiers": self.tiers,
            "cells": self.cells,
        }

    def decide(self, req: TripRequest) -> RouteDecision:
        cell = f"{req.tier}-{nearest_days(req.days)}"
        if cell in self.cells:
            c = self.cells[cell]
            return RouteDecision(
                strategy=c["strategy"],
                cell=cell,
                reason=c.get("reason", self.rule),
                evidence={"candidates": c.get("candidates", [])},
            )
        if req.tier in self.tiers:
            t = self.tiers[req.tier]
            return RouteDecision(
                strategy=t["strategy"],
                cell=cell,
                reason=f"tier-level: {t.get('reason', self.rule)}",
                evidence={"candidates": t.get("candidates", [])},
            )
        return RouteDecision(strategy=self.default, cell=cell, reason=self.rule)


def _choose(g: pd.DataFrame, tolerance: float) -> tuple[str, str, list[dict]]:
    stats = (
        g.groupby("condition")
        .agg(
            n=("micro", "size"),
            micro=("micro", "mean"),
            final_pass=("final_pass", "mean"),
            tokens=("tokens", "mean"),
            cost_usd=("cost_usd", "mean"),
        )
        .reset_index()
    )
    best = stats["micro"].max()
    ok = stats[stats["micro"] >= best - tolerance].sort_values(["cost_usd", "tokens"])
    pick = ok.iloc[0]
    reason = (
        f"cheapest topology within {tolerance:.0%} of the best constraint satisfaction in this cell "
        f"({pick['micro']:.3f} vs best {best:.3f}; ${pick['cost_usd']:.4f} per plan)"
    )
    cands = [
        {k: (round(float(v), 4) if isinstance(v, float) else (int(v) if k == "n" else v)) for k, v in r.items()}
        for r in stats.sort_values("micro", ascending=False).to_dict("records")
    ]
    return str(pick["condition"]), reason, cands


def derive_policy(df: pd.DataFrame, model: str, tolerance: float = 0.02, source: dict | None = None) -> Policy:
    """df: one row per clean episode with condition, level, days, micro, final_pass, tokens, cost_usd."""
    d = df[(df["model"] == model) & (df["fault"] == "none") & (df["error"] == False)]  # noqa: E712
    if d.empty:
        raise ValueError(f"no clean episodes for {model}")
    cells, tiers = {}, {}
    for (lv, days), g in d.groupby(["level", "days"]):
        s, why, cands = _choose(g, tolerance)
        cells[f"{lv}-{int(days)}"] = {"strategy": s, "reason": why, "candidates": cands}
    for lv, g in d.groupby("level"):
        s, why, cands = _choose(g, tolerance)
        tiers[lv] = {"strategy": s, "reason": why, "candidates": cands}
    default, _, _ = _choose(d, tolerance)
    rule = (
        f"Per (tier, length) cell: cheapest topology within {tolerance:.0%} of the best mean constraint "
        f"satisfaction, measured on {model}"
    )
    return Policy(
        cells=cells,
        tiers=tiers,
        default=default,
        rule=rule,
        source={"model": model, "episodes": len(d), **(source or {})},
    )


@dataclass
class PolicySet:
    """One policy per model alias ("haiku", "sonnet"); "*" is the fallback for any model."""

    policies: dict[str, Policy] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> PolicySet:
        p = Path(path)
        if not p.exists():
            return cls({"*": Policy()})
        d = json.loads(p.read_text())
        if "models" not in d:  # a single-model policy file
            return cls({"*": Policy.load(p)})
        out = {}
        for alias, body in d["models"].items():
            out[alias] = Policy(
                cells=body.get("cells", {}),
                tiers=body.get("tiers", {}),
                default=body.get("default", "single"),
                rule=body.get("rule", ""),
                source=body.get("source", {}),
            )
        return cls(out)

    def for_model(self, alias: str) -> Policy:
        return self.policies.get(alias) or self.policies.get("*") or Policy()

    def decide(self, req: TripRequest, alias: str = "*") -> RouteDecision:
        return self.for_model(alias).decide(req)

    def to_json(self) -> dict:
        return {"models": {k: v.to_json() for k, v in self.policies.items()}}
