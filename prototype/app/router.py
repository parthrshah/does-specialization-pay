"""Evidence-based design router.

`policy.json` is generated from the experiment results by `analysis/make_policy.py`. For each model
and difficulty tier it records how often each equal-compute design produced a valid plan, and
which design to use. The router never guesses: a model without TripMate evidence falls back to the
design that led the controlled Part 2 study (single agent), and says so.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

POLICY_FILE = Path(__file__).resolve().parents[1] / "policy.json"

DESIGNS = {
    "single": "Single agent (draft + self-revision)",
    "single_dbd": "Single agent, day by day",
    "pipeline": "Specialist pipeline (5 agents)",
    "pipeline_dbd": "Specialist pipeline, day by day",
    "hub": "Supervisor hub (5 agents + supervisor)",
}


@dataclass
class Decision:
    design: str
    auto: bool
    rationale: str
    evidence: list[dict] = field(default_factory=list)


class Router:
    def __init__(self, policy_file: Path = POLICY_FILE):
        self.policy = json.loads(Path(policy_file).read_text(encoding="utf-8"))

    def model_policy(self, model_key: str) -> dict | None:
        return self.policy.get("models", {}).get(model_key)

    def reference_tokens(self, model_key: str, tier: str) -> int | None:
        mp = self.model_policy(model_key) or {}
        return (mp.get("reference_tokens") or {}).get(tier)

    def evidence(self, model_key: str, tier: str) -> list[dict]:
        mp = self.model_policy(model_key) or {}
        rows = [dict(design=d, label=DESIGNS.get(d, d), **cells[tier])
                for d, cells in (mp.get("evidence") or {}).items() if tier in cells and d in DESIGNS]
        return sorted(rows, key=lambda r: (-r["valid"], r["tokens"]))

    def choose(self, model_key: str, tier: str, requested: str | None = None) -> Decision:
        rows = self.evidence(model_key, tier)
        if requested and requested != "auto":
            if requested not in DESIGNS:
                raise ValueError(f"unknown design {requested!r}; choose one of {', '.join(DESIGNS)} or auto")
            return Decision(requested, False, f"You chose: {DESIGNS[requested]}.", rows)
        mp = self.model_policy(model_key)
        if not mp:
            return Decision("single", True, self.policy.get("fallback_rationale", "No TripMate evidence for "
                            "this model: using the single agent, which led every team in the controlled Part 2 study."), rows)
        design = mp["recommended"][tier]
        # the decision rule pools medium and hard trips (see analysis/make_policy.py); quote what it used
        tiers = ("medium", "hard") if tier in ("medium", "hard") else ("easy",)
        pooled = {}
        for d, cells in (mp.get("evidence_core") or mp.get("evidence") or {}).items():
            got = [cells[t] for t in tiers if t in cells]
            n = sum(c["n"] for c in got)
            if n:
                pooled[d] = (sum(c["valid"] * c["n"] for c in got) / n, n,
                             sum(c["tokens"] * c["n"] for c in got) / n)
        why = f"Auto: {DESIGNS[design]}."
        others = sorted((d for d in pooled if d != design and d in DESIGNS), key=lambda d: -pooled[d][0])
        if design in pooled and others:
            v, n, tok = pooled[design]
            o = others[0]
            scope = "medium and hard" if len(tiers) == 2 else "easy"
            why += (f" On the {scope} benchmark trips that every design ran with {mp['label']}, it produced valid "
                    f"plans in {v:.0%} of {n} runs vs. {pooled[o][0]:.0%} for {DESIGNS[o].lower()} "
                    f"({tok:,.0f} vs. {pooled[o][2]:,.0f} tokens per run).")
        return Decision(design, True, why, rows)
