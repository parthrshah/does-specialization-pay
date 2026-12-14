"""Experiment configuration -> the list of episodes to run (one per model x condition x task x seed x fault)."""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import CONDITIONS
from .faults import FaultSpec


@dataclass(frozen=True)
class BudgetSpec:
    cap: int = 48_000
    reserve: int = 6_000


@dataclass(frozen=True)
class EpisodeSpec:
    experiment: str
    model: str
    condition: str
    task_idx: int
    seed: int
    budget: BudgetSpec
    refine_rounds: int
    verify: str
    fault_mode: str
    fault_target: str

    @property
    def episode_id(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(blob.encode(), usedforsecurity=False).hexdigest()[:16]


@dataclass
class ExperimentConfig:
    name: str
    models: list[str]
    conditions: list[str] = field(default_factory=lambda: list(CONDITIONS))
    split: str = "validation"
    data_dir: str = "data"
    output: str | None = None
    seeds: list[int] = field(default_factory=lambda: [0])
    budgets: list[dict] = field(default_factory=lambda: [{"cap": 48_000, "reserve": 6_000}])
    refine_rounds: int = 3
    verify: str = "llm"  # used by supervisor_verify: llm | guardrail
    faults: list[dict] = field(default_factory=lambda: [{"mode": "none", "target": "random"}])
    levels: list[str] | None = None
    days: list[int] | None = None
    per_cell: int | None = None
    task_indices: list[int] | None = None
    sample_seed: int = 0
    concurrency: int = 4
    rpm: int | None = None
    tpm: int | None = None
    temperature: float | None = 0.0  # None for models that reject a temperature (some reasoning models)
    # Extra chat-model kwargs, identical for every condition. Either one dict for all models, e.g.
    # {"reasoning_effort": "low"}, or a dict keyed by model spec, e.g.
    # {"groq:openai/gpt-oss-120b": {"reasoning_effort": "low"}, "openai:<model>": {"temperature": null}}.
    model_kwargs: dict = field(default_factory=dict)
    tool_limit: int = 10
    specialist_steps: int = 6
    single_steps: int = 24
    review_steps: int = 6
    verify_steps: int = 4
    step_max_out: int = 1024
    plan_max_out: int = 4096
    plan_min_out: int = 1500
    route_max_out: int = 300
    max_spend_usd: float | None = None  # hard dollar cap for this experiment file (spend guard)
    max_consecutive_errors: int = 5  # circuit breaker: stop starting episodes after this many failures in a row

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> ExperimentConfig:
        path = Path(path)
        data = yaml.safe_load(path.read_text()) or {}
        base = data.pop("extends", None)
        if base:  # shallow inheritance: the child's keys override the base file's
            parent = yaml.safe_load((path.parent / base).read_text()) or {}
            parent.pop("extends", None)
            data = {**parent, **data}
        data.update(overrides)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
        cfg = cls(**data)
        bad = [c for c in cfg.conditions if c not in CONDITIONS]
        if bad:
            raise ValueError(f"unknown conditions {bad}; choose from {CONDITIONS}")
        return cfg

    def kwargs_for(self, model: str) -> tuple[float | None, dict]:
        """(temperature, extra kwargs) for one model; a per-model 'temperature' key overrides the global one."""
        per_model = bool(self.model_kwargs) and all(":" in str(k) for k in self.model_kwargs)
        kw = dict(self.model_kwargs.get(model, {}) if per_model else self.model_kwargs)
        temperature = kw.pop("temperature", self.temperature)
        return temperature, kw

    @property
    def output_path(self) -> Path:
        return Path(self.output or f"runs/{self.name}.jsonl")

    def episodes(self, task_indices: list[int]) -> list[EpisodeSpec]:
        """Task-major order: every condition of a query runs together, so a run cut short by the
        spend cap leaves complete paired blocks."""
        out = []
        for idx, model, cond, seed, b, f in itertools.product(
            task_indices, self.models, self.conditions, self.seeds, self.budgets, self.faults
        ):
            fault = FaultSpec(**f)
            mode = fault.mode
            if mode != "none":  # single agent can only be corrupted through a tool result
                mode = "canary_tool" if cond == "single" else "canary_note"
            out.append(
                EpisodeSpec(
                    experiment=self.name,
                    model=model,
                    condition=cond,
                    task_idx=idx,
                    seed=seed,
                    budget=BudgetSpec(**b),
                    refine_rounds=self.refine_rounds,
                    verify=self.verify if cond == "supervisor_verify" else "none",
                    fault_mode=mode,
                    fault_target=fault.target,
                )
            )
        return out
