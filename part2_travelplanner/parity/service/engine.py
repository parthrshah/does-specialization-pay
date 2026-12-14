"""Planning engine: parse -> route -> run the chosen topology under a token cap -> check the plan."""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections.abc import Callable
from dataclasses import replace

from ..budget import Calibrator, SpendGuard
from ..config import BudgetSpec, EpisodeSpec, ExperimentConfig
from ..data import Task
from ..evaluation import plan_scores
from ..llm import build_chat_model
from ..runner import run_episode
from ..sandbox import Sandbox
from .parser import Geo, RequestParser
from .policy import Policy, PolicySet
from .schemas import PlanCreate, RouteDecision, TripRequest
from .settings import MODEL_IDS, ServiceSettings


class SpendLimitReached(RuntimeError):
    pass


class DailySpend(SpendGuard):
    """Spend guard that resets at UTC midnight."""

    def __init__(self, limit_usd: float):
        super().__init__(limit_usd)
        self.day = dt.datetime.now(dt.UTC).date()

    def _roll(self) -> None:
        today = dt.datetime.now(dt.UTC).date()
        if today != self.day:
            with self._lock:
                self.day, self.spent = today, 0.0

    @property
    def exhausted(self) -> bool:
        self._roll()
        return super().exhausted


def to_task(req: TripRequest, query: str) -> Task:
    return Task(
        idx=0,
        split="service",
        query=query,
        org=req.org,
        dest=req.dest,
        days=req.days,
        visiting_city_number=req.visiting_city_number,
        dates=tuple(req.dates),
        people_number=req.people_number,
        local_constraint=req.local_constraint.as_evaluator_dict(),
        budget=req.budget,
        level=req.tier,
    )


class PlanningEngine:
    def __init__(
        self,
        settings: ServiceSettings,
        *,
        model_factory: Callable | None = None,
        parser: Callable[[str], tuple[TripRequest, dict]] | None = None,
        evaluator=None,
        sandbox: Sandbox | None = None,
        policy: Policy | PolicySet | None = None,
    ):
        self.settings = settings
        self._model_factory, self._parser, self.evaluator = model_factory, parser, evaluator
        self.sandbox = sandbox
        if isinstance(policy, Policy):
            policy = PolicySet({"*": policy})
        self.policy = policy or PolicySet.load(settings.policy_path)
        self.cfg = ExperimentConfig.from_yaml(settings.agent_config, name="service", models=["service"], concurrency=1)
        self.calibrator = Calibrator()
        self.spend = DailySpend(settings.daily_spend_usd)
        self.geo: Geo | None = None
        self._models: dict[str, object] = {}
        self._lock = threading.Lock()
        self.ready = False
        self.startup_error: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Load the sandbox and the evaluator (slow: tens of seconds). Safe to call in a thread."""
        try:
            self.sandbox = self.sandbox or Sandbox(self.settings.data_dir)
            self.geo = Geo.load(self.settings.data_dir)
            if self._parser is None:
                parser = RequestParser(self.settings.parser_model, self.geo)
                self._parser = parser
            if self.evaluator is None:
                from .evaluator import EvaluatorProcess

                self.evaluator = EvaluatorProcess(self.settings.data_dir)
            if hasattr(self.evaluator, "start"):
                self.evaluator.start()
            self.ready = True
        except Exception as e:
            self.startup_error = f"{type(e).__name__}: {e}"
            raise

    def close(self) -> None:
        if self.evaluator is not None and hasattr(self.evaluator, "close"):
            self.evaluator.close()

    # ------------------------------------------------------------------ steps
    def model_for(self, spec: str):
        if self._model_factory is not None:
            return self._model_factory
        with self._lock:
            if spec not in self._models:
                temperature, kwargs = self.cfg.kwargs_for(spec)
                if spec.split(":", 1)[0] in ("anthropic", "claude"):  # bounded retries, then a failed job
                    kwargs = {"retry_attempts": 4, **kwargs}
                self._models[spec] = build_chat_model(spec, temperature=temperature, model_kwargs=kwargs)
        model = self._models[spec]
        return lambda _spec, _task: model

    def parse(self, body) -> tuple[TripRequest, dict]:
        if body.structured is not None:
            assert self.geo is not None
            return self.geo.canonical(body.structured), {"total_tokens": 0, "cost_usd": 0.0, "calls": 0}
        if self.spend.exhausted:
            raise SpendLimitReached("daily spend limit reached")
        req, usage = self._parser(body.query)
        self.spend.add(float(usage.get("cost_usd", 0.0) or 0.0))
        return req, usage

    def route(self, req: TripRequest, strategy: str = "auto", model: str | None = None) -> RouteDecision:
        alias = model or self.settings.default_model
        d = self.policy.decide(req, alias)
        if strategy != "auto":
            return RouteDecision(strategy=strategy, cell=d.cell, reason="requested by the client")
        return d

    def _attempt(self, body: PlanCreate, task: Task, strategy: str, model_spec: str, cap: int) -> dict:
        reserve = min(self.settings.reserve, cap // 4)
        spec = EpisodeSpec(
            experiment="service",
            model=model_spec,
            condition=strategy,
            task_idx=0,
            seed=0,
            budget=BudgetSpec(cap=cap, reserve=reserve),
            refine_rounds=self.cfg.refine_rounds,
            verify="llm" if strategy == "supervisor_verify" else "none",
            fault_mode="none",
            fault_target="random",
        )
        rec = run_episode(
            spec, task, self.cfg, self.sandbox, self.model_for(model_spec), None, self.calibrator, self.spend
        )
        check, scores = None, None
        if rec["plan"]:
            check = self.evaluator.check(task.query_data(), rec["plan"])
            scores = plan_scores(task, check, rec["plan"])
        return {"rec": rec, "check": check, "scores": scores, "strategy": strategy}

    @staticmethod
    def _feedback(check: dict | None, scores: dict) -> str:
        """Failed constraints with the checker's own reasons, in plain text for a repair pass."""
        reasons = []
        for group in ("commonsense", "hard"):
            for key, val in ((check or {}).get(group) or {}).items():
                if isinstance(val, list) and val and val[0] is False:
                    reasons.append(f"- {key}: {val[1] or 'failed'}")
        if not reasons:
            reasons = [f"- {k}" for k, v in scores["constraints"].items() if v is False]
        return "\n".join(reasons)

    def run(self, body: PlanCreate, req: TripRequest, decision: RouteDecision) -> dict:
        if self.spend.exhausted:
            raise SpendLimitReached("daily spend limit reached")
        model_spec = MODEL_IDS[body.model or self.settings.default_model]
        cap = body.max_tokens or self.settings.default_cap
        t0 = time.time()
        task = to_task(req, body.query)
        attempts = [self._attempt(body, task, decision.strategy, model_spec, cap)]
        first = attempts[0]
        if (
            body.repair
            and first["scores"] is not None
            and not first["scores"]["final_pass"]
            and not self.spend.exhausted
        ):
            fb = self._feedback(first["check"], first["scores"])
            repair_query = (
                f"{body.query}\n\nA previous plan for this request failed these automatic checks:\n{fb}\n"
                f"Previous plan JSON: {json.dumps({'plan': first['rec']['plan']})}\n"
                "Use the tools to fix every failed check while keeping the parts that passed, "
                "then reply with the corrected complete plan JSON."
            )
            attempts.append(
                self._attempt(body, replace(task, query=repair_query), "single", model_spec, min(cap, 80_000))
            )
        scored = [a for a in attempts if a["scores"] is not None]
        best = max(scored, key=lambda a: (a["scores"]["final_pass"], a["scores"]["micro"])) if scored else first
        usage = {
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "llm_calls": 0,
            "cost_usd": 0.0,
            "cap": cap,
        }
        for a in attempts:
            L = a["rec"]["ledger"]
            for k_out, k_in in (
                ("total_tokens", "total_tokens"),
                ("prompt_tokens", "prompt_tokens"),
                ("completion_tokens", "completion_tokens"),
                ("reasoning_tokens", "reasoning_tokens"),
                ("llm_calls", "calls"),
                ("cost_usd", "cost_usd"),
            ):
                usage[k_out] += L.get(k_in, 0) or 0
        usage["cost_usd"] = round(usage["cost_usd"], 6)
        checks = None
        if best["scores"] is not None:
            sc = best["scores"]
            checks = {
                "final_pass": sc["final_pass"],
                "constraint_satisfaction": round(sc["micro"], 4),
                "constraints": sc["constraints"],
                "evaluator_error": sc["eval_error"],
            }
        return {
            "plan": best["rec"]["plan"],
            "checks": checks,
            "stop_reason": best["rec"]["stop_reason"],
            "model": model_spec,
            "strategy": decision.strategy,
            "repaired": best is not first,
            "attempts": [
                {
                    "strategy": a["strategy"],
                    "final_pass": a["scores"]["final_pass"] if a["scores"] else None,
                    "constraint_satisfaction": round(a["scores"]["micro"], 4) if a["scores"] else None,
                    "tokens": a["rec"]["ledger"]["total_tokens"],
                    "cost_usd": round(a["rec"]["ledger"].get("cost_usd", 0.0), 6),
                    "stop_reason": a["rec"]["stop_reason"],
                }
                for a in attempts
            ],
            "usage": usage,
            "seconds": round(time.time() - t0, 2),
            "error": (best["rec"]["error"] or "").split("\n")[0] or None,
        }
