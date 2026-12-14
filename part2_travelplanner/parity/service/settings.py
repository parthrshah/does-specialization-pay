"""Service configuration from environment variables (12-factor). Secrets are never logged."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

MODEL_IDS = {"haiku": "anthropic:claude-haiku-5-5", "sonnet": "anthropic:claude-sonnet-5-5"}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _keys(raw: str) -> tuple[str, ...]:
    return tuple(k.strip() for k in raw.split(",") if k.strip())


@dataclass(frozen=True)
class ServiceSettings:
    data_dir: str = "data"
    agent_config: str = "configs/claude/base.yaml"  # effort, output limits: the settings the study used
    policy_path: str = "results/policy.json"
    default_model: str = "haiku"
    parser_model: str = MODEL_IDS["haiku"]
    default_cap: int = 160_000
    reserve: int = 20_000
    max_concurrent_jobs: int = 4
    max_queued_jobs: int = 32
    job_ttl_s: int = 6 * 3600
    daily_spend_usd: float = 5.0
    requests_per_minute: int = 20  # per API key
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    allow_anonymous: bool = False

    @classmethod
    def from_env(cls) -> ServiceSettings:
        return cls(
            data_dir=_env("PLANNER_DATA_DIR", cls.data_dir),
            agent_config=_env("PLANNER_AGENT_CONFIG", cls.agent_config),
            policy_path=_env("PLANNER_POLICY", cls.policy_path),
            default_model=_env("PLANNER_DEFAULT_MODEL", cls.default_model),
            parser_model=_env("PLANNER_PARSER_MODEL", cls.parser_model),
            default_cap=int(_env("PLANNER_DEFAULT_CAP", str(cls.default_cap))),
            reserve=int(_env("PLANNER_RESERVE", str(cls.reserve))),
            max_concurrent_jobs=int(_env("PLANNER_MAX_CONCURRENT_JOBS", str(cls.max_concurrent_jobs))),
            max_queued_jobs=int(_env("PLANNER_MAX_QUEUED_JOBS", str(cls.max_queued_jobs))),
            job_ttl_s=int(_env("PLANNER_JOB_TTL_S", str(cls.job_ttl_s))),
            daily_spend_usd=float(_env("PLANNER_DAILY_SPEND_USD", str(cls.daily_spend_usd))),
            requests_per_minute=int(_env("PLANNER_REQUESTS_PER_MINUTE", str(cls.requests_per_minute))),
            api_keys=_keys(_env("PLANNER_API_KEYS", "")),
            allow_anonymous=_env("PLANNER_ALLOW_ANONYMOUS", "0") == "1",
        )

    def validate(self) -> None:
        if not self.api_keys and not self.allow_anonymous:
            raise RuntimeError("set PLANNER_API_KEYS (comma-separated) or PLANNER_ALLOW_ANONYMOUS=1 for local use")
        if self.default_model not in MODEL_IDS:
            raise RuntimeError(f"PLANNER_DEFAULT_MODEL must be one of {sorted(MODEL_IDS)}")
        if self.reserve >= self.default_cap:
            raise RuntimeError("PLANNER_RESERVE must be smaller than PLANNER_DEFAULT_CAP")
