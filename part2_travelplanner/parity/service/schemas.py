"""Request/response models for the planning API."""

from __future__ import annotations

import datetime as dt
import itertools
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import CONDITIONS

HouseRule = Literal["parties", "smoking", "children under 10", "pets", "visitors"]
RoomType = Literal["entire room", "private room", "shared room", "not shared room"]
Cuisine = Literal["Chinese", "American", "Italian", "Mexican", "Indian", "Mediterranean", "French"]
Transport = Literal["no flight", "no self-driving"]
Strategy = Literal["auto", "single", "sequential", "supervisor", "supervisor_verify"]
assert set(Strategy.__args__) - {"auto"} == set(CONDITIONS)  # keep the API in sync with the harness


class LocalConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    house_rule: HouseRule | None = None
    cuisine: list[Cuisine] | None = None
    room_type: RoomType | None = None
    transportation: Transport | None = None

    @field_validator("cuisine")
    @classmethod
    def _dedupe(cls, v):
        return sorted(set(v)) or None if v else None

    def as_evaluator_dict(self) -> dict:
        return {
            "house rule": self.house_rule,
            "cuisine": self.cuisine,
            "room type": self.room_type,
            "transportation": self.transportation,
        }

    def count(self) -> int:
        return sum(v is not None for v in (self.house_rule, self.cuisine, self.room_type, self.transportation))


class TripRequest(BaseModel):
    """Structured form of a trip request: the fields the official evaluator checks against."""

    model_config = ConfigDict(extra="forbid")

    org: str = Field(min_length=2, max_length=60)
    dest: str = Field(min_length=2, max_length=60, description="a city, or a state for multi-city trips")
    days: int = Field(ge=1, le=10)
    visiting_city_number: int = Field(ge=1, le=5)
    dates: list[str] = Field(min_length=1, max_length=10)
    people_number: int = Field(ge=1, le=20)
    budget: int = Field(ge=1, le=1_000_000)
    local_constraint: LocalConstraints = Field(default_factory=LocalConstraints)

    @field_validator("dates")
    @classmethod
    def _iso_dates(cls, v: list[str]) -> list[str]:
        parsed = [dt.date.fromisoformat(d) for d in v]
        if any((b - a).days != 1 for a, b in itertools.pairwise(parsed)):
            raise ValueError("dates must be consecutive days")
        return [d.isoformat() for d in parsed]

    @model_validator(mode="after")
    def _consistent(self):
        if len(self.dates) != self.days:
            raise ValueError(f"{len(self.dates)} dates for a {self.days}-day trip")
        return self

    @property
    def tier(self) -> str:
        """TravelPlanner difficulty: budget only = easy, +1 constraint = medium, +2 or more = hard."""
        n = self.local_constraint.count()
        return "easy" if n == 0 else "medium" if n == 1 else "hard"


class PlanCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=10, max_length=2000, description="the trip request in plain English")
    strategy: Strategy = "auto"
    model: Literal["haiku", "sonnet"] | None = None
    max_tokens: int | None = Field(default=None, ge=20_000, le=400_000, description="token cap for this plan")
    structured: TripRequest | None = Field(default=None, description="skip parsing by sending the fields directly")
    repair: bool = Field(
        default=True, description="if the plan fails a check, run one repair pass with the checker's feedback"
    )


class RouteCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=10, max_length=2000)
    structured: TripRequest | None = None


class RouteDecision(BaseModel):
    strategy: str
    cell: str
    reason: str
    evidence: dict = Field(default_factory=dict)


class Usage(BaseModel):
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0


class JobView(BaseModel):
    id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: str
    updated_at: str
    request: dict
    route: RouteDecision | None = None
    parsed: TripRequest | None = None
    result: dict | None = None
    error: str | None = None
