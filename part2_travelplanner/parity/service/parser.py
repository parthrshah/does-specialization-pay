"""Free text -> TripRequest with one cheap Claude call (structured JSON), validated against the sandbox."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from ..budget import TokenLedger
from ..llm import LLMGateway, build_chat_model
from ..schema import extract_json
from .schemas import TripRequest

PARSER_SYSTEM = """You convert a travel request into JSON. Reply with ONLY this JSON object:
{"org": "<origin city>", "dest": "<destination city, or the state for a multi-city trip>",
 "days": <int>, "visiting_city_number": <int>, "dates": ["YYYY-MM-DD", ...one per trip day],
 "people_number": <int>, "budget": <int dollars>,
 "local_constraint": {"house_rule": null|"parties"|"smoking"|"children under 10"|"pets"|"visitors",
                      "cuisine": null|["Chinese"|"American"|"Italian"|"Mexican"|"Indian"|"Mediterranean"|"French", ...],
                      "room_type": null|"entire room"|"private room"|"shared room"|"not shared room",
                      "transportation": null|"no flight"|"no self-driving"}}
Rules: dates are consecutive and cover every trip day; the year is 2022 unless stated. visiting_city_number is 1 for
a single city; for a state use the number requested. people_number counts every traveller; "we"/"our" with no number
means 2, otherwise the default is 1. A stay that must allow, or must not restrict, parties/smoking/pets/visitors/
children under 10 sets house_rule to that value. A request that rules out flights means "no flight"; one that rules out
driving means "no self-driving". Use null for anything not requested."""


class ParseError(ValueError):
    """The request could not be turned into a valid trip in the supported sandbox."""


@dataclass
class Geo:
    cities: dict[str, str]  # lower-case city -> canonical "City"
    states: dict[str, str]
    city_state: dict[str, str]

    @classmethod
    def load(cls, data_dir: str | Path) -> Geo:
        lines = (Path(data_dir) / "database/background/citySet_with_states.txt").read_text().strip().split("\n")
        cities, states, city_state = {}, {}, {}
        for line in lines:
            city, state = (p.strip() for p in line.split("\t"))
            cities[city.lower()] = city
            states[state.lower()] = state
            city_state[city] = state
        return cls(cities, states, city_state)

    def canonical(self, req: TripRequest) -> TripRequest:
        org = self.cities.get(req.org.strip().lower())
        if not org:
            raise ParseError(f"origin {req.org!r} is not a city in the 2022 US travel database")
        dest_key = req.dest.strip().lower()
        city, state = self.cities.get(dest_key), self.states.get(dest_key)
        # some names are both (New York, Washington): a multi-city trip means the state
        dest = (state or city) if req.visiting_city_number > 1 else (city or state)
        if not dest:
            raise ParseError(f"destination {req.dest!r} is not a city or state in the 2022 US travel database")
        if req.visiting_city_number > 1 and not state:
            raise ParseError("a city destination means visiting one city; name a state for a multi-city trip")
        return req.model_copy(update={"org": org, "dest": dest})


class RequestParser:
    def __init__(self, model_spec: str, geo: Geo, cap: int = 12_000):
        self.model = build_chat_model(
            # interactive path: fail within ~1 minute instead of the sweep's long backoff
            model_spec,
            model_kwargs={"effort": "low", "timeout": 30.0, "max_retries": 1, "retry_attempts": 2},
        )
        self.model_spec, self.geo, self.cap = model_spec, geo, cap

    def __call__(self, query: str) -> tuple[TripRequest, dict]:
        ledger = TokenLedger(cap=self.cap, reserve=0)
        gw = LLMGateway(self.model, ledger, model_name=self.model_spec)
        msgs = [SystemMessage(content=PARSER_SYSTEM), HumanMessage(content=query)]
        ai = gw.call(msgs, role="parser", phase="parse", max_tokens=2000)
        usage = {k: ledger.summary()[k] for k in ("total_tokens", "cost_usd", "calls")}
        return self.validate(ai.content, usage), usage

    def validate(self, text: str, usage: dict | None = None) -> TripRequest:
        data = extract_json(text)
        if not isinstance(data, dict):
            raise ParseError("could not read the request as a trip; include origin, destination, dates and budget")
        try:
            req = TripRequest.model_validate(data)
        except ValidationError as e:
            first = e.errors()[0]
            raise ParseError(f"incomplete request: {first['msg']} ({'.'.join(map(str, first['loc']))})") from e
        return self.geo.canonical(req)


def to_json(req: TripRequest) -> str:
    return json.dumps(req.model_dump(), sort_keys=True)
