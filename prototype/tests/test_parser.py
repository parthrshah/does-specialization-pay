import json

import pytest

from app import tooldata
from app.core_path import PART1
from app.request_parser import parse_request

TASKS = json.loads((PART1 / "experiments" / "tasks.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_parser_recovers_every_benchmark_spec(task):
    spec = parse_request(task["request"], tooldata.known_cities())
    assert spec.ok
    assert spec.days == task["days"]
    assert spec.cities == task["cities"]
    assert spec.budget_usd == task["budget_usd"]
    assert set(spec.must_mention) == set(task["must_mention"])
    assert spec.tier == task["tier"]


def test_free_text_variants():
    spec = parse_request("7 days to Tokyo and Kyoto from Dhaka under $2k, halal food every day",
                         tooldata.known_cities())
    assert (spec.days, spec.cities, spec.budget_usd) == (7, ["Tokyo", "Kyoto"], 2000.0)
    assert spec.must_mention == ["halal"] and spec.labels["halal"].endswith("every day")


def test_problems_are_reported_not_guessed():
    spec = parse_request("a weekend in Paris", tooldata.known_cities())
    assert not spec.ok and spec.days is None and spec.budget_usd is None
