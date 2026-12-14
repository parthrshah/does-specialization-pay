import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


NEEDS_DATA = {"test_evaluator", "test_faults", "test_graphs", "test_sandbox_tools", "test_service", "test_runner"}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: loads the full evaluator database (tens of seconds)")


def pytest_collection_modifyitems(config, items):
    if not (DATA / "validation.csv").exists():
        skip = pytest.mark.skip(reason="data missing: run `python -m parity download`")
        for item in items:
            if item.module.__name__.split(".")[-1] in NEEDS_DATA or {"sandbox", "tasks"} & set(item.fixturenames):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def sandbox():
    from parity.sandbox import Sandbox

    return Sandbox(DATA)


@pytest.fixture(scope="session")
def tasks():
    from parity.data import load_tasks

    return {t.idx: t for t in load_tasks("validation", DATA)}
