"""Client for a persistent official-evaluator process (`python -m parity.eval_worker --serve`).

The upstream checkers load the full travel database (~2 GB of tables) on import, so the service
keeps one warm worker and talks to it over pipes: one JSON request per line, one result per line.
A lock serialises requests; a crashed or hung worker is restarted once per request.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class EvaluatorError(RuntimeError):
    pass


class EvaluatorProcess:
    def __init__(self, data_dir: str | Path, startup_timeout: float = 300.0, request_timeout: float = 120.0):
        self.data_dir = str(Path(data_dir).resolve())
        self.startup_timeout, self.request_timeout = startup_timeout, request_timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    @property
    def ready(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        with self._lock:
            self._start_locked()

    def _start_locked(self) -> None:
        self._stop_locked()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "parity.eval_worker", "--serve", "--data-dir", self.data_dir],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        line = self._readline(self.startup_timeout)
        if not line or not json.loads(line).get("ready"):
            self._stop_locked()
            raise EvaluatorError("evaluator did not start")

    def _readline(self, timeout: float) -> str:
        assert self._proc and self._proc.stdout
        ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
        if not ready:
            raise EvaluatorError(f"evaluator timed out after {timeout:.0f}s")
        return self._proc.stdout.readline()

    def _stop_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=10)
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup of a dead worker
                pass
        self._proc = None

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def check(self, query_data: dict, plan: list[dict]) -> dict:
        req = json.dumps({"key": "req", "query_data": query_data, "plan": plan}) + "\n"
        with self._lock:
            for attempt in (1, 2):
                try:
                    if not self.ready:
                        self._start_locked()
                    assert self._proc and self._proc.stdin
                    self._proc.stdin.write(req)
                    self._proc.stdin.flush()
                    line = self._readline(self.request_timeout)
                    if not line:
                        raise EvaluatorError("evaluator exited")
                    return json.loads(line)
                except (EvaluatorError, BrokenPipeError, OSError, json.JSONDecodeError):
                    self._stop_locked()
                    if attempt == 2:
                        raise
        raise EvaluatorError("unreachable")
