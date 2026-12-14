"""In-process job queue: plans take tens of seconds, so the API is asynchronous (submit, then poll)."""

from __future__ import annotations

import datetime as dt
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor


class QueueFull(RuntimeError):
    pass


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class JobStore:
    def __init__(self, workers: int, max_queued: int, ttl_s: int):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="plan")
        self._jobs: dict[str, dict] = {}
        self._born: dict[str, float] = {}
        self._lock = threading.Lock()
        self.max_queued, self.ttl_s = max_queued, ttl_s

    def _prune(self) -> None:
        cutoff = time.time() - self.ttl_s
        for jid in [
            j for j, t in self._born.items() if t < cutoff and self._jobs[j]["status"] in ("succeeded", "failed")
        ]:
            self._jobs.pop(jid, None)
            self._born.pop(jid, None)

    def active(self) -> int:
        with self._lock:
            return sum(j["status"] in ("queued", "running") for j in self._jobs.values())

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
            for j in self._jobs.values():
                out[j["status"]] += 1
            return out

    def submit(self, request: dict, work: Callable[[dict], None], owner: str) -> dict:
        with self._lock:
            self._prune()
            if sum(j["status"] in ("queued", "running") for j in self._jobs.values()) >= self.max_queued:
                raise QueueFull("too many plans in progress; retry shortly")
            jid = uuid.uuid4().hex
            job = {
                "id": jid,
                "status": "queued",
                "created_at": _now(),
                "updated_at": _now(),
                "request": request,
                "route": None,
                "parsed": None,
                "result": None,
                "error": None,
                "_owner": owner,
            }
            self._jobs[jid], self._born[jid] = job, time.time()

        def run() -> None:
            self.update(jid, status="running")
            try:
                work(job)
                self.update(jid, status="succeeded")
            except Exception as e:  # noqa: BLE001 - reported to the client, never crashes the worker
                self.update(jid, status="failed", error=str(e)[:500] or type(e).__name__)

        self._pool.submit(run)
        return self.view(jid, owner)

    def update(self, jid: str, **fields) -> None:
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(fields, updated_at=_now())

    def view(self, jid: str, owner: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None or j["_owner"] != owner:  # callers only see their own jobs
                return None
            return {k: v for k, v in j.items() if not k.startswith("_")}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
