"""TripMate Router: FastAPI service and web UI.

Endpoints
  GET  /                    web UI
  GET  /healthz             liveness
  GET  /api/meta            models (and whether their key is set), designs, offline cities, policy summary
  POST /api/parse           parse a request into the checks the plan will be graded on
  POST /api/plan            plan a trip with the auto-selected (or a chosen) design, graded and accounted
  POST /api/compare         run two designs on the same request side by side
  GET  /api/replay          recorded experiment runs per task (offline, no key needed)
  GET  /api/replay/{run_id} one recorded run: plan, grade, tokens, cost

Production settings (environment variables)
  TRIPMATE_API_KEYS          comma-separated keys; if set, /api/plan and /api/compare need X-API-Key
  TRIPMATE_DAILY_SPEND_USD   stop accepting paid requests once today's spend reaches this (default 2.00)
  TRIPMATE_MAX_CONCURRENT    planning jobs running at once (default 4)
  TRIPMATE_RATE_PER_MIN      paid requests per client IP per minute (default 6)
  TRIPMATE_MOCK=1            fake LLM for tests and demos (no cost)
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import planner, replay, tooldata
from .request_parser import parse_request
from .router import DESIGNS, Router

BASE = Path(__file__).resolve().parents[1]
load_dotenv(BASE / ".env")
log = logging.getLogger("tripmate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="TripMate Router", version="1.0.0",
              description="Evidence-routed multi-agent / single-agent travel planner (CS 6180, Team 46).")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
router = Router()


# --------------------------------------------------------------------------- guards
class Guard:
    def __init__(self):
        self.lock = threading.Lock()
        self.day = dt.date.today()
        self.spent = 0.0
        self.hits: dict[str, deque] = defaultdict(deque)
        self.slots = threading.BoundedSemaphore(int(os.environ.get("TRIPMATE_MAX_CONCURRENT", "4")))

    @property
    def daily_cap(self) -> float:
        return float(os.environ.get("TRIPMATE_DAILY_SPEND_USD", "2.00"))

    def check(self, client: str, api_key: str | None):
        keys = [k.strip() for k in os.environ.get("TRIPMATE_API_KEYS", "").split(",") if k.strip()]
        if keys and api_key not in keys:
            raise HTTPException(401, "Missing or wrong X-API-Key.")
        with self.lock:
            if dt.date.today() != self.day:
                self.day, self.spent = dt.date.today(), 0.0
            if not planner.mock_mode() and self.spent >= self.daily_cap:
                raise HTTPException(429, f"Today's spend limit (${self.daily_cap:.2f}) is reached. Try replay mode.")
            q, now, limit = self.hits[client], time.time(), int(os.environ.get("TRIPMATE_RATE_PER_MIN", "6"))
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, "Too many requests from this address; wait a minute.")
            q.append(now)

    def add(self, usd: float):
        with self.lock:
            self.spent += usd


guard = Guard()
pool = ThreadPoolExecutor(max_workers=8)


# --------------------------------------------------------------------------- models
class PlanRequest(BaseModel):
    request: str = Field(..., min_length=10, max_length=1500)
    model: str = "haiku"
    design: str = "auto"
    verify: bool = True


class CompareRequest(PlanRequest):
    designs: list[str] = Field(default_factory=lambda: ["single", "pipeline"], min_length=2, max_length=3)


def _prepare(req: PlanRequest):
    if req.model not in planner.MODELS:
        raise HTTPException(400, f"Unknown model; choose one of {', '.join(planner.MODELS)}.")
    m = next(x for x in planner.available_models() if x["key"] == req.model)
    if not m["ready"]:
        raise HTTPException(400, f"{m['label']} needs {m['needs']} on the server. Replay mode works without keys.")
    spec = parse_request(req.request, tooldata.known_cities())
    if not spec.ok:
        raise HTTPException(422, " ".join(spec.problems))
    try:
        data, source = tooldata.tool_data_for(spec.cities)
    except tooldata.MissingToolData as e:
        raise HTTPException(422, str(e)) from None
    return spec, data, source


def _run(spec, data, model, design, verify) -> dict:
    job = planner.Job(task=spec.as_task(), labels=spec.labels, tool_data=data, model=model, design=design,
                      verify=verify, reference_tokens=router.reference_tokens(model, spec.tier))
    with guard.slots:
        result = planner.run(job)
    guard.add(result["compute"]["cost_usd"])
    return result


def _spec_view(spec, source) -> dict:
    return {"days": spec.days, "origin": spec.origin, "cities": spec.cities, "budget_usd": spec.budget_usd,
            "rules": [{"keyword": k, "label": spec.labels.get(k, k)} for k in spec.must_mention],
            "tier": spec.tier, "tool_data": source}


# --------------------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return {"models": planner.available_models(), "designs": DESIGNS, "offline_cities": tooldata.known_cities(),
            "live_tools": tooldata.live_tools_enabled(), "mock": planner.mock_mode(),
            "policy": {"generated": router.policy.get("generated"), "source": router.policy.get("source")},
            "spend_today_usd": round(guard.spent, 4), "daily_cap_usd": guard.daily_cap}


@app.post("/api/parse")
def parse(req: PlanRequest):
    spec = parse_request(req.request, tooldata.known_cities())
    decision = router.choose(req.model, spec.tier, req.design if req.design != "auto" else None)
    return {"ok": spec.ok, "problems": spec.problems, "spec": _spec_view(spec, "-"),
            "decision": decision.__dict__}


@app.post("/api/plan")
def plan(req: PlanRequest, request: Request, x_api_key: str | None = Header(default=None)):
    guard.check(request.client.host if request.client else "?", x_api_key)
    spec, data, source = _prepare(req)
    try:
        decision = router.choose(req.model, spec.tier, req.design)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    try:
        result = _run(spec, data, req.model, decision.design, req.verify)
    except Exception:  # never leak provider errors or stack traces to clients
        log.exception("plan failed")
        raise HTTPException(502, "The model provider failed; please retry.") from None
    log.info("plan model=%s design=%s valid=%s tokens=%s cost=%.5f", req.model, decision.design,
             result["valid"], result["compute"]["tokens_total"], result["compute"]["cost_usd"])
    return {"spec": _spec_view(spec, source), "decision": decision.__dict__, "result": result}


@app.post("/api/compare")
def compare(req: CompareRequest, request: Request, x_api_key: str | None = Header(default=None)):
    guard.check(request.client.host if request.client else "?", x_api_key)
    bad = [d for d in req.designs if d not in DESIGNS]
    if bad or len(set(req.designs)) != len(req.designs):
        raise HTTPException(400, f"Designs must be distinct and among {', '.join(DESIGNS)}.")
    spec, data, source = _prepare(req)
    futures = {d: pool.submit(_run, spec, data, req.model, d, req.verify) for d in req.designs}
    results = {}
    for d, f in futures.items():
        try:
            results[d] = f.result()
        except Exception:
            log.exception("compare failed for %s", d)
            results[d] = {"design": d, "error": "The model provider failed for this design."}
    return {"spec": _spec_view(spec, source), "evidence": router.evidence(req.model, spec.tier),
            "results": results}


@app.get("/api/replay")
def replay_catalog():
    return replay.catalog()


@app.get("/api/replay/{run_id:path}")
def replay_run(run_id: str):
    detail = replay.run_detail(run_id)
    if detail is None:
        raise HTTPException(404, "No recorded run with that id.")
    return detail
