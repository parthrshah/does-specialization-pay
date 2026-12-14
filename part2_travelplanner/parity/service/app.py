"""HTTP API for the planning service.

POST /v1/plans        submit a trip request (async job); topology chosen by the policy unless forced
GET  /v1/plans/{id}   poll a job (only the key that created it can read it)
POST /v1/route        dry run: parse + routing decision, no planning
GET  /v1/policy       the routing policy and the evidence behind it
GET  /healthz         process is up          GET /readyz   sandbox + evaluator loaded
GET  /metrics         Prometheus metrics     GET /         demo page
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .engine import PlanningEngine, SpendLimitReached
from .jobs import JobStore, QueueFull
from .metrics import Metrics
from .parser import ParseError

try:  # the SDK is a runtime dependency of the service; keep the module importable without it
    import anthropic

    UPSTREAM_ERRORS: tuple[type[BaseException], ...] = (anthropic.APIError,)
except ImportError:  # pragma: no cover
    UPSTREAM_ERRORS = ()
from .schemas import JobView, PlanCreate, RouteCreate
from .settings import ServiceSettings

log = logging.getLogger("parity.service")
STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 32_768


class RateLimiter:
    """Per-key token bucket."""

    def __init__(self, per_minute: int):
        self.rate, self.capacity = per_minute / 60.0, float(max(1, per_minute))
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._state.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._state[key] = (tokens, now)
                return False
            self._state[key] = (tokens - 1, now)
            return True


def _fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def create_app(
    settings: ServiceSettings | None = None, engine: PlanningEngine | None = None, start_engine: bool = True
) -> FastAPI:
    settings = settings or ServiceSettings.from_env()
    settings.validate()
    engine = engine or PlanningEngine(settings)
    jobs = JobStore(settings.max_concurrent_jobs, settings.max_queued_jobs, settings.job_ttl_s)
    metrics = Metrics()
    limiter = RateLimiter(settings.requests_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_engine and not engine.ready:
            threading.Thread(target=_safe_start, daemon=True).start()
        yield
        jobs.shutdown()
        engine.close()

    def _safe_start() -> None:
        try:
            engine.start()
            log.info("engine ready")
        except Exception:
            log.exception("engine failed to start")

    app = FastAPI(
        title="Parity Planner API",
        version="1.0.0",
        lifespan=lifespan,
        description="Travel plans from the cheapest agent topology that the study shows is good enough.",
    )
    app.state.engine, app.state.jobs, app.state.metrics = engine, jobs, metrics

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, status_code=413, headers={"x-request-id": rid})
        t0 = time.time()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error rid=%s", rid)
            response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        elapsed = time.time() - t0
        metrics.inc("planner_http_requests_total", method=request.method, path=path, status=response.status_code)
        metrics.observe("planner_http_request_seconds", elapsed)
        log.info(
            json.dumps(
                {
                    "rid": rid,
                    "method": request.method,
                    "path": path,
                    "status": response.status_code,
                    "ms": round(elapsed * 1000, 1),
                }
            )
        )
        response.headers["x-request-id"] = rid
        return response

    def caller(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        key = request.headers.get("x-api-key") or (auth[7:] if auth.lower().startswith("bearer ") else "")
        if settings.api_keys:
            if not key or not any(hmac.compare_digest(key, k) for k in settings.api_keys):
                raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
            who = _fingerprint(key)
        else:
            who = "anonymous"
        if not limiter.allow(who):
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "10"})
        return who

    def require_ready() -> None:
        if not engine.ready:
            raise HTTPException(
                503, "starting up: the travel database and evaluator are loading", headers={"Retry-After": "15"}
            )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": app.version}

    @app.get("/readyz")
    def readyz():
        if engine.ready:
            return {"status": "ready"}
        detail = {"status": "failed", "error": engine.startup_error} if engine.startup_error else {"status": "starting"}
        return JSONResponse(detail, status_code=503)

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus():
        c = jobs.counts()
        return metrics.render(
            {
                "planner_jobs_queued": c["queued"],
                "planner_jobs_running": c["running"],
                "planner_spend_usd_today": round(engine.spend.spent, 6),
                "planner_ready": int(engine.ready),
            }
        )

    @app.get("/v1/policy")
    def policy(_: str = Depends(caller)):
        return engine.policy.to_json()

    @app.post("/v1/route")
    def route(body: RouteCreate, _: str = Depends(caller), __: None = Depends(require_ready)):
        try:
            req, usage = engine.parse(body)
        except ParseError as e:
            raise HTTPException(422, str(e)) from e
        except SpendLimitReached as e:
            raise HTTPException(429, str(e)) from e
        except UPSTREAM_ERRORS as e:  # model API down, unreachable, overloaded or misconfigured key
            log.warning("upstream model error on /v1/route: %s", type(e).__name__)
            raise HTTPException(502, f"planning model unavailable ({type(e).__name__}); retry later") from e
        return {
            "parsed": req.model_dump(),
            "route": engine.route(req).model_dump(),
            "parse_usage": usage,
            "model": settings.default_model,
        }

    @app.post("/v1/plans", status_code=202, response_model=JobView)
    def create_plan(body: PlanCreate, who: str = Depends(caller), _: None = Depends(require_ready)):
        if engine.spend.exhausted:
            raise HTTPException(429, "daily spend limit reached", headers={"Retry-After": "3600"})

        def work(job: dict) -> None:
            req, parse_usage = engine.parse(body)
            decision = engine.route(req, body.strategy, body.model)
            jobs.update(job["id"], parsed=req.model_dump(), route=decision.model_dump())
            result = engine.run(body, req, decision)
            result["usage"]["parse_cost_usd"] = round(float(parse_usage.get("cost_usd", 0.0) or 0.0), 6)
            jobs.update(job["id"], result=result)
            metrics.inc(
                "planner_plans_total",
                strategy=decision.strategy,
                passed=str(bool(result["checks"] and result["checks"]["final_pass"])).lower(),
            )
            metrics.inc("planner_tokens_total", result["usage"]["total_tokens"])
            metrics.observe("planner_plan_seconds", result["seconds"])

        try:
            return jobs.submit(json.loads(body.model_dump_json()), work, who)
        except QueueFull as e:
            raise HTTPException(429, str(e), headers={"Retry-After": "30"}) from e

    @app.get("/v1/plans/{job_id}", response_model=JobView)
    def get_plan(job_id: str, who: str = Depends(caller)):
        view = jobs.view(job_id, who)
        if view is None:
            raise HTTPException(404, "no such plan")
        return view

    @app.get("/", response_class=HTMLResponse)
    def demo():
        return (STATIC / "index.html").read_text()

    return app
