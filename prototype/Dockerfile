# TripMate Router: build from the repository root
#   docker build -f prototype/Dockerfile -t tripmate-router .
#   docker run -p 8000:8000 --env-file .env tripmate-router          # live (needs a model key)
#   docker run -p 8000:8000 -e TRIPMATE_MOCK=1 tripmate-router        # offline demo, no key
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LANGSMITH_TRACING=false
WORKDIR /app
COPY prototype/requirements.txt prototype/requirements.txt
RUN pip install --no-cache-dir -r prototype/requirements.txt
# only what the service needs: agents, grader, tool cache, recorded runs for replay
COPY part1_tripmate/core part1_tripmate/core
COPY part1_tripmate/experiments/__init__.py part1_tripmate/experiments/config.py part1_tripmate/experiments/tasks.json part1_tripmate/experiments/tasks_replication.json part1_tripmate/experiments/tasks_long.json part1_tripmate/experiments/
COPY part1_tripmate/experiments/cache/tool_cache.json part1_tripmate/experiments/cache/
COPY part1_tripmate/experiments/results/results_regraded.csv part1_tripmate/experiments/results/results_rq5_regraded.csv part1_tripmate/experiments/results/results_rq6_regraded.csv part1_tripmate/experiments/results/
COPY part1_tripmate/experiments/results/plans part1_tripmate/experiments/results/plans
COPY part1_tripmate/llm_provider.py part1_tripmate/
COPY prototype prototype
RUN useradd --create-home app && chown -R app /app
USER app
WORKDIR /app/prototype
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
