# Planning API image. The 2022 travel database (~310 MB) is mounted at /app/data, not baked in:
#   docker compose run --rm planner python -m parity download   # once
#   docker compose up -d
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --home /app app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# Run from source (python -m parity): the vendored evaluator in third_party/ is resolved relative to it,
# and third_party/travelplanner/database is a symlink into the mounted /app/data.
COPY parity ./parity
COPY third_party ./third_party
COPY configs ./configs
COPY results/policy.json ./results/policy.json
RUN mkdir -p /app/data /app/runs && chown -R app:app /app/data /app/runs

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "parity", "serve", "--host", "0.0.0.0", "--port", "8000"]
