# Security

## Secrets

* Model keys come only from the environment (`ANTHROPIC_API_KEY`); `.env` is git- and docker-ignored.
  Use a dedicated key with a spend limit set in the Claude Console, and rotate it after experiments.
* Keys are never logged or written to run files. The API stores a SHA-256 fingerprint of a
  client key (first 12 hex characters) to scope job ownership, never the key itself.
* The original reference archive contained live-looking credentials (Groq, Tavily, AviationStack,
  OpenWeather, LangSmith, a Postgres URL). They are not used anywhere in this project. Rotate any
  of them that are yours.

## API controls

| Threat | Control |
|---|---|
| Unauthenticated use | API keys required unless `PLANNER_ALLOW_ANONYMOUS=1` (local only); constant-time comparison. |
| Cost abuse | Per-key rate limit, bounded job queue, per-plan token cap (≤ 400k), daily dollar cap. |
| Oversized input | 32 KB body limit, 2,000-character query, strict schema (`extra="forbid"`). |
| Data leakage between users | Jobs are readable only by the key that created them; jobs expire. |
| Prompt injection | Tools are read-only over a closed-world database (no web, no code execution, no writes); each agent only sees the tools its role allows; plans are validated by deterministic checks. A hostile query can at worst produce a poor plan for its own caller. |
| Internal error disclosure | Generic 500s with a request id; details go to server logs only. |
| Container | Non-root user, read-only root filesystem, port bound to localhost by default; put a TLS proxy in front for public use. |

## Reporting

Report vulnerabilities privately to the maintainers (team contacts in the README) rather than in a public issue.
