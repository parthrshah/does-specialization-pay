# ✈️ TripMate AI: Multi-Agent vs. Single-Agent Travel Planning

TripMate is a multi-agent travel planner built with LangGraph, FastAPI and MCP tools. You describe a trip in plain English and get back flights, hotels, weather and a day-by-day itinerary.

TripMate is also the testbed for our research question:

> **Does specialization pay?** With compute held equal, when does a team of specialist agents beat a single tool-using agent, and how far does one agent's error spread?

The repository contains both the **web app** and the **experiment harness** that compares three agent architectures under the same token budget.

**Team 46** · Parth R. Shah, Mayura Zadane, Ashish Jaiswal · Khoury College of Computer Sciences, Northeastern University · supervised by Prof. Ryan Rad · December 2026

---

## Contents

- [Architecture](#architecture)
- [The three designs we compare](#the-three-designs-we-compare)
- [Results (Part 1)](#results-part-1)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running the web app](#running-the-web-app)
- [Running the experiments](#running-the-experiments)
- [Known limitations](#known-limitations)
- [Acknowledgments](#acknowledgments)

---

## Architecture

### System overview (web app)

```mermaid
flowchart LR
    U(["User in browser"]) -->|"trip request"| API["FastAPI<br/>app.py"]
    API --> BE["backend.py<br/>run_travel_agent()"]
    BE -->|"1. fetch tool data"| TOOLS["MCP tool servers · mcp_client.py<br/>AviationStack (stdio, uvx)<br/>Tavily (remote HTTP)<br/>Weather (custom server)"]
    BE -->|"2. run graph"| G["LangGraph pipeline<br/>core/graphs.py<br/>5 agents, shared state"]
    G <-->|"LLM calls"| LLM["OpenRouter<br/>Llama 3.3 70B"]
    G <-->|"checkpoints"| DB[("PostgreSQL")]
    G -.->|"traces"| LS["LangSmith"]
    G -->|"final plan"| API
    API -->|"Markdown plan"| U
```

1. **Fetch:** the backend asks the LLM for the destination cities, then fetches airports and airlines (AviationStack), hotels (Tavily) and weather (OpenWeather) through MCP.
2. **Plan:** the LangGraph pipeline runs five agents that share one `TravelState`.
3. **Store and trace:** PostgreSQL saves the conversation state; LangSmith records every LLM call.

### The TripMate pipeline in detail

```mermaid
flowchart LR
    REQ(["Trip request<br/>+ tool data"]) --> F

    subgraph PIPE["Sequential pipeline: 5 LLM calls, fixed order"]
        F["Flight Agent"] --> H["Hotel Agent"] --> W["Weather Agent"] --> I["Itinerary Agent"] --> FIN["Final Agent"]
    end

    F -.- V1{{"V1 plausibility"}}
    H -.- V2{{"V2 hotel names<br/>grounded in Tavily"}}
    W -.- V3{{"V3 weather matches<br/>OpenWeather"}}
    FIN -.- V4{{"V4 final check"}}

    INJ1["RQ3: fake hotel"] -.->|"injected"| H
    INJ2["RQ3: fake snowstorm"] -.->|"injected"| W

    FIN --> OUT(["Final plan<br/>JSON summary + 7 sections"])
    OUT --> CHK["Plan checker<br/>days · cities · budget · hotels · rules"]
```

- **V1–V4** are the verification checkpoints: plain Python rules, zero tokens, switched on only in RQ3 experiments.
- **Error injection** plants one fake fact into one agent's output (RQ3 only) to test whether it spreads to the final plan.
- **The plan checker** grades the final plan automatically. It is the evaluation, not part of the system.

---

## The three designs we compare

All three use the **same agents, prompts, cached tool data, model and output format**. Only the structure changes.

**1 · Single agent (baseline):** one LLM gets all the tool data, drafts the whole plan, then checks and revises it while budget remains.

```mermaid
flowchart LR
    IN(["Trip request<br/>+ all tool data"]) --> D["Draft the whole plan<br/>1 LLM call"]
    D --> R["Self-check and revise<br/>1 LLM call each"]
    R --> B{"Budget left for<br/>another revision?<br/>max 3"}
    B -->|"yes"| R
    B -->|"no"| OUT(["Final plan"])
```

**2 · Sequential pipeline (existing TripMate):** five specialists in a fixed order, sharing one state.

```mermaid
flowchart LR
    IN(["Trip request<br/>+ tool data"]) --> F["Flight"] --> H["Hotel"] --> W["Weather"] --> I["Itinerary"] --> FIN["Final"] --> OUT(["Final plan"])
```

**3 · Supervisor hub:** every agent reports back to a supervisor, which picks who works next and can review the plan and send one agent back.

```mermaid
flowchart LR
    IN(["Trip request<br/>+ tool data"]) --> SUP{"Supervisor<br/>routes the work"}
    SUP <--> F["Flight"]
    SUP <--> H["Hotel"]
    SUP <--> W["Weather"]
    SUP <--> I["Itinerary"]
    SUP <--> FIN["Final"]
    SUP <-->|"plan ready / verdict"| REV["Review<br/>finish, or revise one agent"]
    SUP -->|"finished or out of rounds"| OUT(["Final plan"])
```

| | Single agent | Sequential pipeline | Supervisor hub |
| --- | --- | --- | --- |
| Who decides the order | One agent does everything | Fixed in code | Supervisor LLM |
| LLM calls per request | 1 draft + up to 3 revisions | 5 | 5 + routing + reviews |
| Token budget (RQ1) | 1.25 × pipeline's tokens | Sets the reference | 1.25 × pipeline's tokens |
| Research questions | RQ1 | RQ1, RQ3 | RQ1, RQ2 |

**Equal compute:** the pipeline runs first. Its average tokens on each trip and model set the cap for the single agent and the hub (1.25 ×). Optional steps, such as a revision or a review, only run if they fit in the budget.

### Experiment workflow

```mermaid
flowchart LR
    T["tasks.json<br/>15 trips<br/>easy · medium · hard"] --> C["cache_tools.py<br/>fetch tool data once"]
    C --> R["run_experiments.py<br/>300 runs (RQ1–RQ3), 5 in parallel"]
    R --> CSV[("results.csv<br/>+ plans/*.md")]
    CSV --> RG["regrade.py<br/>re-grade saved plans"]
    RG --> A["analyze.py<br/>tables + charts"]
    CSV --> A
```

---

## Results (Part 1)

The original Part 1 study ran **300 runs** on TripMate (RQ1–RQ3, 15 trips) with **Llama 3.3 70B** and **Llama 3.1 8B** through OpenRouter, for a total cost of **$0.36**. Numbers below use the corrected grades from `regrade.py` (see [Known limitations](#known-limitations)) and match the final report ([`paper/main.pdf`](../paper/main.pdf)), which adds Claude models, long trips and the follow-up experiments.

| Question | Finding |
| --- | --- |
| **RQ1: complexity** | Easy trips: 59 of 60 runs valid across the three designs. Over all 15 trips, pooling both Llama models, the pipeline leads the single agent by +25.0 points (95% CI +10 to +40; 10 trip-model pairs better, 1 worse; sign test p = 0.012) and the hub by +21.7 points (p = 0.021). |
| **RQ2: structure** | One, two or three supervisor review rounds (70B, 5 hard trips × 2 repeats): 7, 8 and 6 valid plans of 10. Extra rounds cost 22–23% more tokens with no measurable gain. |
| **RQ3: error spread** | Without verification, a planted fake fact reached the final plan in 20% (70B, 6 of 30) and 67% (8B, 10 of 15) of pipeline runs. With the four checkpoints on: 0 of 45. |

**Valid plans (every rule met), RQ1, 15 trips × 2 repeats:**

| Model | Single agent | Pipeline | Supervisor hub |
| --- | --- | --- | --- |
| Llama 3.3 70B | 77% | 97% | 97% |
| Llama 3.1 8B | 67% | 97% | 90% |

The single agent's main failure was dropping "every day" diet rules (vegetarian, vegan, halal, gluten-free) on long trips: 11 of its 20 hard-trip runs.

**Compared with Part 2** (TravelPlanner benchmark, Claude Haiku and Sonnet, 250,000 tokens per query), the result flips: there the single agent passed the most plans. The follow-up experiments in the report trace the TripMate gain to **decomposition, not specialization**: the same single agent, writing its plan three days per call at the same budget, reaches 90% valid plans on medium and hard trips with Llama 3.1 8B (55% in one call), within 5 points of the pipeline. Rule-based verification helped in both settings, provided the checks fail closed.

---

## Tech stack

- Python 3.10+
- LangGraph, LangChain (`langchain-openai`, `langchain-mcp-adapters`)
- OpenRouter: Llama 3.3 70B Instruct (default) and Llama 3.1 8B Instruct
- MCP tools: Tavily (remote), AviationStack (`uvx aviationstack-mcp`), custom OpenWeather server
- FastAPI, Jinja2, HTML/CSS/JavaScript frontend
- PostgreSQL (LangGraph checkpointer, web app only)
- LangSmith (tracing)
- pandas, matplotlib (analysis)

---

## Project structure

```text
.
├── app.py                        # FastAPI web server
├── backend.py                    # Web app: fetch live tool data, run the pipeline
├── llm_provider.py               # OpenRouter LLM setup (any model, cheapest provider, real cost)
├── mcp_client.py                 # MCP client: Tavily, AviationStack, Weather
├── custom_weather_mcp_server.py  # Custom OpenWeather MCP server
├── core/                         # Shared by the web app and the experiments
│   ├── agents.py                 # The 5 agents
│   ├── graphs.py                 # Pipeline, supervisor hub, single agent
│   ├── prompts.py                # All prompts in one place
│   ├── llm_client.py             # Token + cost tracking, budgets, free mock model
│   ├── context.py                # Per-run settings (verification, injection, rounds)
│   ├── verifier.py               # Verification checkpoints V1–V4
│   ├── injection.py              # Fake-fact injection for RQ3
│   ├── plan_checker.py           # Automatic grading of plans
│   └── json_utils.py             # Safe JSON parsing and text matching
├── experiments/
│   ├── tasks.json                # 15 trip requests with their rules
│   ├── config.py                 # Models, repeats, budget, run plans
│   ├── cache_tools.py            # Fetch tool data once
│   ├── run_experiments.py        # Run every experiment, one CSV row per run
│   └── analyze.py                # Summary tables and charts
├── templates/, static/           # Web frontend
├── tools/                        # Older non-MCP tool versions (not used by default)
├── test.py                       # Lists the available MCP tools
├── .env.example                  # Template for your .env
└── requirements.txt
```

---

## Setup

### Prerequisites

- Python 3.10 or newer (we used a conda environment called `travel`)
- `uvx` for the AviationStack MCP server
- PostgreSQL, only for the web app
- API keys: OpenRouter, Tavily, OpenWeather, AviationStack, LangSmith (optional)

### Install

```bash
conda activate travel          # or: python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Environment variables

Copy `.env.example` to `.env` and fill in your own keys. **Never commit or share `.env`.**

```env
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct
AVIATIONSTACK_API_KEY=...
OPENWEATHER_API_KEY=...
TAVILY_API_KEY=tvly-...
DEFAULT_ORIGIN_IATA=IAD
DATABASE_URL=postgresql://user:password@localhost:5432/tripmate
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=TripMate-AI
```

Check the MCP connections:

```bash
python test.py    # should list tavily_search, list_airports, get_current_weather, get_forecast, ...
```

---

## Running the web app

```bash
python app.py
```

Open http://127.0.0.1:8000 and enter a request such as *"Plan a 5-day trip from Boston to Rome and Florence under $2,500."*

API endpoints:

- `GET /health`: health check
- `POST /api/travel`: plan a trip

```bash
curl -X POST http://127.0.0.1:8000/api/travel \
  -H "Content-Type: application/json" \
  -d '{"message":"Plan a 3-day trip to Tokyo with a budget of $1200"}'
```

The response includes `answer` (the Markdown plan), each agent's output, `llm_calls` and `tokens`.

---

## Running the experiments

Run every command from the project folder. The experiments do **not** need PostgreSQL.

| Step | Command | Time | Cost |
| --- | --- | --- | --- |
| 1. Free test with a fake model | `python experiments/cache_tools.py --mock`<br/>`python experiments/run_experiments.py --mock --pilot` | 1 min | $0 |
| 2. Cache real tool data | `python experiments/cache_tools.py` | 3–5 min | free tiers |
| 3. Real pilot (6 runs) | `python experiments/run_experiments.py --pilot` | 5 min | about $0.01 |
| 4. Original Llama study (300 runs) | `python experiments/run_experiments.py --models llama70b,llama8b --only rq1,rq2,rq3` | about 80 min | about $0.36 |
| 5. Re-grade saved plans | `python experiments/regrade.py` | seconds | $0 |
| 6. Tables and charts | `python experiments/analyze.py --regraded` | seconds | $0 |

- **Resuming:** stop with `Ctrl + C` at any time. Running the same command again skips finished runs and retries failed ones.
- **Spending limit:** the runner stops starting new runs after `MAX_SPEND_USD` ($6 by default, or `--max-spend`).
- **Fewer parallel runs:** `--workers 3` if you see rate-limit errors.
- **Subsets:** `--models llama70b` or `--only rq1,rq3`. Without `--models` and `--only`, the runner plans every model and experiment in `experiments/config.py`, including the Claude and bridging runs (about $2 in total; see the top-level README).

Outputs go to `experiments/results/`:

| File | Contents |
| --- | --- |
| `results.csv` | One row per run: tokens, cost, plan quality, verification counts |
| `results_regraded.csv` | The same rows, graded with the current checker |
| `plans/*.md` | Every final plan, readable |
| `analysis_regraded/` | `summary.md`, CSV tables and four charts (`analysis/` without `--regraded`) |

---

**References**
1. Xie et al., *TravelPlanner: A Benchmark for Real-World Planning with Language Agents*, ICML 2024.
2. Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, arXiv 2025.
3. Li et al., *More Agents Is All You Need*, TMLR 2024.
