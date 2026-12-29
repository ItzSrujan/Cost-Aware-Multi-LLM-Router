# Cost-Aware Multi-LLM Router

A production-ready FastAPI gateway that classifies incoming query complexity with a **System One decision model** (`perplexity/pplx-decider-flash-v1.3:free` via OpenRouter `/api/v1/decisions`), routes each prompt to the most cost-effective LLM tier, caches responses in Redis, and ships with retries, circuit breakers, Prometheus metrics, Grafana provisioning, Langfuse OTLP v4 tracing, and a 100-query evaluation harness.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Swagger UI"] --> API["FastAPI Gateway"]
    API --> Classifier["pplx Classifier<br/>(OpenRouter /decisions)"]
    Classifier --> Engine["Routing Engine<br/>(Policies + Constraints)"]
    Engine --> Cache{"Redis Cache<br/>(SHA-256)"}
    Cache -- HIT --> Client
    Cache -- MISS --> Fallback["Fallback Service<br/>(Retries + Circuit Breaker)"]
    Fallback --> Cheap["cheap tier<br/>nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"]
    Fallback --> Balanced["balanced tier<br/>nvidia/nemotron-3.5-super-vl:free"]
    Fallback --> Premium["premium tier<br/>nvidia/nemotron-3-ultra-550b-a55b:free"]
    Fallback --> Cost["Cost Tracker"]
    Cost --> PG["PostgreSQL"]
    API --> Prom["Prometheus /metrics"]
    Prom --> Grafana["Grafana :3000"]
    API --> Langfuse["Langfuse OTLP v4"]
```

---

## Key Features

- **Typed Decision Classification (`pplx`)**: Uses OpenRouter `/api/v1/decisions` (`state` + `questions` schema) with automatic local structural fallback if offline.
- **Intelligent Routing Engine**: Maps `easy → cheap`, `medium → balanced`, `hard → premium`, applies confidence-based escalation, filters by cost/latency/quality/provider constraints, and ranks candidates by strategy (`cost_optimized`, `balanced`, `quality_first`, `latency_first`).
- **Unified Multi-Provider Gateway**: OpenAI, Anthropic, Google Gemini, and OpenRouter adapters behind one `BaseLLMProvider` contract.
- **Caching & Cost Tracking**: Exact-match SHA-256 Redis caching (graceful no-op if Redis is down), per-token cost calculation, and savings vs an always-premium baseline.
- **Reliability Engineering**: Exponential-backoff retries, ranked fallback chain execution, and per-model circuit breakers (`CLOSED → OPEN → HALF_OPEN → CLOSED`).
- **Full Observability**: Structured `structlog` logs with `X-Request-ID`, Prometheus `/metrics`, auto-provisioned Grafana datasource, and Langfuse v4 OTLP/HTTP trace export.
- **Golden Dataset Evaluation**: 100 labeled queries with accuracy, confusion matrix, p50/p95 latency, routing risk, and Markdown benchmark reports.

---

## Live Benchmark Results (100-Query Golden Dataset)

Run against live `perplexity/pplx-decider-flash-v1.3:free` on OpenRouter (see [evaluation/benchmark_report.md](evaluation/benchmark_report.md)):

| Metric | Offline Fallback | **Live `pplx` (OpenRouter)** |
| :--- | :--- | :--- |
| **Complexity Accuracy** | `84.0%` | **`99.0%`** (`34/34` easy, `32/33` medium, **`33/33` hard**) |
| **Task Type Accuracy** | `82.0%` | **`88.0%`** |
| **Hard-tier F1** | `0.875` | **`1.000`** |
| **Over-routed (cost waste)** | `7` | **`0`** |
| **Severe under-routed (`hard → easy`)** | `0` | **`0`** |
| **Cost Savings vs Always-Premium** | `37.63%` | **`30.56%`** *(simulated tier pricing)* |
| **Classifier Latency (p50 / p95)** | `0.02 / 0.03 ms` | **`691.8 / 1918.6 ms`** |

> **Note:** OpenRouter `:free` models cost `$0.00` in real billing. Internal simulated tier pricing in `app/router/model_registry.py` is used to exercise cost-aware routing policies, constraints, and savings benchmarks.

---

## Project Structure

```text
app/
├── api/          # FastAPI routes & Pydantic request/response schemas
├── core/         # Settings (pydantic-settings), structlog, domain exceptions
├── db/           # Async SQLAlchemy engine, RequestLog model, repository
├── decision/     # Typed classifier interface & pplx OpenRouter adapter
├── llm/          # Unified provider interface (OpenRouter, OpenAI, Anthropic, Google)
├── monitoring/   # Prometheus metrics registry & /metrics serializer
├── router/       # ModelRegistry, routing policies, constraints, RoutingEngine
└── services/     # Redis cache, cost tracker, retries/circuit breaker, Langfuse tracing
evaluation/       # 100-query golden dataset, eval scripts, benchmark_report.md
monitoring/       # Prometheus scrape config & Grafana datasource provisioning
scripts/          # Standalone DB init script
tests/            # Pytest unit & integration tests (28 tests)
```

---

## Quickstart

### 1. Configure Environment
```powershell
Copy-Item .env.example .env
```
Set your `OPENROUTER_API_KEY` in `.env` (never commit `.env`). Optionally set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.

### 2. Run Full Stack with Docker Compose
```powershell
docker compose up --build -d
docker compose exec -T api python scripts/init_db.py
```

Services started:
- **FastAPI & Swagger UI**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`
- **Prometheus**: `http://localhost:9090` (targets at `/targets`)
- **Grafana**: `http://localhost:3000` (`admin` / `admin`)
- **PostgreSQL**: `localhost:5433` (mapped to avoid conflict with local Postgres on `5432`)
- **Redis**: `localhost:6379`

### 3. Local Development Workflow (`uv`)
```powershell
uv sync --extra dev
docker compose up -d postgres redis
uv run uvicorn app.main:app --reload
```

---

## API Reference

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service, PostgreSQL, and Redis health (`200` / `503`) |
| `GET` | `/models` | List registered models, tiers, capabilities, and pricing |
| `POST` | `/classify` | Classify query complexity & task type via `pplx` |
| `POST` | `/route` | Classify and return selected model + fallback chain |
| `POST` | `/generate` | End-to-end classify → route → cache → retry/fallback → cost → metrics |
| `GET` | `/metrics` | Prometheus scrape endpoint |
| `GET` | `/circuit-breakers` | Live per-model circuit breaker states |

### Example `POST /generate` Payload
```json
{
  "query": "Design a distributed rate limiter using Redis and discuss trade-offs.",
  "classifier": "pplx",
  "strategy": "balanced",
  "temperature": 0.7,
  "max_tokens": 512,
  "bypass_cache": false
}
```

---

## Testing, Linting & Benchmarks

```powershell
# Lint & unit/integration tests
uv run --no-sync ruff check app scripts tests evaluation
uv run --no-sync pytest -v

# 100-query evaluation (offline fast check or live OpenRouter pplx)
uv run python -m evaluation.quality_eval
uv run python -m evaluation.quality_eval --live
```

---

## Observability (Prometheus PromQL)

```promql
# Requests by model and tier
sum by (model_id, tier) (llm_router_requests_total)

# Cache hit ratio (%)
100 * sum(llm_router_cache_hits_total) / clamp_min(sum(llm_router_requests_total), 1)

# p95 latency (seconds)
histogram_quantile(0.95, sum by (le) (rate(llm_router_latency_seconds_bucket[5m])))

# Circuit breaker state (0=closed, 1=half_open, 2=open)
llm_router_circuit_state
```
