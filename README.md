# E-commerce Support Triage

[![CI](https://github.com/augustoqas/data-screening-and-structuring/actions/workflows/ci.yml/badge.svg)](https://github.com/augustoqas/data-screening-and-structuring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)

> An LLM pipeline that turns messy customer support messages into validated, structured data, and an eval harness that proves, with numbers, how reliable it is.

**Status:** All four phases complete: pipeline, eval harness, resilience layers, and a product layer (FastAPI service, SQLite persistence, review console, Docker). See the [roadmap](#roadmap).

## The problem

Online stores receive thousands of free-text messages a day: *"oi, fui cobrado duas vezes no cartão pelo pedido 77120 (R$ 349,90 cada) e ainda por cima a entrega ta atrasada uma semana"*. Before anyone can act on them, someone has to read each one and decide what it is about, how urgent it is, and which order it refers to.

Companies rarely need another chatbot for this. They need that messy text converted into **clean records a normal system can store, route and report on**: reliably, at scale, with a clear answer to *"what happens when the model gets it wrong?"*.

## What it does

The message above, run through the pipeline (real output, `gpt-5.4-mini`):

```json
{
  "status": "success",
  "result": {
    "category": "payment_issue",
    "requested_action": "refund",
    "priority": "urgent",
    "priority_reason": "Há cobrança duplicada no cartão, o que indica perda financeira em andamento.",
    "sentiment": "frustrated",
    "summary": "O cliente relata cobrança em duplicidade no cartão para o pedido 77120, com dois lançamentos de R$ 349,90 cada. Também informa que a entrega está atrasada há uma semana.",
    "order_ids": ["77120"],
    "products": [],
    "amounts_brl": [349.9, 349.9]
  },
  "error": null,
  "model": "gpt-5.4-mini-2026-03-17",
  "prompt_version": "v1",
  "input_tokens": 982,
  "output_tokens": 114,
  "latency_ms": 2693.46
}
```

Two problems were mentioned; the pipeline picked the one losing money right now (the duplicate charge) and kept the other in the summary. `"R$ 349,90"` became the number `349.9`. Every outcome records the exact model version, prompt version, tokens and latency.

What every value means is defined in the [taxonomy](docs/taxonomy.md).

## How reliable is it?

The eval harness runs a labelled [golden set](evals/golden_set.jsonl) of 100 cases (3 repetitions each) through the pipeline and scores the output. Prompt `v1`, `gpt-5.4-mini` (the default), measured 2026-12-02:

| Metric | `gpt-5.4-mini` |
|---|---|
| Exact match (all fields correct) | **61%** |
| Structural validity | 100% |
| Accuracy: category / action / priority | 94% / 93% / 79% |
| Hallucinated entities | 0% |
| Consistency across repetitions | 76% |
| Latency p95 | 3403ms |
| Cost per correct answer | $0.00187 |

The model produces valid JSON every time and never invents an order number or amount. The remaining gap is semantic: priority and the subjective fields (`requested_action`, `sentiment`) are the weakest, and their errors cluster on genuine judgement calls, which is what the phase-3 business rules target. The harness is what turns these claims into numbers instead of impressions.

These numbers are measured on the current 100-case set; the earlier, easier 34-case set scored higher (74% exact match), which says more about the benchmark than the model.

### Choosing the model with data

The harness is what makes model choice a measurement, not a guess. The 100-case set has been run against two larger models, and neither replaced the default ([gpt-5.2 analysis](docs/evals/model-comparison-5-2.md), [gpt-6.1-sol analysis](docs/evals/model-comparison-6-1-sol.md)):

| Metric | `gpt-5.4-mini` | `gpt-5.2` | `gpt-6.1-sol` |
|---|---|---|---|
| Exact match | **61%** | 58% | 30% |
| Accuracy: category | 94% | 94% | **98%** |
| Accuracy: action / priority / sentiment | **93% / 79% / 88%** | 88% / **83%** / 90% | 62% / 78% / 70% |
| Consistency across repetitions | 76% | **87%** | 81% |
| Cost per request | **$0.00115** | $0.00301 (+163%) | $0.00283 (+146%) |

The two comparisons are separate runs: the `mini` column is from the gpt-5.2 run (2026-12-02). In the gpt-6.1-sol run (2026-12-14) mini measured 63% exact match and 82% priority on the same set, which is the run-to-run spread to keep in mind when reading any single percentage point here.

`gpt-5.2` is equal on category and entity grounding, better on priority and consistency, but marginally lower on exact match at 2.6x the cost and higher latency, and most of its gap is in the subjective fields (`requested_action`, `sentiment`). `gpt-5.4-mini` stays the default.

`gpt-6.1-sol` looks far worse on exact match, and that number is misleading: 65% of its `requested_action` errors are a single systematic reading (it answers `none` when the customer describes a problem without asking for anything, which is what the taxonomy literally says) and 79% of its `sentiment` errors are one boundary call (`frustrated` read as `neutral`). On `category`, the field with the sharpest definitions, it beats mini 98% to 94%. The run found a labelling bug, not a weaker model: prompt `v1` and the labels encode mini's reading of two underspecified fields. mini stays the default because it is 2.5x cheaper and fits the current spec, but that comparison is inconclusive until the spec is tightened and re-run. (The original [mini vs nano baseline](docs/evals/baseline-v1.md) is kept as a 34-case historical record.)

## Design highlights

The LLM call is the easy part. The project is about everything around it:

- **One contract, used twice.** A single Pydantic model is sent to the LLM as a strict JSON schema *and* validates the answer, so what we ask for and what we accept cannot drift apart. ([ADR 0001](docs/adr/0001-single-schema-for-prompt-and-validation.md))
- **Normalisation and rejection.** Validators turn `" #48213 "` into `"48213"` and reject well-formed but unusable outputs: empty summaries, negative amounts, invented fields.
- **Schema-valid is not the same as correct.** Business rules check the output against the triage policy (an `out_of_scope` message cannot be `urgent`; a damaged item is `high`, not `urgent`) and flag violations for review. On the v1 baseline they catch 69% of the model's priority errors at 100% precision, for no API cost. ([measured impact](docs/evals/business-rules-v1.md))
- **The model cannot invent an order number.** A grounding check verifies every extracted order id and amount against the original message, so a fabricated value is flagged, not acted on. It catches 100% of injected fabrications and never flags a real entity. ([measured impact](docs/evals/grounding-v1.md))
- **A flagged answer gets one chance to fix itself.** When a check fails, the pipeline feeds the exact errors back to the model and asks again. Every attempt is recorded. On the golden set, retry fixed 54% of the answers it acted on and broke none, leaving cost per correct answer essentially flat. ([measured impact](docs/evals/retry-v1.md))
- **Nothing invalid is auto-accepted.** Only a clean answer becomes `success`; anything still flagged after retries is routed to a `needs_review` queue for a human, never silently stored. With retry off, the queue catches only genuinely wrong answers and lifts auto-accepted accuracy from 76% to 85%. ([the trade-off, measured](docs/evals/review-v1.md))
- **Failures are data.** A bad model answer becomes a `failed` outcome with the raw output, tokens and latency, never a crash in the middle of a batch. ([ADR 0004](docs/adr/0004-failures-as-outcomes.md))
- **Provider-independent and testable.** The pipeline depends on a small `LLMClient` protocol; tests use a fake client to reproduce every failure offline. ([ADR 0002](docs/adr/0002-llm-client-protocol.md))
- **Versioned prompts.** Prompts are immutable files (`v1.md`, `v2.md`...), so changes can be measured instead of guessed. ([ADR 0003](docs/adr/0003-versioned-prompt-files.md))
- **Prompt-injection hardening.** Customer text is fenced as data and cannot close the fence early.

## Architecture

![Triage pipeline: message to prompt to LLM to validation, grounding and business-rule checks, with a retry loop and routing to success, needs_review or failed](docs/architecture.svg)

A message is turned into a validated record, then routed: a clean result is auto-accepted, a flagged one is retried and, if still not trustworthy, sent to a human. Components, request flow, error handling, security and testing strategy, with detailed component and sequence diagrams, are in [docs/architecture.md](docs/architecture.md).

## Getting started

**Requirements:** Python 3.11+ and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
git clone https://github.com/augustoqas/data-screening-and-structuring.git
cd data-screening-and-structuring

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env             # Windows: copy .env.example .env
# then open .env and set OPENAI_API_KEY
```

`.env` is git-ignored. Setting a low monthly spending limit on your OpenAI project is recommended; one message costs roughly a tenth of a US cent with the default model.

## Usage

```bash
triage "comprei um fone, pedido #48213, chegou quebrado"   # message as argument
triage --file mensagem.txt                                  # from a UTF-8 file
echo "cadê meu pedido??" | triage                           # from stdin
triage "..." --model gpt-5.4-nano --prompt-version v1       # override settings
triage "..." --max-attempts 1                               # disable retry for this run
```

The full outcome is printed as JSON.

| Exit code | Meaning |
|---|---|
| `0` | Success: a clean result, auto-accepted |
| `3` | The result needs human review (see `review_reason` and `rule_violations`) |
| `1` | The pipeline returned a `failed` outcome (see `error` and `raw_output`) |
| `2` | Usage or configuration error (missing key, invalid setting, missing file...) |

From Python:

```python
from triage import TriagePipeline
from triage.config import get_settings
from triage.llm import OpenAIClient

settings = get_settings()  # reads .env and environment variables
client = OpenAIClient(settings.model, api_key=settings.openai_api_key.get_secret_value())
pipeline = TriagePipeline(client, prompt_version=settings.prompt_version)

outcome = pipeline.run("pedi tênis 42 e veio 38")
if outcome.status == "success":
    print(outcome.result.category)  # wrong_item
```

## HTTP API

The same pipeline is exposed over HTTP with FastAPI. Start the server:

```bash
triage-api                       # serves on http://127.0.0.1:8000
```

- [http://127.0.0.1:8000/](http://127.0.0.1:8000/) is the **review console**: a page where a human clears the flagged queue (approve a draft, or correct it field by field), side by side with the original message.
- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) is the interactive, self-documenting OpenAPI page you can send requests from.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/messages` | Triage one message |
| `POST` | `/messages/batch` | Triage up to 100 messages at once |
| `GET` | `/messages/{id}` | Fetch a stored record |
| `GET` | `/review/pending` | List records awaiting human review |
| `POST` | `/review/{id}/approve` | Accept a flagged draft as correct |
| `POST` | `/review/{id}/correct` | Replace a flagged draft with a corrected result |

A clean result is stored as `auto_approved`; a `needs_review` or `failed` one goes to the pending queue, so the review endpoints (and the console at `/`) are where the phase-3 routing becomes actionable. Records persist to SQLite (`TRIAGE_DATABASE_PATH`, default `triage.db`), so they survive a restart; every model attempt, with its cost and error, is stored in its own row for auditing. The storage lives behind a small interface, so moving from the earlier in-memory store to SQLite changed no route or service code. The server starts without an API key, so `/health` and `/docs` always work; triaging a message returns `503` until `OPENAI_API_KEY` is set.

```bash
curl -s localhost:8000/messages -H 'content-type: application/json' \
  -d '{"message": "comprei um fone, pedido #48213, chegou quebrado"}'
```

Send an `Idempotency-Key` header to make a submission safe to retry: a repeat with the same key returns the stored record instead of triaging (and paying) again.

```bash
curl -s localhost:8000/messages -H 'content-type: application/json' \
  -H 'Idempotency-Key: order-7781' -d '{"message": "cadê meu pedido?"}'
```

## Docker

Run the whole service with one command, no Python setup required:

```bash
docker compose up --build        # builds the image and serves on http://localhost:8000
```

`OPENAI_API_KEY` is read from your `.env` (the same file the app uses); without it the service still starts and `/health` and `/docs` work, but triaging returns `503`. The SQLite database lives in a named volume (`triage-data`), so records survive `docker compose down` and restarts. The image is slim and runs as a non-root user. Stop with `Ctrl+C`, or `docker compose down` to remove the container (the volume, and its data, stays until `docker compose down -v`).

## Configuration

Set in `.env` or as environment variables. Invalid values are rejected at startup with a clear message.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | (required) | OpenAI API key |
| `TRIAGE_MODEL` | `gpt-5.4-mini` | Model used for triage |
| `TRIAGE_PROMPT_VERSION` | `v1` | Prompt file under `src/triage/prompts/` |
| `TRIAGE_MAX_ATTEMPTS` | `2` | Model calls per message; `1` disables retry on a flagged answer |
| `TRIAGE_DATABASE_PATH` | `triage.db` | SQLite file for the API's stored records; `:memory:` for an ephemeral run |
| `TRIAGE_REQUEST_TIMEOUT_S` | `30` | Timeout per API request, in seconds |
| `TRIAGE_TEMPERATURE` | unset | Only for models that accept it; reasoning models reject it |
| `TRIAGE_REASONING_EFFORT` | unset | `minimal`, `low`, `medium` or `high` (reasoning models only) |

## Development

```bash
pytest                    # unit tests: offline, no API key needed
ruff check .              # lint
ruff format .             # format
```

CI runs lint and tests on Python 3.11, 3.12 and 3.13, and builds the Docker image, for every pull request; `main` only accepts merges through pull requests with passing checks.

Unit tests check the code. Whether the *model* classifies messages correctly is a different question, answered by the eval harness in phase 2.

## Project structure

```text
├── src/triage/
│   ├── schemas.py         # Data contract: enums, TriageResult, TriageOutcome, strict JSON schema
│   ├── prompts/
│   │   ├── __init__.py    # Prompt loading and injection-safe message building
│   │   └── v1.md          # System prompt, version 1
│   ├── llm.py             # LLMClient protocol and OpenAI implementation
│   ├── pipeline.py        # TriagePipeline: LLM -> validation -> grounding -> rules -> retry -> outcome
│   ├── grounding.py       # Grounding: extracted order ids and amounts must be in the message
│   ├── rules.py           # Business-rule engine: policy checks over a valid result
│   ├── config.py          # Settings from environment / .env
│   ├── cli.py             # `triage` command
│   ├── eval/              # Eval harness: dataset, runner, metrics, report
│   └── api/               # FastAPI service: app, routes, service, stores, review console (static/)
├── evals/
│   ├── golden_set.jsonl   # 100 labelled test cases
│   ├── configs/           # Comparison configs (which variants to run)
│   └── prices.json        # Token prices for cost metrics
├── tests/                 # pytest suite (fake LLM client, no network)
├── scripts/               # Offline analyses (e.g. rule-engine impact on a saved run)
├── docs/
│   ├── architecture.md    # Components, flow, error handling, security, testing
│   ├── taxonomy.md        # Meaning of every category, priority and field
│   ├── evals/             # Measured baselines and analysis
│   └── adr/               # Architecture decision records
├── .github/workflows/     # CI (lint, tests, Docker build)
├── Dockerfile             # Slim, non-root image for the API
├── docker-compose.yml     # One-command run, with a volume for the database
├── .env.example           # Configuration template
└── pyproject.toml
```

## Evaluating

```bash
triage-eval evals/configs/mini-vs-nano.json   # run the golden set, save results, print a report
triage-report runs/<saved-run>.json           # re-render a report from a saved run (no API calls)
```

`triage-eval` runs every golden case against each variant, scores the output (accuracy, hallucination, latency, cost) and highlights where one variant regresses against another. See the [v1 baseline](docs/evals/baseline-v1.md).

## Roadmap

Each phase ends in a usable, documented state. Work is tracked in [issues and milestones](https://github.com/augustoqas/data-screening-and-structuring/milestones).

- [x] **Phase 1 - Core:** data schema, OpenAI client, versioned prompts, pipeline, CLI, CI, architecture docs
- [x] **Phase 2 - Eval harness:** golden set, runner comparing configurations, metrics (accuracy, p95 latency, cost per correct answer), comparative report, documented v1 baseline
- [x] **Phase 3 - Resilience:** business-rule validation, grounding check, retry with error feedback, human review queue, each change measured against the baseline
- [x] **Phase 4 - Product:** FastAPI service, SQLite persistence, review UI, Docker

All four phases are complete: a core pipeline, an eval harness that measures it, resilience layers that detect, retry and route bad answers to a human, and an HTTP service with a review console, persistence and a one-command Docker setup around it.

### Known limitations

- **Priority can follow the customer's tone instead of the rules.** In manual tests, *"chegou quebrado... URGENTE"* was rated `urgent` although the rules say a damaged item is `high`. The JSON is valid, so no unit test can catch it. The eval harness measures it, the [business rules](docs/evals/business-rules-v1.md) flag it (69% of priority errors caught at 100% precision), and [retry](docs/evals/retry-v1.md) feeds the error back and fixes most of them automatically. Whatever still fails is routed to the [human-review queue](docs/evals/review-v1.md).
- **A rule can be satisfied the wrong way.** The checks catch what they encode, not every error. A consistency rule (for example, `out_of_scope` must request nothing) can be resolved by the model correcting either side, and retry sometimes picks the wrong one, turning a caught error into a silently accepted one. This ceiling of rule-based reliability is [measured and documented](docs/evals/review-v1.md); closing it is a job for a future prompt or taxonomy revision.

## Tech stack

Python · Pydantic v2 · pydantic-settings · OpenAI API (Structured Outputs) · FastAPI · Uvicorn · pytest · Ruff · GitHub Actions
