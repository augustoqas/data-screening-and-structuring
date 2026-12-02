# Architecture

This document explains how the triage pipeline is built and why. For the meaning of each output value see the [taxonomy](taxonomy.md); for the reasoning behind individual decisions see the [architecture decision records](adr/README.md).

## Goals

1. **Turn free text into data a normal system can use.** The output is a fixed set of fields with controlled values, not prose.
2. **Never let a bad answer through silently.** Every model output is validated; anything that fails is reported as a failure with enough context to debug it.
3. **Make quality measurable.** Prompts and models are versioned and every outcome records what produced it, so changes can be evaluated instead of guessed (phase 2).
4. **Keep the LLM replaceable.** The pipeline depends on a small interface, so tests run offline and the provider can change.

## Components

```mermaid
flowchart LR
    CLI["cli.py<br/>triage command"] --> P["pipeline.py<br/>TriagePipeline"]
    CFG["config.py<br/>Settings (.env)"] --> CLI

    P --> PR["prompts/<br/>v1.md + build_messages()"]
    P --> S["schemas.py<br/>TriageResult / TriageOutcome"]
    P --> G["grounding.py<br/>entity grounding"]
    P --> R["rules.py<br/>business-rule engine"]
    P --> I{{"llm.py<br/>LLMClient protocol"}}

    I -. implemented by .-> OC["OpenAIClient"]
    I -. implemented by .-> FC["FakeLLMClient<br/>(tests only)"]
    OC --> API[("OpenAI API<br/>Structured Outputs")]
```

| Module | Responsibility | Depends on |
|---|---|---|
| [`schemas.py`](../src/triage/schemas.py) | The data contract: enums, `TriageResult` with validators, `TriageOutcome`, and conversion to an OpenAI strict JSON schema | Pydantic |
| [`prompts/`](../src/triage/prompts/__init__.py) | Versioned system prompts and injection-safe construction of the chat messages | Nothing |
| [`llm.py`](../src/triage/llm.py) | `LLMClient` protocol, `LLMResponse`, `LLMError`, and the OpenAI implementation | OpenAI SDK (the only module that imports it) |
| [`grounding.py`](../src/triage/grounding.py) | Checks each extracted order id and amount appears in the message, returning `Violation`s | schemas |
| [`rules.py`](../src/triage/rules.py) | Business-rule engine: policy checks over a validated result, returning `Violation`s | schemas |
| [`pipeline.py`](../src/triage/pipeline.py) | Orchestration: guard input, build prompt, call the client, validate, ground, check rules, retry on failure, return an outcome | schemas, prompts, grounding, rules, the `LLMClient` protocol |
| [`config.py`](../src/triage/config.py) | Settings from environment variables and `.env`, validated at startup | pydantic-settings |
| [`cli.py`](../src/triage/cli.py) | Command-line entry point; the only place that wires settings, client and pipeline together | everything above |

Dependencies point one way: `cli` knows about everything, `pipeline` knows the protocol but not OpenAI, `grounding` and `rules` know only `schemas`, and `schemas` and `prompts` know about nothing else in the project.

## Request flow

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as cli.py
    participant P as TriagePipeline
    participant C as OpenAIClient
    participant API as OpenAI API
    participant V as TriageResult (Pydantic)

    U->>CLI: triage "mensagem do cliente"
    CLI->>P: run(message)
    P->>P: reject blank or oversized input
    P->>P: build_messages(prompt v1, message)
    P->>C: complete(messages, strict JSON schema)
    C->>API: chat.completions.create(response_format=json_schema, strict)
    API-->>C: JSON text + token usage
    C-->>P: LLMResponse(content, model, tokens, latency)
    loop up to max_attempts
        P->>C: complete(messages, strict JSON schema)
        C->>API: chat.completions.create(response_format=json_schema, strict)
        API-->>C: JSON text + token usage
        C-->>P: LLMResponse(content, model, tokens, latency)
        P->>V: model_validate_json(content)
        alt parsed and no violations
            V-->>P: clean TriageResult
            Note over P: stop: this answer is accepted
        else parse error or grounding/rule violation
            Note over P: feed the errors back and ask again (if attempts remain)
        end
    end
    CLI-->>U: outcome (best attempt, summed cost) as JSON + exit code
```

The loop runs once when `max_attempts` is 1 (retry disabled). A provider error (`LLMError`) breaks out immediately: there is no answer to correct, and the SDK already retried transient failures. The best attempt seen is returned, and every attempt is kept on the outcome. The outcome's `status` is then the routing decision: `success` (clean, auto-accepted), `needs_review` (parsed but still flagged, sent to a human), or `failed` (no usable result). The CLI maps these to exit codes 0, 3 and 1.

## The data contract

`TriageResult` is defined once and used twice:

1. **As instructions.** It is converted into a JSON schema and sent to the model with Structured Outputs in strict mode, so the API constrains generation to that shape. Field descriptions travel inside the schema and act as per-field instructions (for example, the priority rules live in the `priority` description).
2. **As a validator.** The model's answer is parsed with the same model. Validators normalise harmless variation (`" #48213 "` becomes `"48213"`) and reject outputs that are well-formed but unusable (an empty summary, a negative amount, an unknown key).

Every field is required. "Nothing found" is expressed explicitly (an empty list, `none`, `out_of_scope`), so a missing key always means the model failed.

Strict mode accepts only part of JSON Schema, so `to_openai_json_schema()` closes every object, marks every property as required, inlines `$ref`s and drops defaults. A test walks the whole generated schema to enforce this. See [ADR 0001](adr/0001-single-schema-for-prompt-and-validation.md).

## Error handling

| Situation | Where it is detected | Result |
|---|---|---|
| Blank or oversized message (over 5,000 characters) | `TriagePipeline.run` | `ValueError`: a caller bug, not a runtime condition |
| Unknown prompt version | `load_prompt` | `FileNotFoundError` at pipeline creation |
| Network error, timeout, rate limit, 5xx | OpenAI SDK, then `OpenAIClient` | SDK retries transient errors (2 retries, exponential backoff); if they persist, `LLMError` becomes a `failed` outcome |
| Model refusal or truncated output | `OpenAIClient` | `LLMError`, then a `failed` outcome |
| Invalid JSON, schema violation, validator rejection | `TriageResult` validation | `failed` outcome with a one-line, field-specific error and the raw output |
| Missing or invalid configuration | `Settings`, `OpenAIClient`, `cli` | One-line error message, exit code 2 |

Runtime problems caused by the model or provider never raise: in a batch of thousands of messages, one bad answer must not stop the rest. Failed outcomes still record tokens and latency, because a failed call still costs money and time. See [ADR 0004](adr/0004-failures-as-outcomes.md).

The validation error format (`priority: Input should be 'low', 'medium', 'high' or 'urgent'`) is deliberately short: in phase 3 it is sent back to the model on retry, telling it exactly what to fix.

## Grounding

The extracted `order_ids` and `amounts_brl` are the fields a downstream system acts on literally, so an invented value there is the worst failure the pipeline can produce, and schema validation cannot catch it (`"99999"` is a valid order id). [`grounding.py`](../src/triage/grounding.py) checks every extracted order id and amount against the original message, allowing for the schema's normalisation and Brazilian money formatting (`"R$ 1.299,90"` is the amount `1299.9`). `products` are not grounded, because the taxonomy asks for a paraphrased short name that need not appear verbatim.

An ungrounded value becomes an `error` violation on `rule_violations`; it is flagged, not silently removed, so a fabrication is visible evidence. On the v1 baseline the model invents nothing (0% ungrounded over 123 extracted entities), and an adversarial test that injects a fake id and amount into every output confirms the check catches 100% of them. See the [measured impact](evals/grounding-v1.md).

## Business-rule validation

Schema validation proves the output has the right shape; it cannot prove the output is coherent with the triage policy. `out_of_scope` with priority `urgent`, or a damaged item rated `urgent` instead of `high`, is valid JSON and a wrong record. [`rules.py`](../src/triage/rules.py) adds a second layer: a set of small rules, each citing a line of the [taxonomy](taxonomy.md), that read a validated `TriageResult` and return a list of `Violation`s.

A violation does not fail the outcome. The data is schema-valid and usable, so the pipeline keeps `status=success` and records the violations in `rule_violations` for a human to confirm. Severities separate the two cases: an `error` contradicts the taxonomy and is wrong as it stands (`out_of_scope` is defined as `low`), while a `warning` is likely miscalibrated but has rare legitimate exceptions (a legal threat can make anything `urgent`).

Every rule was checked to fire on no correct label and no correct model output: on the v1 baseline the engine flags only genuinely wrong outputs (100% precision) and catches 69% of the model's priority errors for no API cost. The [measured impact](evals/business-rules-v1.md) is documented, and later phase-3 steps act on the violations: retry with error feedback, then the human-review queue.

## Retry with error feedback

The grounding and business-rule checks produce short, specific error messages for a reason: they are written to be read by the model, not only by a human. When an answer fails to parse or breaks one of those checks, and attempts remain, the pipeline appends the model's own answer and a follow-up message listing exactly what was wrong, then calls the model again. `max_attempts` (from `TRIAGE_MAX_ATTEMPTS`, default 2) bounds the loop; a clean answer or a provider error stops it early.

The pipeline keeps the best attempt (a parsed answer beats an unparsed one; among parsed, fewer violations wins) and records every attempt on the outcome, with cost and latency summed across them, so a retry is never hidden. Because retry only ever acts on an already-flagged answer, it cannot make a clean answer worse: on the v1 golden set it fixed 54% of the answers it touched and broke none, for about 14% more cost per request and no real change in cost per correct answer. See the [measured impact](evals/retry-v1.md).

## Human-review queue

The final routing decision runs on the chosen attempt. A parsed, violation-free answer is `success` and auto-accepted. An answer that parsed but still carries a grounding or business-rule violation after every retry is `needs_review`: the result is attached (a usable draft) along with a `review_reason`, but it is not trusted until a human confirms it. An answer that never parsed is `failed`. Only `success` is auto-accepted, so nothing invalid reaches the database.

The eval metrics gain a `review_rate`, and `needs_review` counts as structurally valid and is still graded for accuracy, so sending a draft to a human never hides whether the model was right. With retry off, the queue sends only genuinely wrong answers to people (100% precision on the v1 set) and raises auto-accepted accuracy from 76% to 85%; with retry on, retry resolves most violations first, so the queue becomes the safety net for what retry cannot repair. The [trade-off](evals/review-v1.md), including the case where a rule is satisfied the wrong way, is measured and documented.

## Security

- **Secrets.** The API key is read from the environment or a git-ignored `.env` file and stored as a `SecretStr`, so it is masked if settings are printed or logged. This protects against accidental exposure in logs only: the key is still in process memory, as it must be to call the API. GitHub secret scanning with push protection is enabled on the repository.
- **Prompt injection.** Customer text is sent inside `<customer_message>` tags, and the system prompt says everything inside them is data. Any closing tag inside the customer text is stripped first, so a message cannot close the data block early and append text that looks like instructions. This is one layer of defence, not a guarantee; the golden set (phase 2) includes injection attempts to measure real behaviour.
- **Least privilege in CI.** The workflow token can only read the repository, and tests need no secrets.

## Testing strategy

| Technique | Used for | Why |
|---|---|---|
| **Fake client** (`FakeLLMClient`) | Pipeline and CLI tests | Implements the `LLMClient` protocol with scripted outputs or errors. Every failure path runs deterministically, offline and for free. |
| **SDK stub** | `OpenAIClient` tests | Replaces only the SDK call and returns real `ChatCompletion` objects, checking both the request we send and how we read the response. |
| **Plain unit tests** | Schemas, prompts, settings | Pure functions and models, no doubles needed. |

CI runs `ruff` and `pytest` on Python 3.11, 3.12 and 3.13 for every pull request, and `main` only accepts merges with passing checks.

Unit tests check that the **code** is correct. They cannot tell whether the **model** classifies messages well; that is the job of the eval harness in phase 2, which runs a labelled golden set against the real API.

## HTTP API (phase 4)

The same pipeline is exposed over HTTP with FastAPI ([`src/triage/api/`](../src/triage/api/)). Three layers keep the HTTP concerns and the triage logic apart:

| Layer | Responsibility |
|---|---|
| [`app.py`](../src/triage/api/app.py) | Routes and HTTP wiring: request models, status codes, translating service errors into `404` / `409` / `422`, dependency injection |
| [`service.py`](../src/triage/api/service.py) | Application logic: triage a message, store it, and run the review workflow. Raises plain exceptions, not HTTP ones, so it stays framework-independent |
| [`store.py`](../src/triage/api/store.py) | The `MessageStore` protocol, the record type, and an in-memory implementation |
| [`sqlite_store.py`](../src/triage/api/sqlite_store.py) | A persistent `MessageStore` backed by SQLite (the default in the running server) |

Storage is a protocol with two implementations: an in-memory store (tests, demos) and a SQLite store (the running server). Moving from one to the other changed no route or service code; this is the `LLMClient` pattern again, depend on a small interface, not a concrete backend. The SQLite schema keeps one row per message, one row per model **attempt** (with its tokens and error as real columns, so cost and failures are a SQL query), and an append-only log of review decisions. A client may send an `Idempotency-Key`; a repeat with the same key returns the stored record instead of calling the model again.

The service turns each pipeline outcome into a stored record and sets its review state: a clean `success` is `auto_approved`, while `needs_review` and `failed` go to a `pending` queue. The review endpoints (`GET /review/pending`, `POST /review/{id}/approve`, `POST /review/{id}/correct`) are where the phase-3 routing becomes an actual human workflow, and a correction is validated as a `TriageResult`, by the same model that validated the model's own answer.

Dependency injection builds the real OpenAI-backed service lazily on first use, so the app starts, `/health` responds and `/docs` renders with no API key; triaging then returns `503` until a key is set. Tests inject a service backed by a fake client and the in-memory store, so every route runs end to end without the network. A provider error does not crash a request: it becomes a `failed` record in the queue, the same guarantee the pipeline gives a batch.

The **review console** at `/` ([`static/review.html`](../src/triage/api/static/review.html)) is a single self-contained page (no build step, no framework) served by the same app. It lists the pending queue, shows each flagged item with its reason side by side with the original message, and lets a reviewer approve a draft or edit the fields and save a correction, by calling the same `/review` endpoints. A reviewer can clear the queue end to end without touching the database directly.

## Where this is going

Phases 1 to 3 are built and described above. The diagram shows the end state; only the persistence and service layer (phase 4) is still ahead.

```mermaid
flowchart LR
    M[Message] --> PB[Prompt builder]
    PB --> L[LLM]
    L --> V{Validation<br/>schema + grounding + rules}
    V -- clean --> DB[(SQLite)]
    V -- flagged, attempts left --> R[Retry with error feedback]
    R --> L
    V -- flagged, attempts out --> Q[Human review queue]
    Q --> DB
    E[Eval harness] -. measures .-> PB
    E -. measures .-> L
    E -. measures .-> V
    DB --> API[FastAPI + review UI]
```

| Phase | Adds | Status |
|---|---|---|
| 1 - Core | Schema, client, prompts, pipeline, CLI, CI | built |
| 2 - Eval harness | Golden set, runner comparing configurations, accuracy / latency / cost metrics, comparative report | built |
| 3 - Resilience | Business rules, grounding of extracted entities, retry with error feedback, human review queue | built |
| 4 - Product | FastAPI service, SQLite persistence, review UI, Docker | next |
