# Feature reference

Concise map of the post-M5 audit fixes and feature integrations. `docs/spec.md` is normative; this page is a quick orientation. All controls are deterministic host code and opt-in unless noted.

## Routing and caching

- **Rules → semantic prototypes → small model.** `Router` runs deterministic rules first (including `refund_dispute`), then `SemanticRouter` (`HashEmbedder`, default threshold 0.32, margin 0.02) when `RAS_SEMANTIC_ROUTING=true`, then the router-tier model with its own client (`Router` never consumes agent script turns). Semantic hits set `method="semantic"`, `rule_id="prototype:<id>"`; ambiguous goals fall through. Every branch emits `route_decided`.
- **Semantic cache.** `RequestService` checks the cache before routing, scoped to `(actor_id, tenant_id, policy_version)`, similarity `RAS_SEMANTIC_CACHE_THRESHOLD` (0.85), TTL `RAS_SEMANTIC_CACHE_TTL_SECONDS` (300), LRU `RAS_SEMANTIC_CACHE_MAX_ENTRIES` (128). Only completed `direct_answer`/`fixed_workflow` outputs that passed output guardrails are stored. `RAS_SEMANTIC_CACHE_DB` selects persistent SQLite; otherwise in-memory. Metric: `ras_semantic_cache_total{result}`; log: `semantic_cache`.

## Budgets

- Per-actor, per-tenant (`RAS_TENANT_ID`), and global UTC daily/monthly limits for cost, tokens, and requests (`RAS_BUDGET_*`, all empty by default). `BudgetManager` uses `SQLiteBudgetLedger` in `RAS_DB_PATH` (`budget_usage` table) or `InMemoryBudgetLedger` in tests.
- Preflight runs before guardrails/routing/cache; a failed check returns `StopReason.budget_exceeded` with detail `budget_exceeded code=<code> remaining=<json>` and no model call. Completed handling records cost/tokens/request. Exact limits are allowed.
- CLI: `ras budget [--actor] [--tenant] [--json]`. Metric: `ras_budget_decisions_total{decision,code}`; log: `budget_decision`.

## Authentication and principals

- `ras_runtime/auth.py`: HMAC-SHA256 signed tokens (`base64url(payload).signature`), roles `customer`/`approver`/`service`/`admin`, scopes, expiry, typed `AuthError` codes; `issue_token`, `issue_scoped_credential_token`, `verify_token`, `verify_bearer_header`, `hash_api_key`, `require_distinct_approver`.
- CLI: `ras auth issue-token --subject --role --scopes --ttl`; `ras run`/`resume` accept `--auth-token` and `--approver-token`. When `RAS_AUTH_REQUIRED=true`, `RAS_AUTH_SECRET` is required and the token subject must match `--actor`; `--approver-token` must be `approver`/`admin` and distinct from the actor. Default auth is off for the scripted demo.
- Commerce: `create_app(api_key=...)` protects all endpoints except `/health` (`Authorization: Bearer` or `X-API-Key`); `HTTPCommerceClient(api_key=...)` / `RAS_COMMERCE_API_KEY` sends Bearer.
- Scoped credentials remain issued per route/task (`orders:read`, `payments:read`, plus `refunds:write` only for `agent` + `refund_dispute`) and appear in `run_started.scoped_credentials` / `tool_executed.credential`.

## Guardrails and DLP

- **DLP** (`RAS_DLP_ENABLED`): `DLPPolicy` detects `email`, `phone`, `credit_card` (Luhn), `ssn`, `api_key`, `bearer_token`, `aws_key`, `credential`, `generic_secret`, custom patterns, allowlists, disabled categories; redacts with `[REDACTED]` via `redact_text`/`redact_value`. Applies to input, tool output, output, traces, and logs.
- **Guardrails** (`RAS_GUARDRAILS_ENABLED`): `GuardrailPipeline` checks `input`, `tool_output`, and `output`: prompt-injection rules (weighted threshold 2, normalization/base64 variants), blocked topics/hooks, banned phrases, required citations, max lengths (4000 input / 8000 output), and DLP. Results are `allow|block|redact` with `GuardrailResult`; blocked markers `[BLOCKED]`.
- Service input blocks stop with `StopReason.guardrail_blocked`; loop tool-output blocks become `guardrail_blocked` tool errors; finish output blocks stop with `StopReason.error` and a safe fallback. Trace events: `guardrail_decided`, `dlp_redacted`; metrics: `ras_guardrail_actions_total`, `ras_dlp_redactions_total`, `ras_dlp_redactions_by_category_total`; logs: `guardrail_decision`, `dlp_redacted`.

## Observability

- `MetricsRegistry` counters/gauges/histograms with Prometheus text; runtime instruments for requests, routes, steps/tokens/cost/latency, gate, approvals, tools, stops, guardrails/DLP, semantic cache, and budget decisions.
- `SpanRecorder` produces OpenTelemetry-shaped spans (`request`, `run`, `turn`, `gate`, `tool`) with `trace_id` = Run id and JSONL export.
- Structured JSON logs via `configure_json_logging`/`log_event` with request context, controlled by `RAS_LOG_JSON` and `RAS_LOG_LEVEL`.
- CLI: `ras metrics [--trace | --trace-dir] [--format prometheus|json]` summarizes trace JSONL; `ras health [--json] [--check-commerce]` reports `ok|degraded|unhealthy` and exits non-zero when not ok. `RAS_METRICS_ENABLED=false` by default; `RequestService`/`AgentLoop` accept `metrics`, `span_recorder`, `guardrails`, `dlp_policy` explicitly.

## Audit fixes already reflected

- Live/replay clients: separate router/loop clients, `tool_calls`/`tool_call_id` round-trip, `max_proposals` truncation, honest `--live` evals that never gate CI, opt-in recording/replay.
- Evals: `store_factory` test doubles, shared `CountingModelClient`, scripted `after_fault`/`profile` directives, explicit `approved`/`denied`/`expired`/`forged` decisions, explicit grader threshold argument, per-run approval scoping, `first_divergent_step` heuristic flag, TraceWriter validation/logging, `context_built` actual payload, `MAX_RECENT_TURNS`.
- Runtime: trusted payment facts from commerce observations, scoped credentials, schema validation for every tool, full-refund-only gate, `ras_tools` catalog/executors, `stuck_loop` retry exemption, `loop.py`/`resume.py`/`tracing.py` split, loud SQLite errors, truncation counts, single nudge, route_decided for all branches, actor/approver role store, `--human-answer`, `ras resume --all`, friendly demo labels and `--commerce-port`, wall clock from `started_at` across resume, per-actor 60s write rate limit spanning Runs, `cache_read_tokens` persistence/summing, MCP shipping wired through CLI/demo/eval with minimal child env, centralized env defaults `/data/*`, `test_gate_table.py`, `conftest.py`, README/spec sync.
