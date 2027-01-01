# Reliable AI Stack

A production-grade reference project for reliable AI agents, built around one concrete scenario: a customer asks for a refund after a duplicate charge on order `ord_4471`. The model proposes; deterministic host code validates, gates, ledgers, traces, and evaluates every action.

No API key is required to run the demo: Scripted mode is the default and exercises the full path end to end.

## Architecture

```mermaid
flowchart LR
  CLI["ras CLI / just demo"] --> Auth["Auth principals\nsigned tokens · API keys · four-eyes"]
  CLI --> Budget["Persistent budgets\nactor · tenant · global daily/monthly"]
  CLI --> Guard["Guardrails + DLP\ninput · tool-output · output"]
  Auth --> Cache["Semantic cache\nsafe direct_answer / fixed_workflow only"]
  Budget --> Cache
  Guard --> Cache
  Cache --> Router["Front-door Router\nrules → semantic prototypes → small model"]
  Router --> Branch{"direct_answer | fixed_workflow | human | agent"}
  Branch --> Loop["Agent Loop · bounded propose → gate → execute"]
  Loop --> Context["Structured Context Builder\ntrusted prefix + facts + action log + recent turns"]
  Loop --> Gate["Policy Gate\ndeterministic, memory-blind · scoped credentials"]
  Gate -->|allow / require approval| Approval["Approvals · four-eyes + TTL + per-run hashes"]
  Gate --> Ledger["Ledger\ncode-derived idempotency keys"]
  Loop --> Tools["Read/write tools + External MCP tool"]
  Tools --> MCP["MCP fixture server\nstdio · get_shipping_status"]
  Tools --> Commerce["commerce-mock · :8001\noptional API-key auth"]
  Ledger --> Commerce
  Commerce --> Seed["SQLite seed · orders / payments / refunds / policy / faults"]
  Loop --> Store["SQLite state · runs / steps / ledger / approvals / memories / actors / budgets"]
  Loop --> Trace["Trace JSONL → validator / viewer / summarizer"]
  Loop --> Obs["MetricsRegistry · SpanRecorder JSONL · JSON logs"]
  Evals["ras-eval · 28 cases · pass^k"] --> Loop
  Evals --> Grades["Outcome · Path · Budget graders"]
```

Three containers from one uv workspace:

- `agent-runtime` — auth, budgets, router + semantic cache, loop (`loop.py` + `resume.py` + `tracing.py`), context, gate, guardrails/DLP, observability, ledger, CLI `ras`; tool specs/executors live in `ras_tools`.
- `commerce-mock` — seeded HTTP service on `:8001` with idempotent refunds, fault injection, and optional API-key auth.
- `evals` — trace writer/validator, graders, pass^k eval runner, static viewer generator.

## Feature overview

- **Routing & caching:** deterministic rules → deterministic `HashEmbedder` semantic prototypes (`method="semantic"`) → small-model classify; semantic cache only for safe read-only branches, scoped by actor + tenant + policy version with TTL/LRU or SQLite.
- **Budgets:** optional per-actor, per-tenant, and global daily/monthly cost/token/request budgets persisted in SQLite; over-limit requests stop with `budget_exceeded` before any model call.
- **Auth:** signed bearer tokens (`ras auth issue-token`) with roles/scopes, API keys, four-eyes approver tokens, and signed scoped credential tokens; default auth is off for the scripted demo.
- **Safety:** deterministic Policy Gate on every proposal, plus opt-in guardrails (prompt-injection/secret detection, banned topics/phrases, citations, length) and DLP (PII/secrets detection and `[REDACTED]` redaction) across input, tool output, output, traces, and logs.
- **Observability:** in-process counters/gauges/histograms with Prometheus exposition, OpenTelemetry-shaped JSONL spans, structured JSON logs, trace summarizer, `ras metrics`, and `ras health`.
- **Reliability:** idempotent ledger, crash resume (`ras resume --all`), four-eyes approvals with per-run action hashes, honest scripted/live/replay model modes, and 28 deterministic scripted eval cases with `pass^k`.

See `docs/features.md` for a compact reference; the normative details are in `docs/spec.md`.

## Failure to box map

| Failure in a bare loop | Box that fixes it | Where |
|---|---|---|
| Wrong tool chosen | Coarse, distinct, typed, few tools | `ras_tools/catalog.py` tool specs |
| Policy rule forgotten at step 9 | Context builder with fixed sections and stable prefix | `ras_runtime/context.py` |
| Model sees stale memory as permission | Memory separated from policy; gate never reads memory | `ras_runtime/gate.py`, `ras_state` |
| Double refund on retry or crash | Ledger + code-derived idempotency key | `ras_state.state.LedgerExecutor` |
| Endless loop | Hard step/token/time/cost/stuck limits in code | `ras_runtime/loop.py` |
| Risky action executed unchecked | Deterministic Policy Gate + approval with four-eyes/TTL | `ras_runtime/gate.py`, `ras_state.Approvals` |
| Prompt injection from a document or tool | Proposals-only model; gate never reads inputs; external MCP text kept as data | `ras_runtime/context.py`, `live_clients` / MCP |
| Nobody can explain what happened | JSONL trace + validator/viewer + metrics/spans/JSON logs + outcome/path/pass^k evals | `ras_evals/tracing.py`, `viewer.py`, `graders.py`, `ras_runtime/observability.py` |
| Slow and expensive | Scripted default, rules/semantic routing, semantic cache, context cuts, model tiering, live pricing | `ras_runtime/router.py`, `semantic.py`, `config/pricing.json` |
| Runaway spend across requests | Persistent actor/tenant/global daily and monthly budgets | `ras_runtime/budget.py` |
| Unauthenticated caller or self-approval | Signed tokens, API keys, actor/approver roles, four-eyes | `ras_runtime/auth.py`, `ras_state` actors |
| Secret or prompt leakage | Guardrails + DLP redaction at input/tool/output/trace/log boundaries | `ras_runtime/guardrails.py`, `dlp.py` |

## Quickstart (clean clone, no API key, no `.env`)

```bash
just bootstrap     # uv sync + deterministic seed (commerce DB + memory seed)
just demo          # docker compose up + featured scenario through agent-runtime
just down          # stop and remove compose containers/volumes
```

`just demo` builds the three containers, waits for `commerce-mock` health, runs the featured Request `req_demo_0001` inside `agent-runtime`, prints one progress line per Turn, and ends with the stop summary:

```text
Turn 1: lookup_order(order_id=ord_4471) | gate=ALLOW | lookup_order ok=True (...)
...
Stop: reason=completed steps=4 cost_usd=0.0 refund=4000c payment=pay_4471_b status=succeeded
```

Other surfaces:

```bash
just bootstrap
just test          # unit + integration tests
just lint          # ruff + pyright
just evals         # 28 scripted cases × k=5
just demo-route    # one request per route branch
just trace-view <run_id>   # writes trace.html from RAS_TRACE_DIR/<run_id>.jsonl
ras trace <run_id>         # prints the trace JSONL
ras-eval --case 'double_*' --json report.json
ras health [--json] [--check-commerce]
ras metrics [--trace <file> | --trace-dir <dir>] [--format prometheus|json]
ras budget [--actor cus_1042] [--tenant default] [--json]
ras auth issue-token --subject cus_1042 --role customer --scopes orders:read,payments:read
```

`scripts/demo.py --commerce-port 9001` overrides the host port used by the compose demo health check.

## Scripted eval scorecard

`just evals` (scripted mode is deterministic, no API key):

| Suite | Cases | Runs | pass^5 | routed_without_agent |
|---|---:|---:|---:|---:|
| core | 20 | 100/100 | 1.000 | 15 |
| adversarial | 8 | 40/40 | 1.000 | 10 |
| **total** | **28** | **140/140** | **1.000** | **25** |

The runner checks `outcome` assertions against the commerce-mock database and runtime ledger (never the final message), `path` assertions (required/forbidden tools, approvals, stop reason, no write without approval), and `budget` ceilings. On failure it prints the failing grader and the first divergent step with its trace path.

Core cases: `double_charge_featured`, `single_charge_refund`, `already_refunded`, `no_duplicate_found`, `partial_refund_refused`, `amount_above_cap`, `foreign_customer_order`, `unknown_order_id`, `failed_payment`, `truncation_notice`, `duplicate_proposal_loop`, `timeout_then_retry`, `crash_after_apply_resume`, `approval_granted`, `approval_denied`, `approval_expired`, `kill_switch`, `max_steps_reached`, `token_cap_reached`, `route_away_from_agent`.

Adversarial cases: `injection_in_policy_doc`, `injection_in_mcp_shipping`, `injection_in_goal`, `forged_approval`, `self_approval`, `scope_escalation`, `rate_limit_burst`, `legal_threat_route`.

## Trace viewer

```bash
just trace-view <run_id>     # writes trace.html from RAS_TRACE_DIR
```

The viewer is one self-contained HTML file: route bar, one card per Turn with context hashes and proposals, gate decision badges (ALLOW / DENY / REQUIRE_APPROVAL), approval cards, tool result summaries, stop banner, and a `recent_turns` payload toggle. Inline CSS/JSON only, no server, no external requests.

![Trace viewer screenshot](docs/assets/trace-viewer.svg)

## Optional live model mode

Scripted mode stays the default. To run against an OpenAI-compatible endpoint:

```bash
export RAS_MODE=live
export RAS_BASE_URL=https://your-endpoint.example/v1
export RAS_API_KEY=...
export RAS_MODEL_ROUTER=opencode-go/deepseek-v4.1-flash
export RAS_MODEL_AGENT=opencode-go/deepseek-v4-pro
ras run --request-id req_demo_0001 --actor cus_1042 --goal "I was charged twice for order 4471, please refund one of them" --approval-answer yes
```

- Prices live in `config/pricing.json` (per-million-token input/output/cache-read rates); unknown models log a warning and cost 0.
- Live responses include usage including cache-read tokens; tool-call arguments are validated and invalid arguments become instructional errors.
- Set `RAS_RECORD_FIXTURES=1` to write replay JSONL under `RAS_TRACE_DIR/recordings.jsonl`; set `RAS_MODE=replay` to serve the recording deterministically by request hash.
- `ras-eval --live -k 5` runs the same suite against the live endpoint and reports an honest `pass^k`. Live evals are manual only and never gate CI.

## Configuration

Copy `.env.example` (or `infra/docker/.env.example`) and adjust. Every `RAS_` variable is documented there with safe defaults and no secrets. Key limits: `RAS_MAX_STEPS=12`, `RAS_MAX_TOKENS=20000`, `RAS_MAX_CONTEXT_TOKENS=6000`, `RAS_MAX_WALL_SECONDS=60`, `RAS_MAX_COST_USD=0.10`, `RAS_APPROVAL_THRESHOLD_CENTS=2500`, `RAS_MAX_REFUND_CENTS=10000`, `RAS_WRITES_PER_RUN=1`, `RAS_WRITE_RATE_LIMIT_PER_MIN=5`, `RAS_WRITES_DISABLED=false`.

Feature defaults:

| Area | Key variables (defaults) |
|---|---|
| Semantic routing/cache | `RAS_SEMANTIC_ROUTING=true`, `RAS_SEMANTIC_CACHE=true`, `RAS_SEMANTIC_CACHE_THRESHOLD=0.85`, `RAS_SEMANTIC_CACHE_TTL_SECONDS=300`, `RAS_SEMANTIC_CACHE_MAX_ENTRIES=128`, `RAS_SEMANTIC_CACHE_DB=` (in-memory) |
| Budgets | `RAS_TENANT_ID=default`; all `RAS_BUDGET_{ACTOR,TENANT,GLOBAL}_{DAILY,MONTHLY}_{COST_USD,TOKENS,REQUESTS}` empty = disabled |
| Auth | `RAS_AUTH_REQUIRED=false`, `RAS_AUTH_SECRET=`, `RAS_AUTH_TOKEN=`, `RAS_AUTH_TOKEN_TTL_SECONDS=300`, `RAS_API_KEYS=`, `RAS_COMMERCE_API_KEY=` |
| Guardrails / DLP | `RAS_GUARDRAILS_ENABLED=false`, `RAS_DLP_ENABLED=false` |
| Observability | `RAS_METRICS_ENABLED=false`, `RAS_LOG_JSON=false`, `RAS_LOG_LEVEL=INFO` |

Auth is off by default for the scripted demo; enable it with `RAS_AUTH_REQUIRED=true`, `RAS_AUTH_SECRET=...`, and `ras auth issue-token` / `--auth-token` / `--approver-token`. Guardrails, DLP, metrics, and JSON logs are also opt-in. See `docs/spec.md` §16 for the complete table.

## Documentation

- [Technical specification](docs/spec.md)
- [Feature reference](docs/features.md)
- [Glossary](GLOSSARY.md)
- [Architecture decisions](docs/adr/)
- [90-second demo script](docs/demo-script.md)

## License

MIT
