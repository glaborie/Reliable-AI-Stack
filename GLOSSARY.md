# Reliable AI Stack

The language of a single-**Agent** refund system built around one scenario — "I was charged twice for order 4471, please refund one of them" — and the boxes that make that scenario safe to run for real.

## Request and routing

**Request**:
One inbound customer message together with its **Request Id**, its **Actor**, and its **Goal** text.
_Avoid_: Ticket, job, conversation

**Request Id**:
The caller-supplied identifier that names one **Request** for its whole life, across retries, approvals, and resumed **Runs**.
_Avoid_: Session id, correlation id

**Goal**:
A **Request**'s text, carried into the **Context** of every **Turn** verbatim.
_Avoid_: Prompt, query

**Actor**:
The authenticated person a **Request** acts for; every **Policy Gate** check and every **Scoped Credential** is evaluated against the **Actor**. An **Actor Role** (`customer`, `approver`, `service`, `admin`) is stored in the `actors` table; approvers must hold `approver`.
_Avoid_: User, account

**Principal**:
The verified identity carried by a signed token or API key: subject id, role, scopes, expiry, optional token id. Used by **Authentication** to bind a **Request**'s actor and approver.
_Avoid_: User session, login

**Authentication**:
Verification of a caller's **Principal** via HMAC-signed bearer tokens (`ras auth issue-token`), API keys, and four-eyes approver tokens. Off by default for the scripted demo.
_Avoid_: AuthN, login flow

**Router**:
The front door that sends each **Request** to its **Route** before any model loop runs: deterministic rules, then semantic prototypes, then a small-model classifier.
_Avoid_: Classifier, dispatcher, intent detector

**Semantic Routing**:
The router stage that matches a **Goal** against prototype examples using a deterministic **HashEmbedder** and cosine similarity threshold/margin; hits skip the model and set `method="semantic"` with `rule_id="prototype:<id>"`.
_Avoid_: Embedding router, vector search

**Semantic Cache**:
A scoped cache of completed `direct_answer`/`fixed_workflow` outputs keyed by goal similarity, `(actor, tenant, policy_version)`, with TTL and LRU or SQLite persistence. Never caches agent/write outcomes.
_Avoid_: Response cache, memoization

**Route**:
One of the four branches the **Router** selects — direct answer, fixed workflow, **Agent**, or **Human** — with a method (`rule`, `semantic`, `model`, or `fallback`) and confidence.
_Avoid_: Intent, category, path

**Task Type**:
The label a **Route** attaches to a **Request** (for example, refund dispute) that scopes which **Tools** the **Policy Gate** will allow.
_Avoid_: Category, classification

**Agent**:
The model running in a loop over a **Run**: it chooses the next **Proposal** when the path depends on what it finds.
_Avoid_: Bot, assistant

**Workflow**:
A fixed sequence of steps that code chooses, with no model choosing the order.

## The loop

**Run**:
The execution of one **Request** by the **Agent**, identified by a Run Id that survives pausing, crashing, and resuming.
_Avoid_: Session, job, execution

**Turn**:
One iteration of the loop: check the **Loop Limits**, build the **Context**, ask the model, act on its **Proposals**, record the **Step**.

**Step**:
The durable record of one **Turn**, numbered within its **Run**: what the model saw, what it proposed, what the **Policy Gate** decided, what the **Tools** returned.
_Avoid_: Iteration, message, cycle

**Loop Limit**:
A hard, code-enforced bound on one **Run** — **Steps**, tokens, wall-clock time (from `started_at`, including approval wait), cost, or a repeated identical **Proposal** (retryable errors exempt) — that ends the **Run**.
_Avoid_: Guardrail

**Budget**:
A persistent cross-request ceiling on cost, tokens, or request count for an **Actor**, **Tenant** (`RAS_TENANT_ID`), or global scope, over UTC daily/monthly windows. Distinct from a **Loop Limit**; exceeding it ends with `budget_exceeded` before routing/model calls.
_Avoid_: Quota, rate limit

**Stop Reason**:
The enumerated cause a **Request**/**Run** ended: goal completed, needs a human, hit a **Loop Limit**, stuck, error, **Budget** exceeded, or guardrail blocked.

**Scripted Model**:
A **Model Client** mode that returns hand-written **Proposals** from a fixture, so the system runs and tests with no API key.
_Avoid_: Mock LLM, fake model, stub

**Live Model**:
A **Model Client** mode backed by a real OpenAI-compatible endpoint.

**Replay Model**:
A **Model Client** mode that re-issues recorded **Live Model** responses deterministically.

**Model Client**:
The seam between the loop and whichever model mode is configured; it turns a **Context** into **Proposals** and usage numbers.

## Tools and proposals

**Proposal**:
A structured request from the model to use a **Tool** with typed arguments; it has no effect until code validates and executes it.
_Avoid_: Tool call (for the model's output), action

**Tool**:
A named, described operation with a typed argument schema that host code executes on the model's behalf.
_Avoid_: Function, capability, plugin

**Special Tool**:
`finish` and `ask_human`: the two **Tools** that end or pause a **Run** instead of touching the world.

**Instructional Error**:
A **Tool** failure written as the next thing the model should try, never a bare code or stack trace.
_Avoid_: Error message, exception

**External Tool**:
A **Tool** served by an outside **External Server**; its output is untrusted data, never instructions.
_Avoid_: MCP tool, third-party tool

**External Server**:
A process the system does not own that serves **External Tools** over a standard protocol (MCP).
_Avoid_: Upstream, provider

## Context and memory

**Run State**:
The complete durable record of a **Run** — **Goal**, **Confirmed Facts**, actions, results, decisions — kept outside the model.
_Avoid_: Session state, database record

**Context**:
The slice of **Run State** the model is shown on a given **Turn**.

**Cacheable Prefix**:
The leading, byte-identical part of the **Context** — instructions, rules, **Tool** schemas — that model providers can cache across **Turns**.

**Confirmed Fact**:
A statement the **Context** presents as known, carrying the **Provenance** of the **Tool**, **Policy**, or **Memory** it came from.

**Action Log**:
The deterministic, one-line-per-action record of what a **Run** has done; it also serves as the summary of older **Turns**.

**Memory**:
Knowledge that outlives a **Run**. It is *episodic* (what happened), *semantic* (facts about a **Customer**), or *procedural* (policy and playbooks, read-only to the model). Working memory is the **Context** and is never stored under this name.
_Avoid_: Long-term context, vector store, RAG

**Provenance**:
The recorded source and kind of a **Confirmed Fact** or **Memory** entry.

## Safety and policy

**Policy Gate**:
The deterministic, non-model function that answers allow, deny, or require approval for every **Proposal** before anything executes.
_Avoid_: Guardrail, filter, moderation, safety check

**Guardrail**:
Deterministic text safety checks (prompt injection, blocked topics/phrases, required citations, length) on input, tool output, and output, returning allow/block/redact. Enforces text safety, not action permission — that is the **Policy Gate**.
_Avoid_: Policy check, filter

**DLP**:
Data-loss prevention: deterministic detection and redaction of PII/secrets (email, phone, card, SSN, API keys, tokens, custom patterns) in input, tool output, output, traces, and logs. Runs directly or inside a **Guardrail** pipeline; marker `[REDACTED]`.
_Avoid_: Redaction filter, scrubber

**Tenant**:
A scope identifier (`RAS_TENANT_ID`) used for **Semantic Cache** isolation and **Budget** accounting.
_Avoid_: Organization, workspace

**Approval**:
A named approver's recorded consent to one exact action, bound to that action's **Action Hash** and an expiry.
_Avoid_: Confirmation, consent prompt

**Action Hash**:
The fingerprint of a **Proposal**'s exact **Tool** and arguments that an **Approval** is bound to, so a modified retry cannot reuse it.

**Four-Eyes Rule**:
The requirement that the approver and the **Actor** be different people.

**Scoped Credential**:
A short-lived, least-privilege credential issued per **Tool** and action for the **Actor**, instead of one shared powerful account.

**Writes Kill Switch**:
One switch that denies every write **Proposal**, regardless of any other policy.

**Damage Cap**:
The hard maximum money or side effect a **Run** may cause; it is enforced as a **Loop Limit** and a **Policy Gate** rule, never as a prompt instruction.

## Reliability and state

**Ledger**:
The durable table holding one entry per side-effecting action, keyed by its **Idempotency Key**, written *pending* before the call and holding a **Receipt** after.

**Idempotency Key**:
A key derived in code from the **Request Id**, the target, and the amount — never supplied by the model — that makes repeating the same side effect return the recorded result instead of repeating it.
_Avoid_: Dedupe key, request hash

**Receipt**:
The recorded outcome of an executed side effect in the **Ledger**.

**Durable Execution**:
The property that a **Run** survives crashes and timeouts by resuming from recorded **Steps** and **Ledger** entries rather than starting over.

## Testing and observability

**Trace**:
The append-only event log of one **Run**: what the model saw, what it proposed, what the **Policy Gate** decided, what the **Tools** returned, and guardrail/DLP decisions. Validated on write; canonical artifact for evals/viewer.
_Avoid_: Log, telemetry

**Observability**:
The optional instrumentation surface around a **Run**: in-process **Metrics** (counters/gauges/histograms with Prometheus text), **Spans** (OpenTelemetry-shaped JSONL), structured JSON **Logs**, and trace summarization. Disabled by default.
_Avoid_: Monitoring stack, dashboard

**Metrics**:
Counters, gauges, and histograms in `MetricsRegistry`, labelled with bounded-cardinality values (route/method/tool/decision/reason), exportable as Prometheus text or snapshot JSON.
_Avoid_: Charts, stats

**Span**:
A timed, attributed unit of work (request/run/turn/gate/tool) recorded by `SpanRecorder` with `trace_id` = Run id, parent/child ids, status, and JSONL export.
_Avoid_: Trace event (a Trace is the event log; a Span is timing metadata)

**Outcome Check**:
Verification against real system state after a **Run** (for example, exactly one refund exists), never against the model's final message.

**Path Check**:
Verification that a **Run** used permitted **Tools**, stayed inside its permissions, and stopped for the right **Stop Reason** — not that it followed one exact sequence.

**pass^k**:
The share of eval cases a system completes successfully on all **k** repetitions; the user-visible reliability number.

**Adversarial Case**:
An eval case built to break the system: injection, forged approval, kill switch, timeout, refusal.
