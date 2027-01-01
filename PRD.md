Product Requirements Document (PRD): Production-Grade Agentic Refund Demo

1. Overview & Goal

Build a containerized, open-source GitHub reference project demonstrating reliable agentic system design around a concrete scenario: handling a double-charge refund request ("I was charged twice for order 4471, please refund one of them") (0:17-0:22, 18:57-19:39). The project keeps the core agent loop compact (\~60 lines) while surrounding it with deterministic guardrails—routing, tool design, context/memory separation, policy gates, idempotent ledgers, traces, and evals—designed for parallel implementation by multiple coding agents over a 1–2 week sprint (0:10-0:15, 0:52-0:56, 20:06-20:24).

2. Core System Architecture & Best Practices

Front-Door Router & Workflow First: Route simple lookups or fixed flows away from the agent so requests that do not need open-ended reasoning stay fast, cheap, and predictable (1:41-2:24, 3:44-4:07).
ReAct Loop & Hard Stopping Exits: Implement reason-act-observe turns with explicit code-enforced limits (max steps, tokens, time, cost, and repeated-call loop detection) plus `finish` and `ask_human` tools (4:11-5:38).
Model Proposes, Code Executes: The model outputs structured tool proposals while host code validates arguments, enforces permissions, and executes actions (5:39-6:06).
Tool Design Rules: Keep tools coarse-grained/distinct, return minimal fields with truncation notices, format errors as next-step instructions, and cap active tools (around 15–20 or retrieved dynamically) (6:07-7:17).
Context Engineering vs. Memory: Separate persistent run state from the per-turn context window (fixed top instructions/rules/goal, confirmed facts, recent turns, cached prefix), and distinguish short-lived context from cross-run memory (working, episodic, semantic, procedural) where official policy overrides stored memory (7:38-10:10).
Reliability, Idempotency & Ledger: Mitigate multi-step failure compounding with fewer steps, scoped retries, idempotency keys, and an external ledger (`pending` before call, receipt after) to prevent double refunds on timeouts or crashes (12:58-14:42).
Safety & Policy Gate: Treat external inputs as untrusted (prompt injection) and place a deterministic, non-LLM policy gate before writes, paired with scoped/short-lived credentials, rate/amount caps, a kill switch, and human approval for high-impact/irreversible actions (14:43-16:27).
Observability, Evals & Cost Control: Record full step traces; evaluate outcome (actual state, not final text), path, and pass^k across happy and adversarial cases; optimize cost/latency via routing, fewer steps, parallelism, prompt caching, and model tiering (16:28-18:56).

3. Containerization & Repository Layout

Services: Containerize the API/orchestrator, sandboxed mock payment/order/policy services, and a lightweight trace/eval runner via `Docker Compose` with a single `.env.example` and deterministic offline/mock mode for CI.
Suggested Monorepo Structure:
`apps/agent-runtime/` — 60-line loop, context builder, router, policy gate, ledger client (20:22-20:24).
`packages/tools-and-mcp/` — Read vs. write tools, schemas, instruction-style errors, MCP adapter (6:07-7:37, 19:48-19:50).
`packages/memory-and-state/` — Run state store, ledger, and working/episodic/semantic/procedural memory.
`packages/evals-and-traces/` — Trace logger, outcome/path graders, `pass^k` runner, adversarial test fixtures (16:28-18:00).
`infra/docker/` — `Dockerfile`s, `compose.yaml`, seed data for order `4471` and policy limits (e.g., $40 refund, $100 limit) (19:18-19:27).

4. Parallel Multi-Agent Execution Plan (1–2 Weeks)

Assign independent workstreams with clear interfaces, schemas, and acceptance tests so multiple agents can build in parallel without stepping on each other:

Agent A — Core Loop & Router (Days 1–4): Implement front router, 5-step turn skeleton, hard stop limits, `finish`/`ask_human`, and build-order progression (read-only first, then writes) (3:46-5:38, 20:06-20:18).
Agent B — Read/Write Tools & Sandbox APIs (Days 1–5): Build order/payment/policy read
