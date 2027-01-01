from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "infra" / "docker" / "compose.yaml"
REQUEST_ID = "req_demo_0001"
ACTOR_ID = "cus_1042"
GOAL = "I was charged twice for order 4471, please refund one of them"


def _compose(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), *args],
        check=check,
        text=True,
    )


def _wait_for_health(timeout: float = 120.0) -> None:
    port = os.environ.get("COMPOSE_COMMERCE_PORT", "8001")
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    raise SystemExit(f"commerce-mock did not become healthy at {url}")


def _format_proposal(proposal: dict[str, object]) -> str:
    args = proposal.get("args")
    if not isinstance(args, dict):
        return str(proposal.get("tool", ""))
    rendered = ", ".join(f"{key}={value}" for key, value in sorted(args.items()))
    return f"{proposal.get('tool', '')}({rendered})"


async def _run_featured() -> int:
    from ras_contracts import StopReason
    from ras_evals.tracing import load_trace
    from ras_runtime.approvals import FixedApprovalSource
    from ras_runtime.commerce import HTTPCommerceClient
    from ras_runtime.config import Settings
    from ras_runtime.model_client import ScriptedModelClient
    from ras_runtime.service import RequestService
    from ras_state import SQLiteStateStore

    settings = Settings.from_env()
    state = SQLiteStateStore(settings.db_path)
    service = RequestService(
        ScriptedModelClient(ROOT / "seed" / "scripted" / "featured_refund.json"),
        HTTPCommerceClient(settings.commerce_url),
        state,
        settings,
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    outcome = await service.handle(REQUEST_ID, ACTOR_ID, GOAL)
    run = outcome.run
    events: list[dict[str, object]] = []
    trace_path: Path | None = None
    if run is not None:
        trace_path = Path(settings.trace_dir) / f"{run.run_id}.jsonl"
        if trace_path.exists():
            events = load_trace(trace_path)
    step_numbers = sorted(
        {
            int(step)
            for event in events
            for step in [event.get("step")]
            if isinstance(step, int) and event.get("event") == "step_started"
        }
    )
    for step in step_numbers:
        step_events = [event for event in events if event.get("step") == step]
        proposals: list[str] = []
        gates: list[str] = []
        approval_lines: list[str] = []
        tool_lines: list[str] = []
        for event in step_events:
            name = event.get("event")
            if name == "model_proposed":
                raw_proposals = event.get("proposals")
                if isinstance(raw_proposals, list):
                    for proposal in raw_proposals:
                        if isinstance(proposal, dict):
                            proposals.append(_format_proposal(proposal))
            elif name == "gate_decided":
                gates.append(str(event.get("decision", "")).upper())
            elif name == "approval_requested":
                approval_lines.append(f"approval requested: {event.get('display', '')}")
            elif name == "approval_decided":
                approval_lines.append(
                    f"approval {event.get('decision')} by {event.get('approver_id')}"
                )
            elif name == "tool_executed":
                tool_lines.append(
                    f"{event.get('tool')} ok={event.get('ok')} ({event.get('result_summary', '')})"
                )
        parts = [" -> ".join(proposals) or "(no proposal)"]
        if gates:
            parts.append("gate=" + "/".join(gates))
        parts.extend(approval_lines)
        parts.extend(tool_lines)
        print(f"Turn {step}: " + " | ".join(parts))
    ledger = state.ledger_entries()
    refund_summary = ""
    if ledger:
        entry = ledger[-1]
        receipt = entry.response_json or {}
        refund_summary = (
            f" refund={receipt.get('amount_cents', entry.amount_cents)}c"
            f" payment={entry.target_id} status={entry.status}"
        )
    stop = next(
        (event for event in reversed(events) if event.get("event") == "stop"),
        None,
    )
    if stop is not None:
        print(
            f"Stop: reason={stop.get('reason')} steps={stop.get('steps')} "
            f"cost_usd={stop.get('cost_usd')}{refund_summary}"
        )
    else:
        steps = len(run.steps) if run is not None else 0
        print(f"Stop: reason=awaiting_approval steps={steps}{refund_summary}")
    if trace_path is not None:
        print(f"Trace: {trace_path}")
    return 0 if outcome.stop_reason == StopReason.completed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the featured demo through compose.")
    parser.add_argument("--run", action="store_true", help="run inside the runtime container")
    args = parser.parse_args()
    if args.run:
        raise SystemExit(asyncio.run(_run_featured()))
    _compose("up", "-d", "--build")
    _wait_for_health()
    result = _compose(
        "exec",
        "-T",
        "agent-runtime",
        "python",
        "scripts/demo.py",
        "--run",
        check=False,
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
