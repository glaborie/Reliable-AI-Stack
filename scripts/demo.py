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

TOOL_PROGRESS_LABELS = {
    "list_payments": "Checking your payments…",
    "lookup_order": "Checking your order…",
    "get_refund_policy": "Reading the refund policy…",
    "get_shipping_status": "Checking shipping status…",
    "issue_refund": "Processing your refund…",
    "remember_fact": "Saving a note…",
    "ask_human": "Asking a human for help…",
    "finish": "Finishing up…",
}


def progress_label(tool: str) -> str:
    return TOOL_PROGRESS_LABELS.get(tool, f"Working on {tool.replace('_', ' ')}…")


def approval_progress(display: str) -> str:
    summary = display.split(" for order", 1)[0].split(" — reason", 1)[0].strip()
    return f"Waiting for approval: {summary}…"


def _compose(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), *args],
        check=check,
        text=True,
    )


def _wait_for_health(port: int, timeout: float = 120.0) -> None:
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


async def _run_featured() -> int:
    from ras_contracts import StopReason
    from ras_evals.tracing import load_trace
    from ras_runtime.approvals import FixedApprovalSource
    from ras_runtime.commerce import HTTPCommerceClient
    from ras_runtime.config import Settings
    from ras_runtime.model_client import ScriptedModelClient
    from ras_runtime.service import RequestService
    from ras_state import SQLiteStateStore
    from ras_tools import StdioMCPClient

    settings = Settings.from_env()
    state = SQLiteStateStore(settings.db_path)
    scenario = ROOT / "seed" / "scripted" / "featured_refund.json"
    async with StdioMCPClient() as mcp:
        service = RequestService(
            ScriptedModelClient(scenario),
            HTTPCommerceClient(settings.commerce_url, api_key=settings.commerce_api_key),
            state,
            settings,
            state=state,
            approval_source=FixedApprovalSource("approved", "appr_001"),
            mcp_client=mcp,
            router_model_client=ScriptedModelClient(scenario),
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
    # One friendly progress line per Turn (machine detail lives in the trace).
    for step in step_numbers:
        step_events = [event for event in events if event.get("step") == step]
        first_tool: str | None = None
        approval_display: str | None = None
        for event in step_events:
            name = event.get("event")
            if name == "model_proposed" and first_tool is None:
                raw_proposals = event.get("proposals")
                if isinstance(raw_proposals, list):
                    for proposal in raw_proposals:
                        if isinstance(proposal, dict) and proposal.get("tool"):
                            first_tool = str(proposal["tool"])
                            break
            elif name == "approval_requested" and approval_display is None:
                approval_display = str(event.get("display", ""))
        if approval_display:
            print(approval_progress(approval_display))
        elif first_tool is not None:
            print(progress_label(first_tool))
        else:
            print("Thinking…")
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
    parser.add_argument(
        "--commerce-port",
        type=int,
        default=int(os.environ.get("COMPOSE_COMMERCE_PORT", "8001")),
        help="host port mapped to the commerce-mock health endpoint",
    )
    args = parser.parse_args()
    if args.run:
        raise SystemExit(asyncio.run(_run_featured()))
    _compose("up", "-d", "--build")
    _wait_for_health(args.commerce_port)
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
