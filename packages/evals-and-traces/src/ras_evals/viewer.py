from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from .tracing import load_trace

_CSS = """
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: 0; padding: 24px; background: #f6f7f9; color: #17202a; }
main { max-width: 1080px; margin: 0 auto; }
h1 { margin: 0 0 8px; font-size: 24px; }
.route-bar { padding: 10px 12px; background: #fff; border: 1px solid #d5dbe3;
  border-radius: 8px; font-family: ui-monospace, monospace; font-size: 13px; }
.timeline { margin-top: 20px; display: grid; gap: 14px; }
.step-card { background: #fff; border: 1px solid #d5dbe3; border-radius: 10px;
  padding: 14px; }
.hashes { font-family: ui-monospace, monospace; font-size: 12px; color: #5d6d7e; }
.badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px;
  font-weight: 700; margin-right: 6px; }
.badge.allow { background: #d5f5e3; color: #145a32; }
.badge.deny { background: #fadbd8; color: #78281f; }
.badge.require_approval { background: #fdebd0; color: #7e5109; }
.proposal, .tool-result, .approval { margin-top: 8px; padding: 8px;
  border-left: 3px solid #aeb6bf; background: #f8f9f9; font-size: 13px; }
.proposal pre, .tool-result pre, details pre { white-space: pre-wrap;
  word-break: break-word; margin: 4px 0 0; }
.stop-banner { margin-top: 20px; padding: 14px; border-radius: 10px;
  background: #17202a; color: #f8f9f9; }
details { margin-top: 18px; }
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _group_steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for event in events:
        step_number = event.get("step")
        if event.get("event") == "step_started" and isinstance(step_number, int):
            current = {"step": step_number, "events": [event]}
            steps.append(current)
            continue
        if current is not None and (step_number == current["step"] or step_number is None):
            current["events"].append(event)
        elif event.get("event") in ("approval_requested", "approval_decided"):
            if current is not None:
                current["events"].append(event)
    return steps


def _render_badge(decision: str) -> str:
    label = decision.upper()
    css = decision if decision in ("allow", "deny", "require_approval") else "allow"
    return f'<span class="badge {css}">{_e(label)}</span>'


def _recent_turns_payload(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for event in events:
        if event.get("event") != "context_built":
            continue
        recent_turns = event.get("recent_turns")
        if isinstance(recent_turns, list):
            payload = [turn for turn in recent_turns if isinstance(turn, dict)]
    return payload


def render_viewer(events: list[dict[str, Any]]) -> str:
    run_id = str(events[0].get("run_id", "unknown")) if events else "unknown"
    route = next((event for event in events if event.get("event") == "route_decided"), {})
    stop = next((event for event in reversed(events) if event.get("event") == "stop"), None)
    steps = _group_steps(events)
    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>Trace {_e(run_id)}</title>",
        f"<style>{_CSS}</style></head><body><main>",
        f"<h1>Run {_e(run_id)}</h1>",
        '<div class="route-bar">'
        f"branch={_e(route.get('branch', 'unknown'))} "
        f"task_type={_e(route.get('task_type', 'unknown'))} "
        f"method={_e(route.get('method', 'unknown'))} "
        f"rule_id={_e(route.get('rule_id'))} "
        f"confidence={_e(route.get('confidence', ''))} "
        f"latency_ms={_e(route.get('latency_ms', ''))}"
        "</div>",
        '<section class="timeline">',
    ]
    for step in steps:
        step_events = step["events"]
        step_start = step_events[0]
        parts.append(f'<article class="step-card" data-step="{step["step"]}">')
        parts.append(f"<h2>Step {step['step']}</h2>")
        parts.append(
            '<div class="hashes">'
            f"ctx_hash={_e(step_start.get('ctx_hash', ''))} "
            f"prefix_hash={_e(step_start.get('prefix_hash', ''))} "
            f"context_tokens={_e(step_start.get('context_tokens', ''))}"
            "</div>"
        )
        for event in step_events:
            name = event.get("event")
            if name == "model_proposed":
                proposals_json = json.dumps(event.get("proposals", []), indent=2, sort_keys=True)
                parts.append(
                    '<div class="proposal">'
                    f"<strong>model:</strong> {_e(event.get('model', ''))} "
                    f"<strong>text:</strong> {_e(event.get('text') or '')}"
                    f"<pre>{_e(proposals_json)}</pre>"
                    "</div>"
                )
            elif name == "gate_decided":
                decision = str(event.get("decision", "allow"))
                parts.append(
                    "<div>"
                    f"{_render_badge(decision)}"
                    f"{_e(event.get('check', ''))}: {_e(event.get('reason', ''))}"
                    "</div>"
                )
            elif name == "tool_executed":
                summary = event.get("result_summary", "")
                parts.append(
                    '<div class="tool-result">'
                    f"<strong>{_e(event.get('tool', ''))}</strong> "
                    f"ok={_e(event.get('ok'))} "
                    f"duration_ms={_e(event.get('duration_ms'))}<br>"
                    f"{_e(summary)}"
                    "</div>"
                )
            elif name == "guardrail_decided":
                parts.append(
                    "<div>"
                    f"{_render_badge(str(event.get('action', 'allow')))}"
                    f"guardrail {_e(event.get('stage', ''))}: "
                    f"{_e(event.get('code', ''))} "
                    f"(findings={_e(event.get('finding_count', 0))})"
                    "</div>"
                )
            elif name == "dlp_redacted":
                categories = event.get("categories", [])
                rendered_categories = (
                    ", ".join(str(item) for item in categories)
                    if isinstance(categories, list)
                    else str(categories)
                )
                parts.append(
                    "<div>"
                    f"{_render_badge('deny')}DLP redacted "
                    f"{_e(event.get('stage', ''))}: "
                    f"{_e(rendered_categories)} "
                    f"(count={_e(event.get('count', 0))})"
                    "</div>"
                )
            elif name == "approval_requested":
                parts.append(
                    '<div class="approval">'
                    f"{_render_badge('require_approval')} "
                    f"Approval requested: {_e(event.get('display', ''))}"
                    "</div>"
                )
            elif name == "approval_decided":
                parts.append(
                    '<div class="approval">'
                    f"Approval {_e(event.get('decision', ''))} by "
                    f"{_e(event.get('approver_id'))}"
                    "</div>"
                )
        parts.append("</article>")
    parts.append("</section>")
    if stop is not None:
        parts.append(
            '<section class="stop-banner">'
            f"<strong>Stop:</strong> {_e(stop.get('reason', ''))} "
            f"steps={_e(stop.get('steps', ''))} "
            f"tokens_in={_e(stop.get('tokens_in', ''))} "
            f"tokens_out={_e(stop.get('tokens_out', ''))} "
            f"cost_usd={_e(stop.get('cost_usd', ''))} "
            f"<br>{_e(stop.get('detail') or '')}"
            "</section>"
        )
    recent_turns = _recent_turns_payload(events)
    parts.append(
        '<details class="recent-turns"><summary>Show full recent_turns payload'
        f"</summary><pre>{_e(json.dumps(recent_turns, indent=2, sort_keys=True))}</pre>"
        "</details>"
    )
    parts.append(
        "<details><summary>Raw trace JSON</summary>"
        f"<pre>{_e(json.dumps(events, indent=2, sort_keys=True))}</pre>"
        "</details>"
    )
    parts.append("</main></body></html>")
    return "\n".join(parts)


def write_viewer(trace_path: str | Path, output_path: str | Path) -> Path:
    events = load_trace(trace_path)
    output = Path(output_path)
    output.write_text(render_viewer(events))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a trace JSONL file to static HTML.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("trace.html"))
    args = parser.parse_args()
    output = write_viewer(args.trace, args.output)
    print(output)
