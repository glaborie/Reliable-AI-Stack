from __future__ import annotations

from typing import Any

from ras_evals.viewer import _recent_turns_payload, render_viewer


def test_viewer_renders_actual_context_built_recent_turns(
    featured_trace_events: list[dict[str, Any]],
) -> None:
    html_text = render_viewer(featured_trace_events)
    assert "actual_recent_payload_marker" in html_text
    assert "Show full recent_turns payload" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<link" not in html_text.lower()
    assert "<script src" not in html_text.lower()


def test_viewer_does_not_reconstruct_recent_turns_from_events() -> None:
    events = [
        {
            "event": "step_started",
            "step": 1,
            "ctx_hash": "ctx",
            "prefix_hash": "prefix",
            "context_tokens": 10,
        },
        {
            "event": "model_proposed",
            "step": 1,
            "proposals": [{"id": "reconstructed_marker"}],
            "text": None,
            "usage": {},
        },
        {
            "event": "context_built",
            "step": 1,
            "recent_turns": [{"step": 1, "payload": "first"}],
        },
        {
            "event": "context_built",
            "step": 2,
            "recent_turns": [{"step": 1, "payload": "second"}],
        },
    ]
    assert _recent_turns_payload(events) == [{"step": 1, "payload": "second"}]
    html_text = render_viewer(events)
    recent_section = html_text.split('<details class="recent-turns">', 1)[1].split("</details>", 1)[
        0
    ]
    assert "second" in recent_section
    assert "first" not in recent_section
    assert "reconstructed_marker" not in recent_section
    assert _recent_turns_payload([{"event": "step_started", "step": 1}]) == []


def test_viewer_renders_guardrail_and_dlp_events_without_step() -> None:
    events: list[dict[str, Any]] = [
        {
            "event": "step_started",
            "step": 1,
            "ctx_hash": "ctx",
            "prefix_hash": "prefix",
            "context_tokens": 10,
        },
        {
            "event": "guardrail_decided",
            "stage": "tool_output",
            "action": "block",
            "code": "tool_output_injection",
            "finding_count": 1,
        },
        {
            "event": "dlp_redacted",
            "stage": "trace",
            "categories": ["email"],
            "count": 1,
        },
    ]
    html_text = render_viewer(events)
    assert "guardrail tool_output" in html_text
    assert "DLP redacted" in html_text
    assert "email" in html_text
