from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ras_evals import MAX_RECENT_TURNS, TraceWriter
from ras_evals.tracing import EVENT_REQUIRED_FIELDS, load_trace, validate_event


def test_max_recent_turns_is_exported() -> None:
    assert MAX_RECENT_TURNS == 3


def test_context_built_is_a_known_event(featured_trace_events: list[dict[str, Any]]) -> None:
    assert "context_built" in EVENT_REQUIRED_FIELDS
    assert EVENT_REQUIRED_FIELDS["context_built"] == frozenset({"step", "recent_turns"})
    context_event = next(
        event for event in featured_trace_events if event["event"] == "context_built"
    )
    assert validate_event(context_event) == []
    missing = {key: value for key, value in context_event.items() if key != "recent_turns"}
    assert any("missing field recent_turns" in error for error in validate_event(missing))


def test_trace_writer_logs_loudly_when_trace_cannot_be_opened(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("file")
    with caplog.at_level("ERROR"):
        writer = TraceWriter(blocked, "run_x")
    assert writer.enabled is False
    assert any("failed to open canonical trace" in record.message for record in caplog.records)


def test_trace_writer_rejects_invalid_events_without_writing(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path, "run_x")
    path = tmp_path / "run_x.jsonl"
    with pytest.raises(ValueError, match="missing field"):
        writer.emit("run_started", request_id="req_1")
    with pytest.raises(ValueError, match="unknown event type"):
        writer.emit("not_an_event")
    assert not path.exists() or path.read_text() == ""
    writer.close()


def test_trace_writer_validates_and_writes_featured_events(
    tmp_path: Path, featured_trace_events: list[dict[str, Any]]
) -> None:
    writer = TraceWriter(tmp_path, "run_fixture")
    for event in featured_trace_events:
        name = event["event"]
        fields = {
            key: value for key, value in event.items() if key not in ("ts", "run_id", "event")
        }
        writer.emit(name, **fields)
    writer.close()
    events = load_trace(tmp_path / "run_fixture.jsonl")
    assert [event["event"] for event in events] == [
        event["event"] for event in featured_trace_events
    ]
    for event in events:
        assert validate_event(event) == []
    raw = (tmp_path / "run_fixture.jsonl").read_text().splitlines()[0]
    assert json.loads(raw)["run_id"] == "run_fixture"


def test_guardrail_and_dlp_events_are_known_and_validated(tmp_path: Path) -> None:
    assert EVENT_REQUIRED_FIELDS["guardrail_decided"] == frozenset(
        {"stage", "action", "code", "finding_count"}
    )
    assert EVENT_REQUIRED_FIELDS["dlp_redacted"] == frozenset({"stage", "categories", "count"})
    writer = TraceWriter(tmp_path, "run_x")
    writer.emit(
        "guardrail_decided",
        stage="tool_output",
        action="redact",
        code="redacted",
        finding_count=2,
    )
    writer.emit(
        "dlp_redacted",
        stage="tool_output",
        categories=["email"],
        count=1,
    )
    writer.close()
    events = load_trace(tmp_path / "run_x.jsonl")
    for event in events:
        assert validate_event(event) == []
    missing = {
        "ts": "2027-01-01T00:00:00+00:00",
        "run_id": "run_x",
        "event": "guardrail_decided",
        "stage": "output",
    }
    errors = validate_event(missing)
    assert any("missing field action" in error for error in errors)
    assert any("missing field finding_count" in error for error in errors)
