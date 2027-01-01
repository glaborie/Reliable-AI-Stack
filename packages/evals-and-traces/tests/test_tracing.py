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
