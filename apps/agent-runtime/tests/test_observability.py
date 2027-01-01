from __future__ import annotations

import io
import json
import logging
import re
import threading
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from ras_runtime.observability import (
    JsonFormatter,
    MetricsRegistry,
    SpanRecorder,
    clear_log_context,
    configure_json_logging,
    health_payload,
    log_event,
    render_trace_metrics,
    set_log_context,
    summarize_events,
    write_prometheus_file,
)

SAMPLE_LINE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"'
    r'(,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*\})? '
    r"(-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|NaN|\+Inf|-Inf)$"
)


def _assert_valid_prometheus(text: str) -> None:
    assert text.endswith("\n") or text == ""
    current_name: str | None = None
    seen_help: set[str] = set()
    seen_type: set[str] = set()
    for line in text.splitlines():
        if line.startswith("# HELP "):
            _, _, rest = line.partition("# HELP ")
            name = rest.split(" ", 1)[0]
            seen_help.add(name)
            current_name = name
            continue
        if line.startswith("# TYPE "):
            _, _, rest = line.partition("# TYPE ")
            parts = rest.split(" ", 1)
            assert len(parts) == 2
            assert parts[1] in {"counter", "gauge", "histogram"}
            assert parts[0] == current_name
            seen_type.add(parts[0])
            continue
        assert SAMPLE_LINE.match(line), f"invalid Prometheus sample line: {line!r}"
        assert current_name is not None
    assert seen_help == seen_type
    # Each metric block must be HELP, TYPE, samples with contiguous names.
    seen: list[str] = []
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name = line.split(" ", 3)[2]
            if name not in seen:
                seen.append(name)
    assert seen == sorted(seen)


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True)


def test_counter_inc_and_labels_are_sorted() -> None:
    registry = MetricsRegistry()
    assert registry.inc("requests_total", labels={"b": "2", "a": "1"}) == 1.0
    assert registry.inc("requests_total", 2.5, labels={"a": "1", "b": "2"}) == 3.5
    assert registry.inc("requests_total") == 1.0
    snapshot = registry.snapshot()
    assert snapshot["counters"] == [
        {"name": "requests_total", "labels": {}, "value": 1.0},
        {"name": "requests_total", "labels": {"a": "1", "b": "2"}, "value": 3.5},
    ]
    # Labels passed in different orders map to the same series.
    assert registry.inc("requests_total", labels={"b": "2", "a": "1"}) == 4.5


def test_counter_validation() -> None:
    registry = MetricsRegistry()
    with pytest.raises(ValueError):
        registry.inc("bad-name")
    with pytest.raises(ValueError):
        registry.inc("requests_total", labels={"bad-label": "x"})
    with pytest.raises(ValueError):
        registry.inc("requests_total", labels={"le": "5"})
    with pytest.raises(ValueError):
        registry.inc("requests_total", labels={"__reserved": "x"})
    with pytest.raises(ValueError):
        registry.inc("requests_total", labels={"ok": None})
    with pytest.raises(TypeError):
        registry.inc("requests_total", labels={"ok": ["list"]})
    with pytest.raises(ValueError):
        registry.inc("requests_total", -1)
    with pytest.raises(ValueError):
        registry.inc("requests_total", float("nan"))
    assert registry.inc("requests_total", labels={"flag": True, "n": 3}) == 1.0
    snapshot = registry.snapshot()
    assert snapshot["counters"][0]["labels"] == {"flag": "true", "n": "3"}


def test_metric_kind_conflicts() -> None:
    registry = MetricsRegistry()
    registry.inc("metric")
    with pytest.raises(ValueError):
        registry.set("metric", 1)
    with pytest.raises(ValueError):
        registry.observe("metric", 1)
    registry.set("gauge", 2)
    with pytest.raises(ValueError):
        registry.inc("gauge")


def test_gauge_set_overwrites_and_allows_negative() -> None:
    registry = MetricsRegistry()
    registry.set("queue_depth", 5)
    registry.set("queue_depth", 2, labels={"lane": "fast"})
    registry.set("queue_depth", -1, labels={"lane": "fast"})
    snapshot = registry.snapshot()
    assert snapshot["gauges"] == [
        {"name": "queue_depth", "labels": {}, "value": 5.0},
        {"name": "queue_depth", "labels": {"lane": "fast"}, "value": -1.0},
    ]
    with pytest.raises(ValueError):
        registry.set("queue_depth", float("inf"))


def test_histogram_buckets_are_cumulative_and_boundaries_inclusive() -> None:
    registry = MetricsRegistry()
    registry.define_histogram("latency_ms", [5, 10, 25], help_text="Latency\nin ms\\")
    for value in (0.5, 5, 6, 10, 26, 100):
        registry.observe("latency_ms", value)
    snapshot = registry.snapshot()
    histogram = snapshot["histograms"][0]
    assert histogram["name"] == "latency_ms"
    assert histogram["count"] == 6
    assert histogram["sum"] == pytest.approx(147.5)
    assert histogram["buckets"] == [
        {"le": "5", "count": 2},
        {"le": "10", "count": 4},
        {"le": "25", "count": 4},
        {"le": "+Inf", "count": 6},
    ]
    text = registry.render_prometheus()
    assert "# HELP latency_ms Latency\\nin ms\\\\" in text
    assert "# TYPE latency_ms histogram" in text
    assert 'latency_ms_bucket{le="5"} 2' in text
    assert 'latency_ms_bucket{le="10"} 4' in text
    assert 'latency_ms_bucket{le="25"} 4' in text
    assert 'latency_ms_bucket{le="+Inf"} 6' in text
    assert "latency_ms_sum 147.5" in text
    assert "latency_ms_count 6" in text
    _assert_valid_prometheus(text)


def test_histogram_labeled_series_and_default_buckets() -> None:
    registry = MetricsRegistry()
    registry.observe("tool_ms", 3, labels={"tool": "lookup_order"})
    registry.observe("tool_ms", 30, labels={"tool": "lookup_order"})
    registry.observe("tool_ms", 500, labels={"tool": "issue_refund"})
    text = registry.render_prometheus()
    assert 'tool_ms_bucket{tool="lookup_order",le="1"} 0' in text
    assert 'tool_ms_bucket{tool="lookup_order",le="+Inf"} 2' in text
    assert 'tool_ms_count{tool="issue_refund"} 1' in text
    _assert_valid_prometheus(text)
    with pytest.raises(ValueError):
        registry.define_histogram("tool_ms", [1, 2])
    with pytest.raises(ValueError):
        registry.define_histogram("bad_buckets", [5, 5])
    with pytest.raises(ValueError):
        registry.define_histogram("empty_buckets", [])
    with pytest.raises(ValueError):
        registry.observe("tool_ms", float("nan"))


def test_prometheus_help_type_and_label_escaping() -> None:
    registry = MetricsRegistry()
    registry.inc(
        "events_total",
        labels={"detail": 'quote " and \\ slash and\nnewline'},
    )
    text = registry.render_prometheus()
    assert "# HELP events_total events_total" in text
    assert "# TYPE events_total counter" in text
    assert 'events_total{detail="quote \\" and \\\\ slash and\\nnewline"} 1' in text
    _assert_valid_prometheus(text)


def test_snapshot_and_prometheus_are_deterministic() -> None:
    first = MetricsRegistry()
    second = MetricsRegistry()
    for registry in (first, second):
        for name, value in (("z", 1), ("a", 2)):
            registry.inc("requests_total", labels={"k": name})
            registry.set("depth", value)
            registry.observe("latency_ms", value)
        registry.inc("other_total", labels={"z": "1", "a": "2"})
    assert _stable_json(first.snapshot()) == _stable_json(second.snapshot())
    assert first.render_prometheus() == second.render_prometheus()
    assert first.snapshot() == second.snapshot()
    _assert_valid_prometheus(first.render_prometheus())


def test_snapshot_order_is_sorted_regardless_of_insertion() -> None:
    registry = MetricsRegistry()
    registry.inc("z_total", labels={"b": "1"})
    registry.inc("a_total", labels={"b": "1", "a": "2"})
    registry.inc("a_total", labels={"a": "2", "b": "1"})
    registry.set("z_gauge", 1)
    registry.set("a_gauge", 2)
    registry.observe("z_hist", 1)
    registry.observe("a_hist", 2)
    snapshot = registry.snapshot()
    assert [row["name"] for row in snapshot["counters"]] == ["a_total", "z_total"]
    assert [row["name"] for row in snapshot["gauges"]] == ["a_gauge", "z_gauge"]
    assert [row["name"] for row in snapshot["histograms"]] == ["a_hist", "z_hist"]
    assert list(snapshot["counters"][0]["labels"]) == ["a", "b"]
    text = registry.render_prometheus()
    names = [line.split(" ")[2] for line in text.splitlines() if line.startswith("# TYPE ")]
    assert names == sorted(names)


def test_registry_thread_safety_and_reset() -> None:
    registry = MetricsRegistry()
    threads = 8
    increments = 200

    def worker() -> None:
        for _ in range(increments):
            registry.inc("concurrent_total", labels={"k": "v"})
            registry.observe("concurrent_hist", 4)

    workers = [threading.Thread(target=worker) for _ in range(threads)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    snapshot = registry.snapshot()
    assert snapshot["counters"][0]["value"] == threads * increments
    assert snapshot["histograms"][0]["count"] == threads * increments
    registry.reset()
    assert registry.snapshot() == {"counters": [], "gauges": [], "histograms": []}
    assert registry.render_prometheus() == ""
    registry.clear()
    assert registry.snapshot()["counters"] == []


def test_convenience_helpers() -> None:
    registry = MetricsRegistry()
    registry.record_request("agent", "refund", "completed")
    registry.record_request("human", "other", "handed_off")
    registry.step(tokens_in=100, tokens_out=50, cost_usd=0.02, latency_ms=12.5)
    registry.step(tokens_in=10, tokens_out=5, cost_usd=0.001)
    registry.gate_decision("allow", "refund_limit")
    registry.gate_decision("deny", "permission")
    registry.approval("approved")
    registry.approval("denied")
    registry.tool_execution("lookup_order", True, 4.2)
    registry.tool_execution("issue_refund", False, 120.0)
    registry.stop("completed", 2, 0.021)
    registry.stop("limit_steps", 8, 0.5)
    registry.guardrail("blocked", "injection")
    registry.guardrail("redacted", "dlp")
    registry.dlp_redactions(2)
    registry.dlp_redactions(categories={"email": 2, "phone": 1})
    registry.semantic_cache(True)
    registry.semantic_cache(False)
    registry.budget_decision(True, None)
    registry.budget_decision(False, "cost_limit")

    snapshot = registry.snapshot()
    counters = {
        (row["name"], tuple(sorted(row["labels"].items()))): row["value"]
        for row in snapshot["counters"]
    }
    histograms = {
        (row["name"], tuple(sorted(row["labels"].items()))): row for row in snapshot["histograms"]
    }
    assert (
        counters[
            (
                "ras_requests_total",
                (("outcome", "completed"), ("route_branch", "agent"), ("task_type", "refund")),
            )
        ]
        == 1.0
    )
    assert (
        counters[
            (
                "ras_requests_total",
                (("outcome", "handed_off"), ("route_branch", "human"), ("task_type", "other")),
            )
        ]
        == 1.0
    )
    assert counters[("ras_steps_total", ())] == 2.0
    assert counters[("ras_tokens_in_total", ())] == 110.0
    assert counters[("ras_tokens_out_total", ())] == 55.0
    assert counters[("ras_cost_usd_total", ())] == pytest.approx(0.021)
    assert (
        counters[("ras_gate_decisions_total", (("check", "refund_limit"), ("decision", "allow")))]
        == 1.0
    )
    assert counters[("ras_approvals_total", (("decision", "approved"),))] == 1.0
    assert (
        counters[("ras_tool_executions_total", (("outcome", "ok"), ("tool", "lookup_order")))]
        == 1.0
    )
    assert (
        counters[("ras_tool_executions_total", (("outcome", "error"), ("tool", "issue_refund")))]
        == 1.0
    )
    assert counters[("ras_stops_total", (("reason", "completed"),))] == 1.0
    assert counters[("ras_stops_total", (("reason", "limit_steps"),))] == 1.0
    assert (
        counters[("ras_guardrail_actions_total", (("action", "blocked"), ("kind", "injection")))]
        == 1.0
    )
    assert counters[("ras_dlp_redactions_total", ())] == 5.0
    assert counters[("ras_dlp_redactions_by_category_total", (("category", "email"),))] == 2.0
    assert counters[("ras_dlp_redactions_by_category_total", (("category", "phone"),))] == 1.0
    assert counters[("ras_semantic_cache_total", (("result", "hit"),))] == 1.0
    assert counters[("ras_semantic_cache_total", (("result", "miss"),))] == 1.0
    assert (
        counters[("ras_budget_decisions_total", (("code", "none"), ("decision", "allowed")))] == 1.0
    )
    assert (
        counters[("ras_budget_decisions_total", (("code", "cost_limit"), ("decision", "denied")))]
        == 1.0
    )

    tool_hist = histograms[("ras_tool_duration_ms", (("tool", "lookup_order"),))]
    assert tool_hist["count"] == 1
    assert tool_hist["sum"] == pytest.approx(4.2)
    steps_hist = histograms[("ras_run_steps", ())]
    assert steps_hist["count"] == 2
    assert steps_hist["sum"] == pytest.approx(10.0)
    step_latency = histograms[("ras_step_latency_ms", ())]
    assert step_latency["count"] == 1
    cost_hist = histograms[("ras_run_cost_usd", ())]
    assert cost_hist["count"] == 2
    _assert_valid_prometheus(registry.render_prometheus())


def test_dlp_redactions_validation() -> None:
    registry = MetricsRegistry()
    registry.dlp_redactions()
    assert registry.snapshot()["counters"][0]["value"] == 1.0
    with pytest.raises(TypeError):
        registry.dlp_redactions(categories=[1, 2])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        registry.dlp_redactions(-1)


def test_json_logging_fields_context_and_serialization() -> None:
    stream = io.StringIO()
    logger = configure_json_logging(logging.INFO, stream, logger_name="test.obs")
    clear_log_context()
    set_log_context(request_id="req_1", run_id="run_1")
    log_event(
        logger,
        "step_completed",
        step=2,
        cost=Decimal("0.0012"),
        payload={"nested": Path("/tmp/demo.txt")},
    )
    clear_log_context()
    log_event(logger, "context_cleared")
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["level"] == "INFO"
    assert first["event"] == "step_completed"
    assert first["logger"] == "test.obs"
    assert first["request_id"] == "req_1"
    assert first["run_id"] == "run_1"
    assert first["step"] == 2
    assert first["cost"] == "0.0012"
    assert first["payload"] == {"nested": "/tmp/demo.txt"}
    parsed_ts = datetime.fromisoformat(first["ts"])
    assert parsed_ts.utcoffset() is not None
    assert parsed_ts.astimezone(UTC).isoformat() == first["ts"]
    second = json.loads(lines[1])
    assert "request_id" not in second
    assert "run_id" not in second
    assert second["event"] == "context_cleared"


def test_json_logging_reserved_fields_and_redactor_hook() -> None:
    stream = io.StringIO()
    seen_payloads: list[dict[str, Any]] = []

    def redactor(payload: dict[str, Any]) -> dict[str, Any]:
        seen_payloads.append(payload)
        if "secret" in payload:
            payload["secret"] = "[redacted]"
        payload["redacted"] = True
        return payload

    logger = configure_json_logging(
        "DEBUG", stream, logger_name="test.obs.redact", redactor=redactor
    )
    set_log_context(request_id="req_ctx")
    log_event(logger, "approval_decided", secret="sk-live-123", request_id="override")
    clear_log_context()
    entry = json.loads(stream.getvalue().strip())
    assert entry["event"] == "approval_decided"
    assert entry["ts"]
    assert entry["level"] == "INFO"
    assert entry["request_id"] == "override"
    assert entry["secret"] == "[redacted]"
    assert entry["redacted"] is True
    assert seen_payloads and seen_payloads[0]["event"] == "approval_decided"

    # Reserved fields cannot be overwritten by event fields.
    stream2 = io.StringIO()
    logger2 = configure_json_logging("INFO", stream2, logger_name="test.obs.reserved")
    log_event(logger2, "real_event", ts="fake", level="NOPE")
    entry2 = json.loads(stream2.getvalue().strip())
    assert entry2["event"] == "real_event"
    assert entry2["ts"] != "fake"
    assert entry2["level"] == "INFO"

    def bad_redactor(payload: dict[str, Any]) -> Any:
        return "not a mapping"

    with pytest.raises(TypeError):
        JsonFormatter(redactor=bad_redactor).format(_make_record("x"))


def _make_record(message: str) -> logging.LogRecord:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    return record


def test_json_formatter_handles_plain_records_and_exceptions() -> None:
    formatter = JsonFormatter()
    record = _make_record("plain message")
    record.foo = "bar"
    payload = json.loads(formatter.format(record))
    assert payload["event"] == "plain message"
    assert payload["foo"] == "bar"
    assert payload["level"] == "INFO"
    try:
        raise ValueError("boom")
    except ValueError:
        record = _make_record("failure")
        record.exc_info = __import__("sys").exc_info()
        payload = json.loads(formatter.format(record))
    assert "exception" in payload
    assert "ValueError: boom" in payload["exception"]


def test_log_context_thread_isolation() -> None:
    stream = io.StringIO()
    configure_json_logging(logging.INFO, stream, logger_name="test.obs.threads")
    results: list[str] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        set_log_context(worker=name)
        buf = io.StringIO()
        local_logger = configure_json_logging(
            logging.INFO, buf, logger_name=f"test.obs.worker.{name}"
        )
        log_event(local_logger, "work", n=1)
        clear_log_context()
        with lock:
            results.append(buf.getvalue())

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 2
    workers = sorted(json.loads(result.strip())["worker"] for result in results)
    assert workers == ["a", "b"]
    assert stream.getvalue() == ""


def test_configure_json_logging_rejects_unknown_level() -> None:
    with pytest.raises(ValueError):
        configure_json_logging("NOT_A_LEVEL", io.StringIO(), logger_name="test.bad")


def _representative_events() -> list[dict[str, Any]]:
    return [
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "run_started",
            "request_id": "req_1",
            "actor_id": "cus_1",
            "goal": "refund",
            "mode": "scripted",
            "route": {"branch": "agent"},
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "route_decided",
            "branch": "agent",
            "task_type": "refund",
            "method": "rule",
            "rule_id": None,
            "confidence": 0.9,
            "latency_ms": 12,
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "step_started",
            "step": 1,
            "ctx_hash": "a",
            "prefix_hash": "b",
            "context_tokens": 100,
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "model_proposed",
            "step": 1,
            "model": "m",
            "proposals": [],
            "text": "",
            "usage": {"tokens_in": 100, "tokens_out": 20, "cost_usd": "0.001"},
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "gate_decided",
            "step": 1,
            "proposal_id": "p1",
            "decision": "allow",
            "check": "permission",
            "reason": "ok",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "gate_decided",
            "step": 1,
            "proposal_id": "p2",
            "decision": "deny",
            "check": "refund_limit",
            "reason": "too high",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "approval_requested",
            "approval_id": "appr_1",
            "action_hash": "h",
            "display": "refund",
            "expires_at": "2026-01-01T01:00:00+00:00",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "approval_decided",
            "approval_id": "appr_1",
            "decision": "approved",
            "approver_id": "appr_001",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "tool_executed",
            "step": 1,
            "proposal_id": "p1",
            "tool": "lookup_order",
            "ok": True,
            "truncated": False,
            "duration_ms": 5,
            "result_summary": "ok",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "tool_executed",
            "step": 1,
            "proposal_id": "p2",
            "tool": "issue_refund",
            "ok": False,
            "truncated": False,
            "duration_ms": 15,
            "result_summary": "denied",
        },
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "run_id": "run_1",
            "event": "stop",
            "reason": "completed",
            "detail": "done",
            "steps": 1,
            "tokens_in": 100,
            "tokens_out": 20,
            "cache_read_tokens": 4,
            "cost_usd": 0.001,
        },
    ]


def test_summarize_events_representative_trace() -> None:
    summary = summarize_events(_representative_events())
    assert summary["event_counts"]["step_started"] == 1
    assert summary["event_counts"]["gate_decided"] == 2
    assert summary["run_count"] == 1
    assert summary["route_branches"] == {"agent": 1}
    assert summary["task_types"] == {"refund": 1}
    assert summary["steps"] == 1
    assert summary["model_calls"] == 1
    assert summary["tokens_in"] == 100
    assert summary["tokens_out"] == 20
    assert summary["cache_read_tokens"] == 4
    assert summary["total_tokens"] == 120
    assert summary["cost_usd"] == pytest.approx(0.001)
    assert summary["latency_ms"]["route"] == {
        "count": 1,
        "total": 12.0,
        "max": 12.0,
        "avg": 12.0,
    }
    assert summary["latency_ms"]["tool"] == {
        "count": 2,
        "total": 20.0,
        "max": 15.0,
        "avg": 10.0,
    }
    assert summary["gate_decisions"] == {"allow": 1, "deny": 1}
    assert summary["gate_checks"] == {"permission": 1, "refund_limit": 1}
    assert summary["approvals_requested"] == 1
    assert summary["approvals"] == {"approved": 1}
    assert summary["tool_executions"] == {
        "total": 2,
        "ok": 1,
        "failed": 1,
        "by_tool": {"issue_refund": 1, "lookup_order": 1},
    }
    assert summary["stop_reasons"] == {"completed": 1}
    assert _stable_json(summary) == _stable_json(summarize_events(_representative_events()))


def test_summarize_events_empty_and_malformed_rows() -> None:
    empty = summarize_events([])
    assert empty["run_count"] == 0
    assert empty["steps"] == 0
    assert empty["tokens_in"] == 0
    assert empty["cost_usd"] == 0.0
    assert empty["event_counts"] == {}
    assert empty["latency_ms"]["route"]["count"] == 0
    assert empty["stop_reasons"] == {}

    events: list[Any] = [
        None,
        "not a dict",
        {"event": "unknown_event"},
        {"event": ""},
        {"event": "route_decided"},
        {"event": "tool_executed", "ok": None},
        {"event": "tool_executed", "ok": True, "duration_ms": "bad"},
        {"event": "model_proposed", "usage": "not a mapping"},
        {"event": "stop"},
        {"event": 123},
    ]
    summary = summarize_events(events)
    assert summary["event_counts"]["tool_executed"] == 2
    assert summary["event_counts"]["stop"] == 1
    assert summary["event_counts"]["route_decided"] == 1
    assert summary["route_branches"] == {"unknown": 1}
    assert summary["stop_reasons"] == {"unknown": 1}
    assert summary["tool_executions"]["total"] == 2
    assert summary["tool_executions"]["ok"] == 1
    assert summary["tool_executions"]["failed"] == 1
    assert summary["tokens_in"] == 0
    assert summary["cost_usd"] == 0.0
    assert summary["steps"] == 0


def test_summarize_events_falls_back_to_model_usage_without_stop() -> None:
    events = [
        {"event": "step_started", "run_id": "r1"},
        {
            "event": "model_proposed",
            "run_id": "r1",
            "usage": {"tokens_in": 10, "tokens_out": 5, "cost_usd": 0.002},
        },
        {"event": "step_started", "run_id": "r1"},
        {
            "event": "model_proposed",
            "run_id": "r1",
            "usage": {"tokens_in": 20, "tokens_out": 7, "cost_usd": "0.003"},
        },
    ]
    summary = summarize_events(events)
    assert summary["tokens_in"] == 30
    assert summary["tokens_out"] == 12
    assert summary["total_tokens"] == 42
    assert summary["cost_usd"] == pytest.approx(0.005)
    assert summary["steps"] == 2
    assert summary["model_calls"] == 2
    assert summary["run_count"] == 1


def test_summarize_events_stop_steps_used_when_no_step_started() -> None:
    summary = summarize_events(
        [{"event": "stop", "reason": "completed", "steps": 3, "cost_usd": 0.1}]
    )
    assert summary["steps"] == 3
    assert summary["cost_usd"] == pytest.approx(0.1)


def test_render_trace_metrics() -> None:
    text = render_trace_metrics(_representative_events())
    _assert_valid_prometheus(text)
    assert "# TYPE ras_trace_gate_decisions_total counter" in text
    assert 'ras_trace_gate_decisions_total{decision="allow"} 1' in text
    assert 'ras_trace_tokens{kind="in"} 100' in text
    assert 'ras_trace_tokens{kind="total"} 120' in text
    assert 'ras_trace_tool_executions_total{tool="lookup_order"} 1' in text
    assert 'ras_trace_stop_reasons_total{reason="completed"} 1' in text
    assert render_trace_metrics([]) == render_trace_metrics([])


def test_write_prometheus_file_atomic(tmp_path: Path) -> None:
    registry = MetricsRegistry()
    registry.inc("requests_total", labels={"route_branch": "agent"})
    target = tmp_path / "nested" / "metrics.prom"
    target.parent.mkdir(parents=True)
    target.write_text("stale")
    result = write_prometheus_file(registry, target)
    assert result == target
    content = target.read_text()
    assert 'requests_total{route_branch="agent"} 1' in content
    _assert_valid_prometheus(content)
    assert list(target.parent.iterdir()) == [target]


def test_health_payload_statuses() -> None:
    fixed = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    ok = health_payload(True, True, {"version": "0.1.0"}, ts=fixed)
    assert ok == {
        "status": "ok",
        "checks": {"run_store": True, "commerce": True},
        "details": {"version": "0.1.0"},
        "ts": "2026-01-01T12:00:00+00:00",
    }
    assert health_payload(True, None, ts=fixed)["status"] == "ok"
    assert health_payload(True, False, ts=fixed)["status"] == "degraded"
    unhealthy = health_payload(False, True, {"error": "db locked"}, ts=fixed)
    assert unhealthy["status"] == "unhealthy"
    assert unhealthy["details"] == {"error": "db locked"}
    default_ts = health_payload(True)
    assert default_ts["checks"] == {"run_store": True, "commerce": None}
    assert default_ts["details"] == {}
    assert datetime.fromisoformat(default_ts["ts"]).tzinfo is not None


def test_span_recorder_nesting_timing_and_export(tmp_path: Path) -> None:
    ticks = iter([100.0, 110.0, 125.0, 140.0, 150.0, 200.0])
    recorder = SpanRecorder(clock_ms=lambda: next(ticks))
    with recorder.span("run", attributes={"request_id": "req_1"}) as run:
        run.set_attribute("branch", "agent")
        with recorder.span("turn", attributes={"step": 1}) as turn:
            turn.set_attribute("model", "scripted")
            with recorder.span("gate", attributes={"check": "policy"}):
                pass
    spans = recorder.snapshot()
    assert [span["name"] for span in spans] == ["run", "turn", "gate"]
    run_dict, turn_dict, gate_dict = spans
    assert run_dict["parent_id"] is None
    assert turn_dict["parent_id"] == run_dict["span_id"]
    assert gate_dict["parent_id"] == turn_dict["span_id"]
    assert run_dict["trace_id"] == turn_dict["trace_id"] == gate_dict["trace_id"]
    assert run_dict["start_ms"] == 100.0
    assert run_dict["end_ms"] == 200.0
    assert run_dict["duration_ms"] == 100.0
    assert turn_dict["duration_ms"] == 40.0
    assert gate_dict["duration_ms"] == 15.0
    assert run_dict["attributes"] == {"request_id": "req_1", "branch": "agent"}
    assert run_dict["status"] == "ok"
    assert "error" not in run_dict

    output = recorder.export_jsonl(tmp_path / "spans.jsonl")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == spans
    assert list(output.parent.iterdir()) == [output]


def test_span_recorder_error_status_and_trace_ids(tmp_path: Path) -> None:
    now = [10.0]

    def clock() -> float:
        now[0] += 5.0
        return now[0]

    recorder = SpanRecorder(clock_ms=clock)
    with pytest.raises(RuntimeError, match="tool boom"):
        with recorder.span("tool", attributes={"tool": "issue_refund", "var": Decimal("1")}):
            raise RuntimeError("tool boom")
    spans = recorder.snapshot()
    assert len(spans) == 1
    assert spans[0]["status"] == "error"
    assert spans[0]["error"] == "RuntimeError: tool boom"
    assert spans[0]["duration_ms"] == 5.0

    outer = recorder.start_span("outer", trace_id="trace_fixed")
    inner = recorder.start_span("inner")
    assert outer.trace_id == "trace_fixed"
    assert inner.trace_id != "trace_fixed"  # no active context, fresh trace id
    recorder.end_span(inner)
    recorder.end_span(outer, status="error", error="manual")
    assert outer.status == "error"
    assert outer.error == "manual"
    with pytest.raises(ValueError):
        outer.set_status("weird")
    # End is idempotent.
    end_before = outer.end_ms
    recorder.end_span(outer)
    assert outer.end_ms == end_before

    exported = recorder.export_jsonl(tmp_path / "spans.jsonl")
    rows = [json.loads(line) for line in exported.read_text().splitlines()]
    tool_row = next(row for row in rows if row["name"] == "tool")
    assert tool_row["attributes"]["var"] == "1"
    recorder.reset()
    assert recorder.snapshot() == []


def test_span_manual_start_inside_context_inherits_parent() -> None:
    recorder = SpanRecorder(clock_ms=lambda: 1.0)
    with recorder.span("outer"):
        child = recorder.start_span("child")
    assert child.parent_id is not None
    snapshot = recorder.snapshot()
    outer = snapshot[0]
    assert child.parent_id == outer["span_id"]
