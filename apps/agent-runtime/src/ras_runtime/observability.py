"""Self-contained observability primitives for the agent runtime.

This module has no runtime dependencies beyond the standard library. It provides:
- thread-safe counters, gauges, histograms with Prometheus text exposition;
- structured JSON logging with contextvars and a pluggable redactor;
- trace event summarization rendered as Prometheus metrics;
- atomic Prometheus file export and a structured health payload;
- an in-memory, OpenTelemetry-shaped span recorder exporting JSONL.

Cardinality assumption: label values must come from bounded sets (route branches,
task types, gate decisions, tool names, stop reasons, ...). Do not label metrics
with request ids, run ids or free-form text.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

DEFAULT_HISTOGRAM_BUCKETS: tuple[float, ...] = (
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)
RUN_STEP_BUCKETS: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0)
RUN_COST_BUCKETS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0)

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _json_default(value: Any) -> Any:
    enum_value = getattr(value, "value", None)
    if enum_value is not None and not callable(enum_value):
        return enum_value
    return str(value)


def _format_number(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value == int(value):
        return str(int(value))
    return repr(float(value))


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _format_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    parts = [
        f'{key}="{_escape_label_value(value)}"'
        for key, value in sorted(labels.items(), key=lambda item: (item[0] == "le", item[0]))
    ]
    return "{" + ",".join(parts) + "}"


def _validate_metric_name(name: str) -> None:
    if not isinstance(name, str) or not _METRIC_NAME_RE.match(name):
        raise ValueError(f"invalid Prometheus metric name: {name!r}")


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number, got bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} must be a number, got {type(value).__name__}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _canonical_labels(labels: Mapping[str, Any] | None) -> tuple[tuple[str, str], ...]:
    if labels is None:
        return ()
    if not isinstance(labels, Mapping):
        raise TypeError("labels must be a mapping")
    items: list[tuple[str, str]] = []
    for raw_key, raw_value in labels.items():
        if not isinstance(raw_key, str) or not _LABEL_NAME_RE.match(raw_key):
            raise ValueError(f"invalid label name: {raw_key!r}")
        if raw_key == "le" or raw_key.startswith("__"):
            raise ValueError(f"reserved label name: {raw_key!r}")
        if raw_value is None:
            raise ValueError(f"label {raw_key!r} must not be None")
        value: Any = raw_value
        enum_value = getattr(value, "value", None)
        if (
            enum_value is not None
            and not callable(enum_value)
            and not isinstance(value, (str, int, float, bool))
        ):
            value = enum_value
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            text = str(value)
        else:
            raise TypeError(f"label {raw_key!r} must be scalar, got {type(raw_value).__name__}")
        items.append((raw_key, text))
    items.sort(key=lambda item: item[0])
    return tuple(items)


@dataclass(frozen=True)
class _MetricDef:
    kind: str
    help_text: str
    buckets: tuple[float, ...] | None = None


@dataclass
class _HistogramState:
    counts: list[int]
    count: int = 0
    total: float = 0.0


class MetricsRegistry:
    """Thread-safe in-process metric registry with Prometheus text export."""

    def __init__(
        self,
        *,
        default_histogram_buckets: Sequence[float] = DEFAULT_HISTOGRAM_BUCKETS,
    ) -> None:
        self._lock = threading.RLock()
        self._default_buckets = self._validate_buckets(default_histogram_buckets)
        self._defs: dict[str, _MetricDef] = {}
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._histograms: dict[str, dict[tuple[tuple[str, str], ...], _HistogramState]] = {}

    @staticmethod
    def _validate_buckets(buckets: Sequence[float]) -> tuple[float, ...]:
        if isinstance(buckets, (str, bytes)):
            raise TypeError("buckets must be a sequence of numbers")
        values = tuple(_finite_number(bound, "bucket bound") for bound in buckets)
        if not values:
            raise ValueError("histogram buckets must not be empty")
        if any(later <= earlier for earlier, later in zip(values, values[1:], strict=False)):
            raise ValueError("histogram buckets must be strictly increasing")
        return values

    def _declare_locked(
        self,
        kind: str,
        name: str,
        help_text: str | None = None,
        buckets: Sequence[float] | None = None,
    ) -> None:
        _validate_metric_name(name)
        existing = self._defs.get(name)
        if existing is not None:
            if existing.kind != kind:
                raise ValueError(
                    f"metric {name!r} is already registered as a {existing.kind}, not {kind}"
                )
            return
        resolved_buckets: tuple[float, ...] | None = None
        if kind == "histogram":
            resolved_buckets = (
                self._validate_buckets(buckets) if buckets is not None else self._default_buckets
            )
        self._defs[name] = _MetricDef(kind, help_text or name, resolved_buckets)

    def _ensure_metric(
        self,
        kind: str,
        name: str,
        help_text: str | None = None,
        buckets: Sequence[float] | None = None,
    ) -> None:
        with self._lock:
            self._declare_locked(kind, name, help_text, buckets)

    def define_histogram(
        self,
        name: str,
        buckets: Sequence[float],
        help_text: str | None = None,
    ) -> None:
        resolved = self._validate_buckets(buckets)
        with self._lock:
            existing = self._defs.get(name)
            if existing is not None:
                if existing.kind != "histogram":
                    raise ValueError(f"metric {name!r} is already registered as a {existing.kind}")
                if existing.buckets != resolved:
                    raise ValueError(f"histogram {name!r} already has different buckets")
                return
            self._declare_locked("histogram", name, help_text, resolved)

    def inc(
        self,
        name: str,
        amount: int | float = 1.0,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> float:
        value = _finite_number(amount, "amount")
        if value < 0:
            raise ValueError("counters can only increase")
        key = _canonical_labels(labels)
        with self._lock:
            self._declare_locked("counter", name)
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + value
            return series[key]

    def set(
        self,
        name: str,
        value: int | float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> float:
        number = _finite_number(value, "value")
        key = _canonical_labels(labels)
        with self._lock:
            self._declare_locked("gauge", name)
            self._gauges.setdefault(name, {})[key] = number
            return number

    def observe(
        self,
        name: str,
        value: int | float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        number = _finite_number(value, "value")
        key = _canonical_labels(labels)
        with self._lock:
            self._declare_locked("histogram", name)
            definition = self._defs[name]
            buckets = definition.buckets or self._default_buckets
            series = self._histograms.setdefault(name, {})
            state = series.get(key)
            if state is None:
                state = _HistogramState(counts=[0] * len(buckets))
                series[key] = state
            index = bisect.bisect_left(buckets, number)
            if index < len(buckets):
                state.counts[index] += 1
            state.count += 1
            state.total += number

    def reset(self) -> None:
        with self._lock:
            self._defs.clear()
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()

    clear = reset

    # -- convenience helpers for the agent stack ---------------------------------

    def record_request(self, route_branch: str, task_type: str, outcome: str) -> None:
        self._ensure_metric(
            "counter",
            "ras_requests_total",
            "Total requests handled, by route branch, task type and outcome.",
        )
        self.inc(
            "ras_requests_total",
            labels={
                "route_branch": route_branch,
                "task_type": task_type,
                "outcome": outcome,
            },
        )

    def step(
        self,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float | None = None,
    ) -> None:
        self._ensure_metric("counter", "ras_steps_total", "Total agent steps executed.")
        self._ensure_metric("counter", "ras_tokens_in_total", "Total input tokens consumed.")
        self._ensure_metric("counter", "ras_tokens_out_total", "Total output tokens produced.")
        self._ensure_metric("counter", "ras_cost_usd_total", "Total model cost in USD.")
        self._ensure_metric(
            "histogram",
            "ras_step_latency_ms",
            "Agent step latency in milliseconds.",
            DEFAULT_HISTOGRAM_BUCKETS,
        )
        self.inc("ras_steps_total")
        self.inc("ras_tokens_in_total", _finite_number(tokens_in, "tokens_in"))
        self.inc("ras_tokens_out_total", _finite_number(tokens_out, "tokens_out"))
        self.inc("ras_cost_usd_total", _finite_number(cost_usd, "cost_usd"))
        if latency_ms is not None:
            self.observe("ras_step_latency_ms", latency_ms)

    def gate_decision(self, decision: str, check: str) -> None:
        self._ensure_metric(
            "counter",
            "ras_gate_decisions_total",
            "Policy gate decisions by outcome and check.",
        )
        self.inc(
            "ras_gate_decisions_total",
            labels={"decision": decision, "check": check},
        )

    def approval(self, decision: str) -> None:
        self._ensure_metric(
            "counter",
            "ras_approvals_total",
            "Human approval decisions.",
        )
        self.inc("ras_approvals_total", labels={"decision": decision})

    def tool_execution(self, tool: str, ok: bool, duration_ms: float) -> None:
        self._ensure_metric(
            "counter",
            "ras_tool_executions_total",
            "Tool executions by tool name and outcome.",
        )
        self._ensure_metric(
            "histogram",
            "ras_tool_duration_ms",
            "Tool execution latency in milliseconds.",
            DEFAULT_HISTOGRAM_BUCKETS,
        )
        self.inc(
            "ras_tool_executions_total",
            labels={"tool": tool, "outcome": "ok" if ok else "error"},
        )
        self.observe("ras_tool_duration_ms", duration_ms, labels={"tool": tool})

    def stop(self, reason: str, steps: int, cost_usd: float) -> None:
        self._ensure_metric("counter", "ras_stops_total", "Run stops by reason.")
        self._ensure_metric(
            "histogram",
            "ras_run_steps",
            "Steps executed per finished run.",
            RUN_STEP_BUCKETS,
        )
        self._ensure_metric(
            "histogram",
            "ras_run_cost_usd",
            "Cost in USD per finished run.",
            RUN_COST_BUCKETS,
        )
        self.inc("ras_stops_total", labels={"reason": reason})
        self.observe("ras_run_steps", steps)
        self.observe("ras_run_cost_usd", cost_usd)

    def guardrail(self, action: str, kind: str) -> None:
        self._ensure_metric(
            "counter",
            "ras_guardrail_actions_total",
            "Guardrail actions by action and guardrail kind.",
        )
        self.inc(
            "ras_guardrail_actions_total",
            labels={"action": action, "kind": kind},
        )

    def dlp_redactions(
        self,
        count: int | None = None,
        categories: Mapping[str, int] | None = None,
    ) -> None:
        self._ensure_metric(
            "counter",
            "ras_dlp_redactions_total",
            "Total DLP redactions applied.",
        )
        self._ensure_metric(
            "counter",
            "ras_dlp_redactions_by_category_total",
            "DLP redactions by category.",
        )
        if categories is not None and not isinstance(categories, Mapping):
            raise TypeError("categories must be a mapping")
        category_total = 0
        if categories is not None:
            for category, amount in categories.items():
                if not isinstance(category, str) or not category:
                    raise ValueError("category names must be non-empty strings")
                category_total += int(_finite_number(amount, "category count"))
        total = (
            int(_finite_number(count, "count"))
            if count is not None
            else (category_total if categories else 1)
        )
        if total < 0:
            raise ValueError("redaction count must not be negative")
        self.inc("ras_dlp_redactions_total", total)
        if categories:
            for category in sorted(categories):
                self.inc(
                    "ras_dlp_redactions_by_category_total",
                    categories[category],
                    labels={"category": category},
                )

    def semantic_cache(self, hit: bool) -> None:
        self._ensure_metric(
            "counter",
            "ras_semantic_cache_total",
            "Semantic cache lookups by result.",
        )
        self.inc(
            "ras_semantic_cache_total",
            labels={"result": "hit" if hit else "miss"},
        )

    def budget_decision(self, allowed: bool, code: str | None = None) -> None:
        self._ensure_metric(
            "counter",
            "ras_budget_decisions_total",
            "Budget checks by decision and reason code.",
        )
        self.inc(
            "ras_budget_decisions_total",
            labels={
                "decision": "allowed" if allowed else "denied",
                "code": code or "none",
            },
        )

    # -- exports -----------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters: list[dict[str, Any]] = []
            for name in sorted(self._counters):
                for key in sorted(self._counters[name]):
                    counters.append(
                        {
                            "name": name,
                            "labels": dict(key),
                            "value": self._counters[name][key],
                        }
                    )
            gauges: list[dict[str, Any]] = []
            for name in sorted(self._gauges):
                for key in sorted(self._gauges[name]):
                    gauges.append(
                        {
                            "name": name,
                            "labels": dict(key),
                            "value": self._gauges[name][key],
                        }
                    )
            histograms: list[dict[str, Any]] = []
            for name in sorted(self._histograms):
                definition = self._defs[name]
                buckets = definition.buckets or self._default_buckets
                for key in sorted(self._histograms[name]):
                    state = self._histograms[name][key]
                    bucket_rows: list[dict[str, Any]] = []
                    cumulative = 0
                    for bound, bucket_count in zip(buckets, state.counts, strict=True):
                        cumulative += bucket_count
                        bucket_rows.append({"le": _format_number(bound), "count": cumulative})
                    bucket_rows.append({"le": "+Inf", "count": state.count})
                    histograms.append(
                        {
                            "name": name,
                            "labels": dict(key),
                            "count": state.count,
                            "sum": state.total,
                            "buckets": bucket_rows,
                        }
                    )
            return {"counters": counters, "gauges": gauges, "histograms": histograms}

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._defs):
                definition = self._defs[name]
                lines.append(f"# HELP {name} {_escape_help(definition.help_text)}")
                lines.append(f"# TYPE {name} {definition.kind}")
                if definition.kind == "counter":
                    for key, value in sorted(self._counters.get(name, {}).items()):
                        labels = dict(key)
                        lines.append(f"{name}{_format_labels(labels)} {_format_number(value)}")
                elif definition.kind == "gauge":
                    for key, value in sorted(self._gauges.get(name, {}).items()):
                        labels = dict(key)
                        lines.append(f"{name}{_format_labels(labels)} {_format_number(value)}")
                else:
                    buckets = definition.buckets or self._default_buckets
                    for key, state in sorted(self._histograms.get(name, {}).items()):
                        base_labels = dict(key)
                        cumulative = 0
                        for bound, bucket_count in zip(buckets, state.counts, strict=True):
                            cumulative += bucket_count
                            bucket_labels = {**base_labels, "le": _format_number(bound)}
                            lines.append(
                                f"{name}_bucket{_format_labels(bucket_labels)} {cumulative}"
                            )
                        inf_labels = {**base_labels, "le": "+Inf"}
                        lines.append(f"{name}_bucket{_format_labels(inf_labels)} {state.count}")
                        lines.append(
                            f"{name}_sum{_format_labels(base_labels)} {_format_number(state.total)}"
                        )
                        lines.append(f"{name}_count{_format_labels(base_labels)} {state.count}")
        if not lines:
            return ""
        return "\n".join(lines) + "\n"


# -- structured JSON logging -----------------------------------------------------


class JsonFormatter(logging.Formatter):
    """Render log records as one-line JSON objects."""

    def __init__(
        self,
        *,
        redactor: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self._redactor = redactor

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", None)
        if event is None:
            event = record.getMessage()
        elif not isinstance(event, str):
            event = str(event)

        ts = datetime.fromtimestamp(record.created, UTC).isoformat()
        fields: dict[str, Any] = {}
        fields.update(get_log_context())
        extras = _record_extras(record)
        fields.update(extras)
        record_fields = getattr(record, "fields", None)
        if isinstance(record_fields, Mapping):
            fields.update(record_fields)

        payload: dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "event": event,
            "logger": record.name,
        }
        for key, value in fields.items():
            if key in payload:
                continue
            payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = record.stack_info

        if self._redactor is not None:
            redacted = self._redactor(dict(payload))
            if not isinstance(redacted, Mapping):
                raise TypeError("redactor must return a mapping")
            payload = dict(redacted)

        return json.dumps(
            payload,
            default=_json_default,
            sort_keys=True,
            ensure_ascii=False,
        )


_STANDARD_RECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
        "event",
        "fields",
    }
)


def _record_extras(record: logging.LogRecord) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
    }


_LOG_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("ras_log_context", default=None)


def set_log_context(**fields: Any) -> Token[dict[str, Any] | None]:
    """Merge fields into the per-thread/per-task logging context."""
    current = get_log_context()
    current.update(fields)
    return _LOG_CONTEXT.set(current)


def clear_log_context() -> None:
    _LOG_CONTEXT.set(None)


def get_log_context() -> dict[str, Any]:
    return dict(_LOG_CONTEXT.get() or {})


def configure_json_logging(
    level: int | str = logging.INFO,
    stream: TextIO | None = None,
    *,
    logger_name: str | None = None,
    redactor: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
) -> logging.Logger:
    """Install a single JSON stream handler on the root or a named logger."""
    if isinstance(level, str):
        mapping = logging.getLevelNamesMapping()
        resolved_level = mapping.get(level.upper())
        if resolved_level is None:
            raise ValueError(f"unknown logging level: {level!r}")
    else:
        resolved_level = int(level)
    target = logging.getLogger(logger_name) if logger_name else logging.getLogger()
    for handler in list(target.handlers):
        target.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter(redactor=redactor))
    handler.setLevel(resolved_level)
    target.addHandler(handler)
    target.setLevel(resolved_level)
    if logger_name:
        target.propagate = False
    return target


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Emit a structured log event with arbitrary context fields."""
    if not logger.isEnabledFor(logging.INFO):
        return
    logger.info(event, extra={"event": event, "fields": fields})


# -- trace summarization ---------------------------------------------------------


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _event_number(event: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    raw = event.get(key, default)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _event_int(event: Mapping[str, Any], key: str, default: int = 0) -> int:
    return int(_event_number(event, key, float(default)))


def _event_label(event: Mapping[str, Any], key: str, default: str = "unknown") -> str:
    raw = event.get(key)
    if isinstance(raw, str) and raw:
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return str(raw)
    return default


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "total": 0.0, "max": 0.0, "avg": 0.0}
    total = float(sum(values))
    return {
        "count": len(values),
        "total": total,
        "max": float(max(values)),
        "avg": round(total / len(values), 6),
    }


def summarize_events(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics from canonical trace events, tolerating malformed rows."""
    event_counts: Counter[str] = Counter()
    route_branches: Counter[str] = Counter()
    task_types: Counter[str] = Counter()
    gate_decisions: Counter[str] = Counter()
    gate_checks: Counter[str] = Counter()
    approval_decisions: Counter[str] = Counter()
    tool_by_name: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    run_ids: set[str] = set()
    run_started_count = 0
    route_latencies: list[float] = []
    tool_latencies: list[float] = []
    usage = {"tokens_in": 0.0, "tokens_out": 0.0, "cache_read": 0.0, "cost": 0.0}
    stop_totals = {"tokens_in": 0.0, "tokens_out": 0.0, "cache_read": 0.0, "cost": 0.0}
    stop_has_usage = False
    steps_started = 0
    stop_steps = 0
    model_calls = 0
    approvals_requested = 0
    tool_total = 0
    tool_ok = 0

    for raw_event in events or []:
        if not isinstance(raw_event, Mapping):
            continue
        name = raw_event.get("event")
        if not isinstance(name, str) or not name:
            continue
        event_counts[name] += 1
        run_id = raw_event.get("run_id")
        if isinstance(run_id, str) and run_id:
            run_ids.add(run_id)

        if name == "run_started":
            run_started_count += 1
        elif name == "route_decided":
            route_branches[_event_label(raw_event, "branch")] += 1
            task_types[_event_label(raw_event, "task_type")] += 1
            if "latency_ms" in raw_event:
                route_latencies.append(_event_number(raw_event, "latency_ms"))
        elif name == "step_started":
            steps_started += 1
        elif name == "model_proposed":
            model_calls += 1
            usage_raw = _mapping(raw_event.get("usage"))
            if usage_raw:
                usage["tokens_in"] += _event_number(usage_raw, "tokens_in")
                usage["tokens_out"] += _event_number(usage_raw, "tokens_out")
                usage["cache_read"] += _event_number(
                    usage_raw, "cache_read_tokens"
                ) + _event_number(usage_raw, "cache_read")
                usage["cost"] += _event_number(usage_raw, "cost_usd")
        elif name == "gate_decided":
            gate_decisions[_event_label(raw_event, "decision")] += 1
            gate_checks[_event_label(raw_event, "check")] += 1
        elif name == "approval_requested":
            approvals_requested += 1
        elif name == "approval_decided":
            approval_decisions[_event_label(raw_event, "decision")] += 1
        elif name == "tool_executed":
            tool_total += 1
            if raw_event.get("ok") is True:
                tool_ok += 1
            tool_by_name[_event_label(raw_event, "tool")] += 1
            if "duration_ms" in raw_event:
                tool_latencies.append(_event_number(raw_event, "duration_ms"))
        elif name == "stop":
            stop_reasons[_event_label(raw_event, "reason")] += 1
            stop_steps += _event_int(raw_event, "steps")
            if any(key in raw_event for key in ("tokens_in", "tokens_out", "cost_usd")):
                stop_has_usage = True
            stop_totals["tokens_in"] += _event_number(raw_event, "tokens_in")
            stop_totals["tokens_out"] += _event_number(raw_event, "tokens_out")
            stop_totals["cache_read"] += _event_number(
                raw_event, "cache_read_tokens"
            ) + _event_number(raw_event, "cache_read")
            stop_totals["cost"] += _event_number(raw_event, "cost_usd")

    totals = stop_totals if stop_has_usage else usage
    tokens_in = int(round(totals["tokens_in"]))
    tokens_out = int(round(totals["tokens_out"]))
    cache_read_tokens = int(round(totals["cache_read"]))
    steps = steps_started if steps_started else stop_steps

    return {
        "event_counts": _sorted_counts(event_counts),
        "run_count": len(run_ids) if run_ids else run_started_count,
        "route_branches": _sorted_counts(route_branches),
        "task_types": _sorted_counts(task_types),
        "steps": steps,
        "model_calls": model_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cache_read_tokens": cache_read_tokens,
        "total_tokens": tokens_in + tokens_out,
        "cost_usd": round(totals["cost"], 12),
        "latency_ms": {
            "route": _stats(route_latencies),
            "tool": _stats(tool_latencies),
        },
        "gate_decisions": _sorted_counts(gate_decisions),
        "gate_checks": _sorted_counts(gate_checks),
        "approvals_requested": approvals_requested,
        "approvals": _sorted_counts(approval_decisions),
        "tool_executions": {
            "total": tool_total,
            "ok": tool_ok,
            "failed": tool_total - tool_ok,
            "by_tool": _sorted_counts(tool_by_name),
        },
        "stop_reasons": _sorted_counts(stop_reasons),
    }


def render_trace_metrics(events: Sequence[Mapping[str, Any]]) -> str:
    """Render trace summary counts as Prometheus text exposition."""
    summary = summarize_events(events)
    registry = MetricsRegistry()
    registry._ensure_metric("gauge", "ras_trace_runs", "Runs in the summarized trace.")
    registry._ensure_metric("gauge", "ras_trace_steps", "Steps in the summarized trace.")
    registry._ensure_metric(
        "gauge", "ras_trace_model_calls", "Model calls in the summarized trace."
    )
    registry._ensure_metric("gauge", "ras_trace_tokens", "Token counts in the summarized trace.")
    registry._ensure_metric(
        "gauge", "ras_trace_cost_usd", "Model cost in USD in the summarized trace."
    )
    registry._ensure_metric(
        "gauge", "ras_trace_latency_ms", "Latency stats in the summarized trace."
    )
    registry._ensure_metric(
        "counter", "ras_trace_gate_decisions_total", "Gate decisions in the trace."
    )
    registry._ensure_metric(
        "counter", "ras_trace_approvals_total", "Approval decisions in the trace."
    )
    registry._ensure_metric(
        "counter", "ras_trace_tool_executions_total", "Tool executions in the trace."
    )
    registry._ensure_metric("counter", "ras_trace_stop_reasons_total", "Stop reasons in the trace.")

    registry.set("ras_trace_runs", summary["run_count"])
    registry.set("ras_trace_steps", summary["steps"])
    registry.set("ras_trace_model_calls", summary["model_calls"])
    registry.set("ras_trace_tokens", summary["tokens_in"], labels={"kind": "in"})
    registry.set("ras_trace_tokens", summary["tokens_out"], labels={"kind": "out"})
    registry.set("ras_trace_tokens", summary["cache_read_tokens"], labels={"kind": "cache_read"})
    registry.set("ras_trace_tokens", summary["total_tokens"], labels={"kind": "total"})
    registry.set("ras_trace_cost_usd", summary["cost_usd"])
    for scope in ("route", "tool"):
        stats = summary["latency_ms"][scope]
        for stat in ("avg", "max", "total"):
            registry.set(
                "ras_trace_latency_ms",
                stats[stat],
                labels={"scope": scope, "stat": stat},
            )
    for decision, count in summary["gate_decisions"].items():
        registry.inc("ras_trace_gate_decisions_total", count, labels={"decision": decision})
    for decision, count in summary["approvals"].items():
        registry.inc("ras_trace_approvals_total", count, labels={"decision": decision})
    for tool, count in summary["tool_executions"]["by_tool"].items():
        registry.inc("ras_trace_tool_executions_total", count, labels={"tool": tool})
    for reason, count in summary["stop_reasons"].items():
        registry.inc("ras_trace_stop_reasons_total", count, labels={"reason": reason})
    return registry.render_prometheus()


# -- file export and health ------------------------------------------------------


def _atomic_write_text(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target


def write_prometheus_file(registry: MetricsRegistry, path: str | Path) -> Path:
    """Atomically write the registry's Prometheus exposition to ``path``."""
    return _atomic_write_text(path, registry.render_prometheus())


def health_payload(
    run_store_ok: bool,
    commerce_ok: bool | None = None,
    details: Mapping[str, Any] | None = None,
    *,
    ts: datetime | None = None,
) -> dict[str, Any]:
    """Build a structured health response from dependency checks."""
    if not run_store_ok:
        status = "unhealthy"
    elif commerce_ok is False:
        status = "degraded"
    else:
        status = "ok"
    timestamp = ts if ts is not None else datetime.now(UTC)
    return {
        "status": status,
        "checks": {"run_store": bool(run_store_ok), "commerce": commerce_ok},
        "details": dict(details) if details else {},
        "ts": timestamp.astimezone(UTC).isoformat(),
    }


# -- OpenTelemetry-shaped in-memory spans ---------------------------------------


@dataclass
class Span:
    name: str
    span_id: str
    trace_id: str
    parent_id: str | None
    start_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    end_ms: float | None = None
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.end_ms is None:
            return None
        return self.end_ms - self.start_ms

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, status: str, error: str | None = None) -> None:
        if status not in ("ok", "error"):
            raise ValueError(f"invalid span status: {status!r}")
        self.status = status
        if error is not None:
            self.error = error
        elif status == "ok":
            self.error = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_id": self.parent_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
            "status": self.status,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


class SpanRecorder:
    """In-memory span recorder with nested context-manager spans and JSONL export."""

    def __init__(self, *, clock_ms: Callable[[], float] | None = None) -> None:
        if clock_ms is None:
            clock_ms = lambda: time.time() * 1000.0  # noqa: E731
        self._clock_ms = clock_ms
        self._lock = threading.Lock()
        self._spans: list[Span] = []
        self._current: ContextVar[Span | None] = ContextVar(
            f"ras_current_span_{id(self)}", default=None
        )

    def _next_id(self) -> str:
        return uuid.uuid4().hex[:16]

    def _now_ms(self) -> float:
        return float(self._clock_ms())

    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        parent_id: str | None = None,
    ) -> Span:
        current = self._current.get()
        if trace_id is None:
            trace_id = current.trace_id if current is not None else uuid.uuid4().hex
        if parent_id is None and current is not None and current.trace_id == trace_id:
            parent_id = current.span_id
        span = Span(
            name=name,
            span_id=self._next_id(),
            trace_id=trace_id,
            parent_id=parent_id,
            start_ms=self._now_ms(),
            attributes=dict(attributes) if attributes is not None else {},
        )
        with self._lock:
            self._spans.append(span)
        return span

    def end_span(
        self,
        span: Span,
        *,
        status: str | None = None,
        error: str | None = None,
    ) -> Span:
        with self._lock:
            if span.end_ms is None:
                span.end_ms = self._now_ms()
            if status is not None:
                span.set_status(status, error)
            elif error is not None:
                span.set_status("error", error)
        return span

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        parent_id: str | None = None,
    ) -> Iterator[Span]:
        span = self.start_span(name, attributes=attributes, trace_id=trace_id, parent_id=parent_id)
        token = self._current.set(span)
        try:
            yield span
        except BaseException as exc:
            self.end_span(span, status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.end_span(span)
        finally:
            self._current.reset(token)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            spans = sorted(self._spans, key=lambda span: span.start_ms)
            return [span.to_dict() for span in spans]

    def export_jsonl(self, path: str | Path) -> Path:
        lines = [
            json.dumps(span, default=_json_default, sort_keys=True) for span in self.snapshot()
        ]
        content = "\n".join(lines) + ("\n" if lines else "")
        return _atomic_write_text(path, content)

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()

