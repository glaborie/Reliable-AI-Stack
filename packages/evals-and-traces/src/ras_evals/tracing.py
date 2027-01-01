from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

logger = logging.getLogger(__name__)
MAX_RECENT_TURNS = 3

EVENT_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    "run_started": frozenset({"request_id", "actor_id", "goal", "mode", "route"}),
    "route_decided": frozenset(
        {"branch", "task_type", "method", "rule_id", "confidence", "latency_ms"}
    ),
    "step_started": frozenset({"step", "ctx_hash", "prefix_hash", "context_tokens"}),
    "context_built": frozenset({"step", "recent_turns"}),
    "model_proposed": frozenset({"step", "model", "proposals", "text", "usage"}),
    "gate_decided": frozenset({"step", "proposal_id", "decision", "check", "reason"}),
    "approval_requested": frozenset({"approval_id", "action_hash", "display", "expires_at"}),
    "approval_decided": frozenset({"approval_id", "decision", "approver_id"}),
    "tool_executed": frozenset(
        {
            "step",
            "proposal_id",
            "tool",
            "ok",
            "truncated",
            "duration_ms",
            "result_summary",
        }
    ),
    "guardrail_decided": frozenset({"stage", "action", "code", "finding_count"}),
    "dlp_redacted": frozenset({"stage", "categories", "count"}),
    "stop": frozenset(
        {
            "reason",
            "detail",
            "steps",
            "tokens_in",
            "tokens_out",
            "cache_read_tokens",
            "cost_usd",
        }
    ),
}

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)bearer\s+\S+"),
    re.compile(r"(?i)(api[_-]?key|password|secret)\s*[=:]\s*\S+"),
)


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    return str(value)


class TraceWriter:
    def __init__(self, trace_dir: str | Path, run_id: str) -> None:
        self.trace_dir = Path(trace_dir)
        self.run_id = run_id
        self.path = self.trace_dir / f"{run_id}.jsonl"
        self._fp: TextIO | None = None
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("a", encoding="utf-8")
        except OSError:
            logger.exception("failed to open canonical trace at %s", self.path)
            self._fp = None

    @property
    def enabled(self) -> bool:
        return self._fp is not None

    def emit(self, event: str, **fields: Any) -> None:
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event": event,
        }
        record.update(fields)
        errors = validate_event(record)
        if errors:
            raise ValueError(f"invalid trace event: {'; '.join(errors)}")
        if self._fp is None:
            return
        self._fp.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def sanitize_result_summary(summary: str) -> str:
    cleaned = " ".join(summary.split())
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[redacted]", cleaned)
    return cleaned[:200]


def validate_event(event: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    name = event.get("event")
    if not isinstance(name, str) or name not in EVENT_REQUIRED_FIELDS:
        errors.append(f"unknown event type: {name!r}")
        return errors
    for field in ("ts", "run_id", "event", *sorted(EVENT_REQUIRED_FIELDS[name])):
        if field not in event:
            errors.append(f"{name}: missing field {field}")
    ts = event.get("ts")
    if not isinstance(ts, str):
        errors.append(f"{name}: ts must be an ISO string")
    else:
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            errors.append(f"{name}: ts is not ISO-8601")
    if not isinstance(event.get("run_id"), str) or not event.get("run_id"):
        errors.append(f"{name}: run_id must be a non-empty string")
    if name == "tool_executed":
        summary = event.get("result_summary")
        if not isinstance(summary, str):
            errors.append("tool_executed: result_summary must be a string")
        else:
            if len(summary) > 200:
                errors.append("tool_executed: result_summary too long")
            for pattern in _SECRET_PATTERNS:
                if pattern.search(summary):
                    errors.append("tool_executed: result_summary contains a secret")
                    break
    return errors
