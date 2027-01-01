from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .state import (
    DEFAULT_ACTORS,
    ActorRecord,
    ApprovalRecord,
    LedgerRecord,
    MemoryKind,
    MemoryRecord,
    RunRecord,
    RunRequestConflict,
    StepRecord,
    build_memory_record,
    memory_matches,
    validate_memory,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, actor_id TEXT NOT NULL,
  goal TEXT NOT NULL, route_json TEXT NOT NULL, status TEXT NOT NULL,
  stop_reason TEXT, started_at TEXT NOT NULL, ended_at TEXT,
  tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS steps (
  run_id TEXT NOT NULL, step_no INTEGER NOT NULL, ctx_hash TEXT, prefix_hash TEXT,
  proposals_json TEXT, gate_json TEXT, results_json TEXT,
  tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0,
  created_at TEXT NOT NULL, cache_read_tokens INTEGER DEFAULT 0,
  PRIMARY KEY (run_id, step_no)
);
CREATE TABLE IF NOT EXISTS ledger (
  idempotency_key TEXT PRIMARY KEY,
  request_id TEXT NOT NULL, run_id TEXT NOT NULL, step_no INTEGER,
  tool TEXT NOT NULL, target_id TEXT NOT NULL, amount_cents INTEGER,
  payload_hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending','succeeded','failed')),
  response_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
  approval_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, action_hash TEXT NOT NULL,
  display TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending','approved','denied','expired')),
  requested_at TEXT NOT NULL, expires_at TEXT NOT NULL, approver_id TEXT, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS memories (
  memory_id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('episodic','semantic')),
  subject_id TEXT NOT NULL, content TEXT NOT NULL, provenance TEXT NOT NULL,
  created_at TEXT NOT NULL, UNIQUE(kind, subject_id, content)
);
CREATE TABLE IF NOT EXISTS actors (
  actor_id TEXT PRIMARY KEY, role TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_actor_id ON runs(actor_id);
CREATE INDEX IF NOT EXISTS idx_steps_created_at ON steps(created_at);
"""


class SQLiteStateStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = self._connect()
        with self._transaction() as connection:
            connection.executescript(_SCHEMA)
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(steps)").fetchall()
            }
            if "cache_read_tokens" not in columns:
                connection.execute(
                    "ALTER TABLE steps ADD COLUMN cache_read_tokens INTEGER DEFAULT 0"
                )
            for actor in DEFAULT_ACTORS:
                connection.execute(
                    "INSERT OR IGNORE INTO actors (actor_id, role) VALUES (?, ?)",
                    (actor.actor_id, actor.role),
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path, check_same_thread=False, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._connection as connection:
            yield connection

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._connection

    def save_ledger(self, record: LedgerRecord) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO ledger (idempotency_key, request_id, run_id, step_no, tool, "
                "target_id, amount_cents, payload_hash, status, response_json, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(idempotency_key) DO UPDATE SET request_id=excluded.request_id, "
                "run_id=excluded.run_id, step_no=excluded.step_no, tool=excluded.tool, "
                "target_id=excluded.target_id, amount_cents=excluded.amount_cents, "
                "payload_hash=excluded.payload_hash, status=excluded.status, "
                "response_json=excluded.response_json, created_at=excluded.created_at, "
                "updated_at=excluded.updated_at",
                (
                    record.idempotency_key,
                    record.request_id,
                    record.run_id,
                    record.step_no,
                    record.tool,
                    record.target_id,
                    record.amount_cents,
                    record.payload_hash,
                    record.status,
                    _json(record.response_json),
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )

    def get_ledger(self, idempotency_key: str) -> LedgerRecord | None:
        with self._reader() as connection:
            row = connection.execute(
                "SELECT * FROM ledger WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
        return _ledger_from_row(row) if row is not None else None

    def ledger_entries(self) -> list[LedgerRecord]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT * FROM ledger ORDER BY created_at, idempotency_key"
            ).fetchall()
        return [_ledger_from_row(row) for row in rows]

    def save_approval(self, record: ApprovalRecord) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO approvals (approval_id, run_id, action_hash, display, status, "
                "requested_at, expires_at, approver_id, decided_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(approval_id) DO UPDATE SET run_id=excluded.run_id, "
                "action_hash=excluded.action_hash, display=excluded.display, "
                "status=excluded.status, requested_at=excluded.requested_at, "
                "expires_at=excluded.expires_at, approver_id=excluded.approver_id, "
                "decided_at=excluded.decided_at",
                (
                    record.approval_id,
                    record.run_id,
                    record.action_hash,
                    record.display,
                    record.status,
                    record.requested_at.isoformat(),
                    record.expires_at.isoformat(),
                    record.approver_id,
                    record.decided_at.isoformat() if record.decided_at else None,
                ),
            )

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._reader() as connection:
            row = connection.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return _approval_from_row(row) if row is not None else None

    def approvals_for_run(self, run_id: str) -> list[ApprovalRecord]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT * FROM approvals WHERE run_id = ? ORDER BY requested_at, approval_id",
                (run_id,),
            ).fetchall()
        return [_approval_from_row(row) for row in rows]

    def save_run(self, record: RunRecord) -> None:
        try:
            with self._transaction() as connection:
                connection.execute(
                    "INSERT INTO runs (run_id, request_id, actor_id, goal, route_json, status, "
                    "stop_reason, started_at, ended_at, tokens_in, tokens_out, cost_usd) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(run_id) DO UPDATE SET request_id=excluded.request_id, "
                    "actor_id=excluded.actor_id, goal=excluded.goal, "
                    "route_json=excluded.route_json, status=excluded.status, "
                    "stop_reason=excluded.stop_reason, started_at=excluded.started_at, "
                    "ended_at=excluded.ended_at, tokens_in=excluded.tokens_in, "
                    "tokens_out=excluded.tokens_out, cost_usd=excluded.cost_usd",
                    (
                        record.run_id,
                        record.request_id,
                        record.actor_id,
                        record.goal,
                        json.dumps(record.route_json, sort_keys=True),
                        record.status,
                        record.stop_reason,
                        record.started_at.isoformat(),
                        record.ended_at.isoformat() if record.ended_at else None,
                        record.tokens_in,
                        record.tokens_out,
                        float(record.cost_usd),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if "runs.request_id" in str(exc):
                raise RunRequestConflict(f"request_id already exists: {record.request_id}") from exc
            raise

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._reader() as connection:
            row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run_from_row(row) if row is not None else None

    def get_run_by_request(self, request_id: str) -> RunRecord | None:
        with self._reader() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE request_id = ?", (request_id,)
            ).fetchone()
        return _run_from_row(row) if row is not None else None

    def list_runs(self, status: str | None = None) -> list[RunRecord]:
        with self._reader() as connection:
            if status is None:
                rows = connection.execute("SELECT * FROM runs ORDER BY started_at").fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY started_at", (status,)
                ).fetchall()
        return [_run_from_row(row) for row in rows]

    def save_step(self, step: StepRecord) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO steps (run_id, step_no, ctx_hash, prefix_hash, proposals_json, "
                "gate_json, results_json, tokens_in, tokens_out, cost_usd, created_at, "
                "cache_read_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id, step_no) DO UPDATE SET ctx_hash=excluded.ctx_hash, "
                "prefix_hash=excluded.prefix_hash, proposals_json=excluded.proposals_json, "
                "gate_json=excluded.gate_json, results_json=excluded.results_json, "
                "tokens_in=excluded.tokens_in, tokens_out=excluded.tokens_out, "
                "cost_usd=excluded.cost_usd, created_at=excluded.created_at, "
                "cache_read_tokens=excluded.cache_read_tokens",
                (
                    step.run_id,
                    step.step_no,
                    step.ctx_hash,
                    step.prefix_hash,
                    json.dumps(
                        [proposal.model_dump(mode="json") for proposal in step.proposals],
                        sort_keys=True,
                    ),
                    json.dumps(
                        [gate.model_dump(mode="json") for gate in step.gate_decisions],
                        sort_keys=True,
                    ),
                    json.dumps(
                        [result.model_dump(mode="json") for result in step.results],
                        sort_keys=True,
                    ),
                    step.tokens_in,
                    step.tokens_out,
                    float(step.cost_usd),
                    step.created_at.isoformat(),
                    step.cache_read_tokens,
                ),
            )

    def steps_for(self, run_id: str) -> list[StepRecord]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_no", (run_id,)
            ).fetchall()
        return [_step_from_row(row) for row in rows]

    def write_proposal_count(
        self,
        actor_id: str,
        since: datetime,
        tools: frozenset[str],
        *,
        exclude: tuple[str, str] | None = None,
    ) -> int:
        if not tools:
            return 0
        placeholders = ", ".join("?" for _ in tools)
        query = (
            "SELECT COUNT(*) AS count FROM steps "
            "JOIN runs ON runs.run_id = steps.run_id "
            "JOIN json_each(COALESCE(steps.proposals_json, '[]')) AS proposal "
            "WHERE runs.actor_id = ? AND steps.created_at >= ? "
            f"AND json_extract(proposal.value, '$.tool') IN ({placeholders})"
        )
        params: list[Any] = [actor_id, since.isoformat(), *sorted(tools)]
        if exclude is not None:
            query += (
                " AND NOT (steps.run_id = ? AND json_extract(proposal.value, '$.id') = ?)"
            )
            params.extend(exclude)
        with self._reader() as connection:
            row = connection.execute(query, params).fetchone()
        return int(row["count"]) if row is not None else 0

    def add_memory(
        self,
        *,
        kind: MemoryKind,
        subject_id: str,
        content: str,
        provenance: str,
        created_at: datetime | None = None,
    ) -> MemoryRecord:
        normalized = validate_memory(kind, content)
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE kind = ? AND subject_id = ?",
                (kind, subject_id),
            ).fetchall()
            for row in rows:
                existing = _memory_from_row(row)
                if memory_matches(
                    existing,
                    kind=kind,
                    subject_id=subject_id,
                    normalized_content=normalized,
                ):
                    return existing
            record = build_memory_record(
                kind=kind,
                subject_id=subject_id,
                content=content,
                provenance=provenance,
                created_at=created_at,
            )
            connection.execute(
                "INSERT INTO memories (memory_id, kind, subject_id, content, provenance, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.memory_id,
                    record.kind,
                    record.subject_id,
                    record.content,
                    record.provenance,
                    record.created_at.isoformat(),
                ),
            )
        return record

    def memories_for_actor(self, subject_id: str, limit: int = 5) -> list[MemoryRecord]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE subject_id = ? "
                "ORDER BY created_at DESC, memory_id DESC LIMIT ?",
                (subject_id, limit),
            ).fetchall()
        return [_memory_from_row(row) for row in rows]

    def all_memories(self) -> list[MemoryRecord]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT * FROM memories ORDER BY created_at, memory_id"
            ).fetchall()
        return [_memory_from_row(row) for row in rows]

    def save_actor(self, record: ActorRecord) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO actors (actor_id, role) VALUES (?, ?) "
                "ON CONFLICT(actor_id) DO UPDATE SET role=excluded.role",
                (record.actor_id, record.role),
            )

    def get_actor(self, actor_id: str) -> ActorRecord | None:
        with self._reader() as connection:
            row = connection.execute(
                "SELECT actor_id, role FROM actors WHERE actor_id = ?", (actor_id,)
            ).fetchone()
        return _actor_from_row(row) if row is not None else None


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True)


def _ledger_from_row(row: sqlite3.Row) -> LedgerRecord:
    response = row["response_json"]
    return LedgerRecord.model_validate(
        {
            "idempotency_key": row["idempotency_key"],
            "request_id": row["request_id"],
            "run_id": row["run_id"],
            "step_no": row["step_no"],
            "tool": row["tool"],
            "target_id": row["target_id"],
            "amount_cents": row["amount_cents"],
            "payload_hash": row["payload_hash"],
            "status": row["status"],
            "response_json": json.loads(response) if response is not None else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    )


def _approval_from_row(row: sqlite3.Row) -> ApprovalRecord:
    return ApprovalRecord.model_validate(
        {
            "approval_id": row["approval_id"],
            "run_id": row["run_id"],
            "action_hash": row["action_hash"],
            "display": row["display"],
            "status": row["status"],
            "requested_at": row["requested_at"],
            "expires_at": row["expires_at"],
            "approver_id": row["approver_id"],
            "decided_at": row["decided_at"],
        }
    )


def _run_from_row(row: sqlite3.Row) -> RunRecord:
    return RunRecord.model_validate(
        {
            "run_id": row["run_id"],
            "request_id": row["request_id"],
            "actor_id": row["actor_id"],
            "goal": row["goal"],
            "route_json": json.loads(row["route_json"]),
            "status": row["status"],
            "stop_reason": row["stop_reason"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "tokens_in": row["tokens_in"],
            "tokens_out": row["tokens_out"],
            "cost_usd": Decimal(str(row["cost_usd"] or 0)),
        }
    )


def _step_from_row(row: sqlite3.Row) -> StepRecord:
    return StepRecord.model_validate(
        {
            "run_id": row["run_id"],
            "step_no": row["step_no"],
            "ctx_hash": row["ctx_hash"] or "",
            "prefix_hash": row["prefix_hash"] or "",
            "proposals": json.loads(row["proposals_json"] or "[]"),
            "results": json.loads(row["results_json"] or "[]"),
            "gate_decisions": json.loads(row["gate_json"] or "[]"),
            "tokens_in": row["tokens_in"] or 0,
            "tokens_out": row["tokens_out"] or 0,
            "cost_usd": Decimal(str(row["cost_usd"] or 0)),
            "created_at": row["created_at"],
            "cache_read_tokens": row["cache_read_tokens"] or 0,
        }
    )


def _memory_from_row(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord.model_validate(
        {
            "memory_id": row["memory_id"],
            "kind": row["kind"],
            "subject_id": row["subject_id"],
            "content": row["content"],
            "provenance": row["provenance"],
            "created_at": row["created_at"],
        }
    )


def _actor_from_row(row: sqlite3.Row) -> ActorRecord:
    return ActorRecord.model_validate(
        {
            "actor_id": row["actor_id"],
            "role": row["role"],
        }
    )
