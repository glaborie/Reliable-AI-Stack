"""Persistent per-actor/tenant/global budgets for cost, tokens, and request counts.

Self-contained module: no environment reads; callers supply policy and storage path.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

_ZERO = Decimal("0")
ScopeKey = tuple[str, str, str, str]  # (scope_type, scope_id, period, period_start)


@dataclass(frozen=True, slots=True)
class BudgetLimit:
    cost_usd: Decimal | None = None
    tokens: int | None = None
    requests: int | None = None

    def __post_init__(self) -> None:
        if self.cost_usd is not None and self.cost_usd < 0:
            raise ValueError("cost_usd limit must be non-negative")
        if self.tokens is not None and self.tokens < 0:
            raise ValueError("tokens limit must be non-negative")
        if self.requests is not None and self.requests < 0:
            raise ValueError("requests limit must be non-negative")


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    actor_daily: BudgetLimit
    actor_monthly: BudgetLimit
    tenant_daily: BudgetLimit
    tenant_monthly: BudgetLimit
    global_daily: BudgetLimit | None = None
    global_monthly: BudgetLimit | None = None


@dataclass(frozen=True, slots=True)
class BudgetRequest:
    actor_id: str
    tenant_id: str
    cost_usd: Decimal = _ZERO
    tokens: int = 0


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    allowed: bool
    code: str | None
    remaining: dict[str, str | int | None]


@dataclass(frozen=True, slots=True)
class BudgetUsage:
    scope_type: str
    scope_id: str
    period: str
    period_start: str
    cost_usd: Decimal = _ZERO
    tokens: int = 0
    requests: int = 0


@dataclass(frozen=True, slots=True)
class _Window:
    scope_type: str
    scope_id: str
    period: str
    period_start: str
    limit: BudgetLimit

    @property
    def key(self) -> ScopeKey:
        return (self.scope_type, self.scope_id, self.period, self.period_start)


@dataclass(slots=True)
class _UsageRow:
    cost_usd: Decimal = _ZERO
    tokens: int = 0
    requests: int = 0


@dataclass(frozen=True, slots=True)
class _Delta:
    cost_usd: Decimal
    tokens: int
    requests: int


def _utc_periods(now: datetime | float | None) -> tuple[str, str]:
    if now is None:
        moment = datetime.now(UTC)
    elif isinstance(now, datetime):
        moment = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
        moment = moment.astimezone(UTC)
    else:
        moment = datetime.fromtimestamp(now, UTC)
    return moment.strftime("%Y-%m-%d"), moment.strftime("%Y-%m")


def _to_decimal(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _windows(
    policy: BudgetPolicy,
    actor_id: str,
    tenant_id: str,
    now: datetime | float | None,
) -> list[_Window]:
    day, month = _utc_periods(now)
    windows = [
        _Window("actor", actor_id, "day", day, policy.actor_daily),
        _Window("actor", actor_id, "month", month, policy.actor_monthly),
        _Window("tenant", tenant_id, "day", day, policy.tenant_daily),
        _Window("tenant", tenant_id, "month", month, policy.tenant_monthly),
    ]
    if policy.global_daily is not None or policy.global_monthly is not None:
        windows.append(
            _Window("global", "global", "day", day, policy.global_daily or BudgetLimit())
        )
        windows.append(
            _Window("global", "global", "month", month, policy.global_monthly or BudgetLimit())
        )
    return windows


def _decide(
    windows: list[_Window],
    existing: Mapping[ScopeKey, _UsageRow],
    delta: _Delta,
) -> BudgetDecision:
    remaining: dict[str, str | int | None] = {}
    code: str | None = None
    for window in windows:
        row = existing.get(window.key, _UsageRow())
        cost = row.cost_usd + delta.cost_usd
        tokens = row.tokens + delta.tokens
        requests = row.requests + delta.requests
        limit = window.limit
        prefix = f"{window.scope_type}:{window.period}"
        if limit.cost_usd is None:
            remaining[f"{prefix}:cost_usd"] = None
        else:
            headroom = limit.cost_usd - cost
            remaining[f"{prefix}:cost_usd"] = str(headroom if headroom > 0 else _ZERO)
            if headroom < 0 and code is None:
                code = f"{window.scope_type}_{window.period}_cost_usd_exceeded"
        if limit.tokens is None:
            remaining[f"{prefix}:tokens"] = None
        else:
            headroom_tokens = limit.tokens - tokens
            remaining[f"{prefix}:tokens"] = max(headroom_tokens, 0)
            if headroom_tokens < 0 and code is None:
                code = f"{window.scope_type}_{window.period}_tokens_exceeded"
        if limit.requests is None:
            remaining[f"{prefix}:requests"] = None
        else:
            headroom_requests = limit.requests - requests
            remaining[f"{prefix}:requests"] = max(headroom_requests, 0)
            if headroom_requests < 0 and code is None:
                code = f"{window.scope_type}_{window.period}_requests_exceeded"
    return BudgetDecision(allowed=code is None, code=code, remaining=remaining)


class BudgetLedger(Protocol):
    policy: BudgetPolicy

    def preflight(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision: ...

    def record(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        requests: int = 1,
        run_id: str | None = None,
        step_no: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision: ...

    def last_counted_step(self, run_id: str) -> int: ...

    def remaining(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> dict[str, str | int | None]: ...

    def usage(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> list[BudgetUsage]: ...


def _validate_delta(cost_usd: Decimal | int | str, tokens: int) -> tuple[Decimal, int]:
    cost = _to_decimal(cost_usd)
    if cost < 0:
        raise ValueError("cost_usd must be non-negative")
    if tokens < 0:
        raise ValueError("tokens must be non-negative")
    return cost, tokens


def _usage_list(
    windows: list[_Window], existing: Mapping[ScopeKey, _UsageRow]
) -> list[BudgetUsage]:
    result: list[BudgetUsage] = []
    for window in windows:
        row = existing.get(window.key, _UsageRow())
        result.append(
            BudgetUsage(
                scope_type=window.scope_type,
                scope_id=window.scope_id,
                period=window.period,
                period_start=window.period_start,
                cost_usd=row.cost_usd,
                tokens=row.tokens,
                requests=row.requests,
            )
        )
    return result


class InMemoryBudgetLedger:
    def __init__(self, policy: BudgetPolicy) -> None:
        self.policy = policy
        self._rows: dict[ScopeKey, _UsageRow] = {}
        self._run_steps: dict[str, int] = {}
        self._lock = threading.Lock()

    def _snapshot(self, keys: list[ScopeKey]) -> dict[ScopeKey, _UsageRow]:
        return {
            key: _UsageRow(row.cost_usd, row.tokens, row.requests)
            for key in keys
            if (row := self._rows.get(key)) is not None
        }

    def preflight(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        cost, token_count = _validate_delta(cost_usd, tokens)
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._snapshot([w.key for w in windows])
        return _decide(windows, existing, _Delta(cost, token_count, 1))

    def record(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        requests: int = 1,
        run_id: str | None = None,
        step_no: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        cost, token_count = _validate_delta(cost_usd, tokens)
        if requests < 0:
            raise ValueError("requests must be non-negative")
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._snapshot([w.key for w in windows])
            decision = _decide(windows, existing, _Delta(cost, token_count, requests))
            for window in windows:
                row = self._rows.get(window.key)
                if row is None:
                    row = _UsageRow()
                    self._rows[window.key] = row
                row.cost_usd += cost
                row.tokens += token_count
                row.requests += requests
            if run_id is not None and step_no > self._run_steps.get(run_id, 0):
                self._run_steps[run_id] = step_no
        return decision

    def last_counted_step(self, run_id: str) -> int:
        with self._lock:
            return self._run_steps.get(run_id, 0)

    def remaining(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> dict[str, str | int | None]:
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._snapshot([w.key for w in windows])
        return _decide(windows, existing, _Delta(_ZERO, 0, 0)).remaining

    def usage(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> list[BudgetUsage]:
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._snapshot([w.key for w in windows])
        return _usage_list(windows, existing)


class SQLiteBudgetLedger:
    """SQLite-backed ledger; check+record is one IMMEDIATE transaction."""

    def __init__(self, db_path: str | Path, policy: BudgetPolicy) -> None:
        self.policy = policy
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.isolation_level = None
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budget_usage (
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    period TEXT NOT NULL,
                    period_start TEXT NOT NULL,
                    cost_usd TEXT NOT NULL DEFAULT '0',
                    tokens INTEGER NOT NULL DEFAULT 0,
                    requests INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (scope_type, scope_id, period, period_start)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budget_run_steps (
                    run_id TEXT PRIMARY KEY,
                    step_no INTEGER NOT NULL
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def _load(self, keys: list[ScopeKey]) -> dict[ScopeKey, _UsageRow]:
        rows: dict[ScopeKey, _UsageRow] = {}
        cursor = self._conn.cursor()
        for key in keys:
            found = cursor.execute(
                "SELECT cost_usd, tokens, requests FROM budget_usage "
                "WHERE scope_type = ? AND scope_id = ? AND period = ? AND period_start = ?",
                key,
            ).fetchone()
            if found is not None:
                rows[key] = _UsageRow(Decimal(found[0]), int(found[1]), int(found[2]))
        return rows

    def _write(
        self,
        windows: list[_Window],
        existing: Mapping[ScopeKey, _UsageRow],
        cost: Decimal,
        tokens: int,
        requests: int,
    ) -> None:
        for window in windows:
            row = existing.get(window.key, _UsageRow())
            self._conn.execute(
                """
                INSERT INTO budget_usage
                    (scope_type, scope_id, period, period_start, cost_usd, tokens, requests)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (scope_type, scope_id, period, period_start) DO UPDATE SET
                    cost_usd = excluded.cost_usd,
                    tokens = excluded.tokens,
                    requests = excluded.requests
                """,
                (
                    *window.key,
                    str(row.cost_usd + cost),
                    row.tokens + tokens,
                    row.requests + requests,
                ),
            )

    def preflight(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        cost, token_count = _validate_delta(cost_usd, tokens)
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._load([w.key for w in windows])
        return _decide(windows, existing, _Delta(cost, token_count, 1))

    def record(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        requests: int = 1,
        run_id: str | None = None,
        step_no: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        cost, token_count = _validate_delta(cost_usd, tokens)
        if requests < 0:
            raise ValueError("requests must be non-negative")
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._load([w.key for w in windows])
                decision = _decide(windows, existing, _Delta(cost, token_count, requests))
                self._write(windows, existing, cost, token_count, requests)
                if run_id is not None:
                    self._conn.execute(
                        """
                        INSERT INTO budget_run_steps (run_id, step_no) VALUES (?, ?)
                        ON CONFLICT (run_id) DO UPDATE SET
                            step_no = MAX(budget_run_steps.step_no, excluded.step_no)
                        """,
                        (run_id, step_no),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return decision

    def last_counted_step(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT step_no FROM budget_run_steps WHERE run_id = ?", (run_id,)
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def remaining(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> dict[str, str | int | None]:
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._load([w.key for w in windows])
        return _decide(windows, existing, _Delta(_ZERO, 0, 0)).remaining

    def usage(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> list[BudgetUsage]:
        windows = _windows(self.policy, actor_id, tenant_id, now)
        with self._lock:
            existing = self._load([w.key for w in windows])
        return _usage_list(windows, existing)


@dataclass(slots=True)
class BudgetManager:
    ledger: BudgetLedger

    def preflight(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        return self.ledger.preflight(actor_id, tenant_id, cost_usd=cost_usd, tokens=tokens, now=now)

    def check(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        return self.preflight(actor_id, tenant_id, cost_usd=cost_usd, tokens=tokens, now=now)

    def record(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        cost_usd: Decimal | int | str = _ZERO,
        tokens: int = 0,
        requests: int = 1,
        run_id: str | None = None,
        step_no: int = 0,
        now: datetime | float | None = None,
    ) -> BudgetDecision:
        return self.ledger.record(
            actor_id,
            tenant_id,
            cost_usd=cost_usd,
            tokens=tokens,
            requests=requests,
            run_id=run_id,
            step_no=step_no,
            now=now,
        )

    def last_counted_step(self, run_id: str) -> int:
        return self.ledger.last_counted_step(run_id)

    def remaining(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> dict[str, str | int | None]:
        return self.ledger.remaining(actor_id, tenant_id, now=now)

    def usage(
        self,
        actor_id: str,
        tenant_id: str,
        *,
        now: datetime | float | None = None,
    ) -> list[BudgetUsage]:
        return self.ledger.usage(actor_id, tenant_id, now=now)
