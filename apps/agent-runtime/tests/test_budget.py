from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from ras_runtime.budget import (
    BudgetLimit,
    BudgetManager,
    BudgetPolicy,
    BudgetRequest,
    BudgetUsage,
    InMemoryBudgetLedger,
    SQLiteBudgetLedger,
)

DAY1 = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
DAY1_LATE = datetime(2027, 1, 10, 23, 59, tzinfo=UTC)
DAY2 = datetime(2027, 1, 11, 0, 0, tzinfo=UTC)
FEB1 = datetime(2027, 2, 1, 0, 0, tzinfo=UTC)


def make_policy(
    *,
    actor_daily: BudgetLimit | None = None,
    actor_monthly: BudgetLimit | None = None,
    tenant_daily: BudgetLimit | None = None,
    tenant_monthly: BudgetLimit | None = None,
    global_daily: BudgetLimit | None = None,
    global_monthly: BudgetLimit | None = None,
) -> BudgetPolicy:
    unlimited = BudgetLimit()
    return BudgetPolicy(
        actor_daily=actor_daily or unlimited,
        actor_monthly=actor_monthly or unlimited,
        tenant_daily=tenant_daily or unlimited,
        tenant_monthly=tenant_monthly or unlimited,
        global_daily=global_daily,
        global_monthly=global_monthly,
    )


def make_manager(kind: str, policy: BudgetPolicy, tmp_path: Path | None = None) -> BudgetManager:
    if kind == "memory":
        return BudgetManager(InMemoryBudgetLedger(policy))
    assert tmp_path is not None
    return BudgetManager(SQLiteBudgetLedger(tmp_path / "budget.db", policy))


@pytest.fixture(params=["memory", "sqlite"])
def ledger_kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def test_allow_and_record_within_limit(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(
        actor_daily=BudgetLimit(cost_usd=Decimal("1.00"), tokens=1000, requests=3),
        tenant_monthly=BudgetLimit(cost_usd=Decimal("10.00")),
    )
    manager = make_manager(ledger_kind, policy, tmp_path)
    pre = manager.preflight("cust_1", "tenant_a", cost_usd=Decimal("0.25"), tokens=100, now=DAY1)
    assert pre.allowed and pre.code is None
    assert pre.remaining["actor:day:cost_usd"] == "0.75"
    assert pre.remaining["actor:day:tokens"] == 900
    assert pre.remaining["actor:day:requests"] == 2
    assert pre.remaining["tenant:month:cost_usd"] == "9.75"
    # Preflight did not consume.
    assert manager.remaining("cust_1", "tenant_a", now=DAY1)["actor:day:cost_usd"] == "1.00"

    recorded = manager.record("cust_1", "tenant_a", cost_usd=Decimal("0.25"), tokens=100, now=DAY1)
    assert recorded.allowed
    assert manager.remaining("cust_1", "tenant_a", now=DAY1)["actor:day:cost_usd"] == "0.75"
    assert manager.remaining("cust_1", "tenant_a", now=DAY1)["actor:day:requests"] == 2


def test_deny_cost_tokens_requests_independently(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(cost_usd=Decimal("1.00"), tokens=1000, requests=5))
    manager = make_manager(ledger_kind, policy, tmp_path)
    cost_deny = manager.record("a_cost", "t", cost_usd=Decimal("1.01"), tokens=1, now=DAY1)
    assert not cost_deny.allowed
    assert cost_deny.code == "actor_day_cost_usd_exceeded"
    assert not manager.preflight("a_cost", "t", now=DAY1).allowed
    token_deny = manager.record("a_tokens", "t", cost_usd=Decimal("0.01"), tokens=1001, now=DAY1)
    assert not token_deny.allowed
    assert token_deny.code == "actor_day_tokens_exceeded"
    assert not manager.preflight("a_tokens", "t", now=DAY1).allowed
    allowed = [manager.record("a_requests", "t", now=DAY1) for _ in range(5)]
    assert all(decision.allowed for decision in allowed)
    request_deny = manager.record("a_requests", "t", now=DAY1)
    assert not request_deny.allowed
    assert request_deny.code == "actor_day_requests_exceeded"


def test_tenant_limit_isolated_per_actor_and_enforced(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(tenant_daily=BudgetLimit(cost_usd=Decimal("1.00")))
    manager = make_manager(ledger_kind, policy, tmp_path)
    assert manager.record("actor_a", "tenant", cost_usd=Decimal("0.60"), now=DAY1).allowed
    assert manager.record("actor_b", "tenant", cost_usd=Decimal("0.40"), now=DAY1).allowed
    denied = manager.record("actor_b", "tenant", cost_usd=Decimal("0.01"), now=DAY1)
    assert not denied.allowed
    assert denied.code == "tenant_day_cost_usd_exceeded"
    # Another tenant is unaffected.
    assert manager.record("actor_b", "other", cost_usd=Decimal("0.50"), now=DAY1).allowed


def test_global_limit(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(
        global_daily=BudgetLimit(cost_usd=Decimal("2.00")),
        global_monthly=BudgetLimit(tokens=100),
    )
    manager = make_manager(ledger_kind, policy, tmp_path)
    assert manager.record("a1", "t1", cost_usd=Decimal("1.50"), tokens=60, now=DAY1).allowed
    assert manager.record("a2", "t2", cost_usd=Decimal("0.50"), tokens=40, now=DAY1).allowed
    denied = manager.record("a3", "t3", cost_usd=Decimal("0.01"), now=DAY1)
    assert not denied.allowed
    assert denied.code == "global_day_cost_usd_exceeded"
    token_dir = tmp_path / "tokens"
    token_dir.mkdir()
    token_manager = make_manager(
        ledger_kind, policy, token_dir if ledger_kind == "sqlite" else None
    )
    assert token_manager.record("a1", "t1", tokens=100, now=DAY1).allowed
    denied_tokens = token_manager.record("a3", "t3", tokens=1, now=DAY1)
    assert not denied_tokens.allowed
    assert denied_tokens.code == "global_month_tokens_exceeded"


def test_no_global_scope_when_unconfigured(ledger_kind: str, tmp_path: Path) -> None:
    manager = make_manager(ledger_kind, make_policy(), tmp_path)
    remaining = manager.remaining("a", "t", now=DAY1)
    assert not any(key.startswith("global:") for key in remaining)
    assert "actor:day:cost_usd" in remaining
    assert remaining["actor:day:cost_usd"] is None


def test_daily_and_monthly_rollover(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(
        actor_daily=BudgetLimit(cost_usd=Decimal("1.00")),
        actor_monthly=BudgetLimit(cost_usd=Decimal("5.00"), requests=3),
    )
    manager = make_manager(ledger_kind, policy, tmp_path)
    assert manager.record("a", "t", cost_usd=Decimal("1.00"), now=DAY1_LATE).allowed
    denied_same_day = manager.record("a", "t", cost_usd=Decimal("0.01"), now=DAY1_LATE)
    assert not denied_same_day.allowed
    assert denied_same_day.code == "actor_day_cost_usd_exceeded"
    # Daily resets next UTC day, monthly keeps accumulating.
    next_day = manager.record("a", "t", cost_usd=Decimal("1.00"), now=DAY2)
    assert next_day.allowed
    assert next_day.remaining["actor:day:cost_usd"] == "0"
    assert next_day.remaining["actor:month:cost_usd"] == "2.99"
    assert next_day.remaining["actor:month:requests"] == 0
    # Exhaust monthly requests within the day budget.
    month_denied = manager.record("a", "t", now=DAY2)
    assert not month_denied.allowed
    assert month_denied.code == "actor_month_requests_exceeded"
    # New month resets both.
    new_month = manager.record("a", "t", cost_usd=Decimal("1.00"), now=FEB1)
    assert new_month.allowed
    assert new_month.remaining["actor:month:cost_usd"] == "4.00"
    assert new_month.remaining["actor:month:requests"] == 2


def test_exceeded_record_is_persisted_and_blocks_later_requests(
    ledger_kind: str, tmp_path: Path
) -> None:
    policy = make_policy(actor_daily=BudgetLimit(tokens=100, requests=10))
    manager = make_manager(ledger_kind, policy, tmp_path)
    assert manager.record("a", "t", tokens=60, now=DAY1).allowed
    denied = manager.record("a", "t", tokens=50, now=DAY1)
    assert not denied.allowed
    assert denied.code == "actor_day_tokens_exceeded"
    usage = {(u.scope_type, u.period): u for u in manager.ledger.usage("a", "t", now=DAY1)}
    actor_day = usage[("actor", "day")]
    assert actor_day.tokens == 110
    assert actor_day.requests == 2
    assert manager.remaining("a", "t", now=DAY1)["actor:day:tokens"] == 0
    assert manager.remaining("a", "t", now=DAY1)["actor:day:requests"] == 8
    assert not manager.preflight("a", "t", now=DAY1).allowed
    later = manager.record("a", "t", tokens=1, now=DAY1)
    assert not later.allowed
    assert later.code == "actor_day_tokens_exceeded"
    actor_day = {(u.scope_type, u.period): u for u in manager.usage("a", "t", now=DAY1)}[
        ("actor", "day")
    ]
    assert actor_day.tokens == 111
    assert actor_day.requests == 3


def test_boundary_exact_limit_allowed(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(cost_usd=Decimal("0.30"), tokens=10, requests=1))
    manager = make_manager(ledger_kind, policy, tmp_path)
    decision = manager.record("a", "t", cost_usd=Decimal("0.30"), tokens=10, now=DAY1)
    assert decision.allowed
    assert decision.remaining["actor:day:cost_usd"] == "0"
    assert decision.remaining["actor:day:tokens"] == 0
    assert decision.remaining["actor:day:requests"] == 0


def test_decimal_precision_preserved(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(cost_usd=Decimal("0.30")))
    manager = make_manager(ledger_kind, policy, tmp_path)
    assert manager.record("a", "t", cost_usd=Decimal("0.1"), now=DAY1).allowed
    assert manager.record("a", "t", cost_usd=Decimal("0.2"), now=DAY1).allowed
    assert manager.remaining("a", "t", now=DAY1)["actor:day:cost_usd"] == "0"
    denied = manager.record("a", "t", cost_usd=Decimal("0.000001"), now=DAY1)
    assert not denied.allowed


def test_sqlite_persists_across_instances(tmp_path: Path) -> None:
    policy = make_policy(actor_monthly=BudgetLimit(cost_usd=Decimal("2.00"), requests=2))
    db_path = tmp_path / "budget.db"
    first = SQLiteBudgetLedger(db_path, policy)
    assert first.record("a", "t", cost_usd=Decimal("1.25"), now=DAY1).allowed
    first.close()
    second = SQLiteBudgetLedger(db_path, policy)
    try:
        remaining = second.remaining("a", "t", now=DAY1)
        assert remaining["actor:month:cost_usd"] == "0.75"
        assert remaining["actor:month:requests"] == 1
        assert second.record("a", "t", cost_usd=Decimal("0.50"), now=DAY2).allowed
        denied = second.record("a", "t", cost_usd=Decimal("0.50"), now=DAY2)
        assert not denied.allowed
        assert denied.code == "actor_month_cost_usd_exceeded"
    finally:
        second.close()


def test_sqlite_concurrent_records_are_atomic(tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(requests=5, tokens=50))
    ledger = SQLiteBudgetLedger(tmp_path / "budget.db", policy)
    manager = BudgetManager(ledger)
    results: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        decision = manager.record("a", "t", tokens=1, now=DAY1)
        with lock:
            results.append(decision.allowed)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ledger.close()
    assert sum(results) == 5
    assert len(results) == 20


def test_in_memory_and_sqlite_parity(tmp_path: Path) -> None:
    policy = make_policy(
        actor_daily=BudgetLimit(cost_usd=Decimal("1.50"), tokens=500, requests=4),
        tenant_monthly=BudgetLimit(cost_usd=Decimal("2.00"), tokens=800),
        global_daily=BudgetLimit(cost_usd=Decimal("5.00")),
    )
    memory = BudgetManager(InMemoryBudgetLedger(policy))
    sqlite_manager = make_manager("sqlite", policy, tmp_path)
    operations = [
        ("a1", "t1", Decimal("0.50"), 100, DAY1),
        ("a1", "t1", Decimal("0.25"), 50, DAY1),
        ("a2", "t1", Decimal("0.75"), 200, DAY1),
        ("a1", "t1", Decimal("0.80"), 10, DAY1),
        ("a1", "t1", Decimal("0.10"), 10, DAY2),
        ("a2", "t2", Decimal("1.00"), 300, DAY2),
    ]
    for actor, tenant, cost, tokens, now in operations:
        mem_pre = memory.preflight(actor, tenant, cost_usd=cost, tokens=tokens, now=now)
        sql_pre = sqlite_manager.preflight(actor, tenant, cost_usd=cost, tokens=tokens, now=now)
        assert mem_pre == sql_pre
        mem_rec = memory.record(actor, tenant, cost_usd=cost, tokens=tokens, now=now)
        sql_rec = sqlite_manager.record(actor, tenant, cost_usd=cost, tokens=tokens, now=now)
        assert mem_rec == sql_rec
        assert memory.remaining(actor, tenant, now=now) == sqlite_manager.remaining(
            actor, tenant, now=now
        )
    assert memory.usage("a1", "t1", now=DAY1) == sqlite_manager.usage("a1", "t1", now=DAY1)


def test_remaining_serializable_and_usage(ledger_kind: str, tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(cost_usd=Decimal("1.00"), tokens=100, requests=2))
    manager = make_manager(ledger_kind, policy, tmp_path)
    manager.record("a", "t", cost_usd=Decimal("0.10"), tokens=10, now=DAY1)
    remaining = manager.remaining("a", "t", now=DAY1)
    json.dumps(remaining)
    assert set(remaining) >= {
        "actor:day:cost_usd",
        "actor:day:tokens",
        "actor:day:requests",
        "actor:month:cost_usd",
        "tenant:day:cost_usd",
        "tenant:month:cost_usd",
    }
    usage = manager.usage("a", "t", now=DAY1)
    actor_day = next(u for u in usage if u.scope_type == "actor" and u.period == "day")
    assert actor_day == BudgetUsage(
        scope_type="actor",
        scope_id="a",
        period="day",
        period_start="2027-01-10",
        cost_usd=Decimal("0.10"),
        tokens=10,
        requests=1,
    )


def test_check_alias_and_request_dataclass() -> None:
    policy = make_policy(actor_daily=BudgetLimit(requests=1))
    manager = BudgetManager(InMemoryBudgetLedger(policy))
    assert manager.check("a", "t", now=DAY1).allowed
    request = BudgetRequest(actor_id="a", tenant_id="t", cost_usd=Decimal("0.5"), tokens=5)
    assert request.cost_usd == Decimal("0.5")
    assert manager.record(request.actor_id, request.tenant_id, now=DAY1).allowed
    assert not manager.check("a", "t", now=DAY1).allowed


def test_timestamp_now_and_naive_datetime() -> None:
    manager = BudgetManager(InMemoryBudgetLedger(make_policy()))
    ts = 1800000000.0  # 2027-01-15T08:00:00Z
    naive = datetime(2027, 1, 15, 8, 0)
    manager.record("a", "t", now=ts)
    usage = manager.usage("a", "t", now=naive)
    actor_day = next(u for u in usage if u.scope_type == "actor" and u.period == "day")
    assert actor_day.period_start == "2027-01-15"
    assert actor_day.requests == 1


def test_invalid_inputs_rejected(ledger_kind: str, tmp_path: Path) -> None:
    manager = make_manager(ledger_kind, make_policy(), tmp_path)
    with pytest.raises(ValueError):
        manager.record("a", "t", cost_usd=Decimal("-0.01"), now=DAY1)
    with pytest.raises(ValueError):
        manager.record("a", "t", tokens=-1, now=DAY1)
    with pytest.raises(ValueError):
        manager.preflight("a", "t", cost_usd="-1", now=DAY1)
    with pytest.raises(ValueError):
        BudgetLimit(tokens=-1)
    with pytest.raises(ValueError):
        BudgetLimit(cost_usd=Decimal("-1"))


def test_run_step_marker_persists_for_sqlite(tmp_path: Path) -> None:
    policy = make_policy(actor_daily=BudgetLimit(tokens=1000))
    db_path = tmp_path / "budget.db"
    first = SQLiteBudgetLedger(db_path, policy)
    assert first.last_counted_step("run_1") == 0
    assert first.record("a", "t", tokens=10, run_id="run_1", step_no=2, now=DAY1).allowed
    first.close()
    second = SQLiteBudgetLedger(db_path, policy)
    try:
        assert second.last_counted_step("run_1") == 2
        assert second.record("a", "t", tokens=5, run_id="run_1", step_no=1, now=DAY1).allowed
        assert second.last_counted_step("run_1") == 2
    finally:
        second.close()
