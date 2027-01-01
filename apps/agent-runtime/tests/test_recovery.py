from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import ras_runtime.cli as cli_module
from ras_contracts import (
    GateDecision,
    GateDecisionType,
    ModelRequest,
    ModelResponse,
    Proposal,
    StopReason,
    TaskType,
    ToolResult,
)
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.budget import (
    BudgetLimit,
    BudgetManager,
    BudgetPolicy,
    SQLiteBudgetLedger,
)
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_state import (
    ApprovalRecord,
    InMemoryStateStore,
    LedgerRecord,
    RunRecord,
    SQLiteStateStore,
    StepRecord,
    derive_idempotency_key,
)
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"
REQUEST_ID = "req_demo_0001"

ORDERS = {
    "ord_4471": {
        "order_id": "ord_4471",
        "customer_id": "cus_1042",
        "status": "paid",
        "items_summary": "2 x Studio Headphones",
        "total_cents": 8000,
        "created_at": "2026-12-20T10:00:00Z",
    }
}
PAYMENTS = {
    "ord_4471": [
        {
            "payment_id": "pay_4471_a",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 0,
        },
        {
            "payment_id": "pay_4471_b",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 0,
        },
    ]
}


class FakeCommerce:
    def __init__(self) -> None:
        self.orders = copy.deepcopy(ORDERS)
        self.payments = copy.deepcopy(PAYMENTS)
        self.lookup_calls = 0
        self.list_calls = 0
        self.refunds: dict[str, dict[str, Any]] = {}
        self.refund_calls: list[dict[str, Any]] = []
        self.refunded_cents: dict[str, int] = {}

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.lookup_calls += 1
        if order_id not in self.orders:
            raise OrderNotFound(f"No order `{order_id}`.")
        return self.orders[order_id]

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        self.list_calls += 1
        if order_id not in self.payments:
            raise OrderNotFound(f"No order `{order_id}`.")
        return self.payments[order_id]

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }

    async def get_refund_policy(self) -> dict[str, Any]:
        return {"version": "v3", "text": "Refund the duplicate payment in full."}

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self.refund_calls.append(
            {
                "payment_id": payment_id,
                "amount_cents": amount_cents,
                "reason": reason,
                "idempotency_key": idempotency_key,
            }
        )
        if idempotency_key in self.refunds:
            return self.refunds[idempotency_key]
        receipt = {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }
        self.refunds[idempotency_key] = receipt
        self.refunded_cents[payment_id] = self.refunded_cents.get(payment_id, 0) + amount_cents
        return receipt


class Crash(BaseException):
    pass


class FailIfCalledClient:
    async def complete(self, req: ModelRequest) -> ModelResponse:
        raise AssertionError("model must not be called")


class CrashOnSecondModelCall(ScriptedModelClient):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        if self.calls == 2:
            raise Crash()
        return await super().complete(req)


class RecordingScripted(ScriptedModelClient):
    def __init__(self, path: Path, start_turn: int = 0) -> None:
        super().__init__(path, start_turn=start_turn)
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        return await super().complete(req)


def test_sqlite_state_store_round_trips_all_records(tmp_path: Path) -> None:
    db = tmp_path / "reliable.db"
    now = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    store = SQLiteStateStore(db)
    run = RunRecord(
        run_id="run_1",
        request_id="req_1",
        actor_id="cus_1042",
        goal=GOAL,
        route_json={"branch": "agent", "task_type": "refund_dispute"},
        status="running",
        stop_reason=None,
        started_at=now,
        ended_at=None,
    )
    step = StepRecord(
        run_id="run_1",
        step_no=1,
        ctx_hash="ctx",
        prefix_hash="prefix",
        proposals=[Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"})],
        results=[ToolResult(proposal_id="p1", tool="lookup_order", ok=True, data={"a": 1})],
        tokens_in=10,
        tokens_out=5,
        cost_usd=Decimal("0.01"),
        created_at=now,
        gate_decisions=[
            GateDecision(
                proposal_id="p1",
                decision=GateDecisionType.allow,
                check="limits",
                reason="Allowed by policy.",
            )
        ],
    )
    ledger = LedgerRecord(
        idempotency_key="key_1",
        request_id="req_1",
        run_id="run_1",
        step_no=1,
        tool="issue_refund",
        target_id="pay_4471_b",
        amount_cents=4000,
        payload_hash="payload",
        status="pending",
        response_json=None,
        created_at=now,
        updated_at=now,
    )
    approval = ApprovalRecord(
        approval_id="appr_1",
        run_id="run_1",
        action_hash="hash_1",
        display="Refund $40.00",
        status="pending",
        requested_at=now,
        expires_at=now,
    )
    store.save_run(run)
    store.save_step(step)
    store.save_ledger(ledger)
    store.save_approval(approval)

    reopened = SQLiteStateStore(db)

    assert reopened.get_run("run_1") == run
    assert reopened.get_run_by_request("req_1") == run
    assert reopened.list_runs("running") == [run]
    assert reopened.steps_for("run_1") == [step]
    assert reopened.get_ledger("key_1") == ledger
    assert reopened.ledger_entries() == [ledger]
    assert reopened.get_approval("appr_1") == approval
    assert reopened.approvals_for_run("run_1") == [approval]


async def test_resume_running_run_from_last_step_without_duplicate_side_effects(
    tmp_path: Path,
) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    store = SQLiteStateStore(db)
    crashing = CrashOnSecondModelCall(SCRIPTED / "featured_refund.json")
    loop1 = AgentLoop(
        crashing,
        commerce,
        store,
        Settings(),
        state=store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    with pytest.raises(Crash):
        await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    stored = SQLiteStateStore(db)
    interrupted = stored.get_run_by_request(REQUEST_ID)
    assert interrupted is not None
    assert interrupted.status == "running"
    assert len(stored.steps_for(interrupted.run_id)) == 1
    assert commerce.lookup_calls == 1
    assert commerce.list_calls == 0
    assert commerce.refunds == {}

    resumed_store = SQLiteStateStore(db)
    loop2 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=1),
        commerce,
        resumed_store,
        Settings(),
        state=resumed_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    result = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 4
    assert commerce.lookup_calls == 2
    assert commerce.list_calls == 1
    assert len(commerce.refunds) == 1
    assert commerce.refunded_cents == {"pay_4471_b": 4000}
    final_store = SQLiteStateStore(db)
    final_run = final_store.get_run(result.run_id)
    assert final_run is not None
    assert final_run.status == "completed"
    entries = final_store.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    assert entries[0].idempotency_key == derive_idempotency_key(REQUEST_ID, "pay_4471_b", 4000)


async def test_awaiting_approval_waits_then_resumes_after_decision(tmp_path: Path) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    store = SQLiteStateStore(db)
    loop1 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        Settings(),
        state=store,
        approval_source=None,
    )

    paused = await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert paused.stop_reason is None
    assert paused.awaiting_approval is not None
    assert len(paused.steps) == 3
    assert commerce.refunds == {}
    stored = SQLiteStateStore(db)
    record = stored.get_run_by_request(REQUEST_ID)
    assert record is not None
    assert record.status == "awaiting_approval"
    assert record.stop_reason is None
    approvals = stored.approvals_for_run(record.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "pending"

    waiting_store = SQLiteStateStore(db)
    loop2 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=3),
        commerce,
        waiting_store,
        Settings(),
        state=waiting_store,
        approval_source=None,
    )
    still_waiting = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert still_waiting.stop_reason is None
    assert still_waiting.awaiting_approval is not None
    assert len(still_waiting.steps) == 3
    assert commerce.lookup_calls == 1
    assert commerce.refunds == {}

    resume_store = SQLiteStateStore(db)
    model = RecordingScripted(SCRIPTED / "featured_refund.json", start_turn=3)
    loop3 = AgentLoop(
        model,
        commerce,
        resume_store,
        Settings(),
        state=resume_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    completed = await loop3.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert completed.stop_reason == StopReason.completed
    assert len(completed.steps) == 4
    assert model.calls == 1
    assert commerce.lookup_calls == 3
    assert commerce.list_calls == 3
    assert len(commerce.refunds) == 1
    final_store = SQLiteStateStore(db)
    approved = final_store.approvals_for_run(completed.run_id)
    assert len(approved) == 1
    assert approved[0].status == "approved"
    entries = final_store.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"


async def test_second_run_same_request_returns_receipt_without_calling_mock(
    tmp_path: Path,
) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    store = SQLiteStateStore(db)
    loop1 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        Settings(),
        state=store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    first = await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert first.stop_reason == StopReason.completed
    assert len(commerce.refund_calls) == 1
    first_receipt = first.steps[2].results[0].receipt
    assert first_receipt is not None

    second_store = SQLiteStateStore(db)
    loop2 = AgentLoop(
        FailIfCalledClient(),
        commerce,
        second_store,
        Settings(),
        state=second_store,
        approval_source=None,
    )

    second = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert second.stop_reason == StopReason.completed
    assert len(second.steps) == len(first.steps)
    assert second.steps[2].results[0].receipt == first_receipt
    assert len(commerce.refund_calls) == 1
    assert commerce.lookup_calls == 1
    assert commerce.refunded_cents == {"pay_4471_b": 4000}
    entries = second_store.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"


async def test_running_run_in_memory_store_also_resumes(tmp_path: Path) -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    crashing = CrashOnSecondModelCall(SCRIPTED / "featured_refund.json")
    loop1 = AgentLoop(
        crashing,
        commerce,
        state,
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    with pytest.raises(Crash):
        await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    loop2 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=1),
        commerce,
        state,
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    result = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert result.stop_reason == StopReason.completed
    assert len(commerce.refunds) == 1


def test_cli_run_and_resume_with_sqlite_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commerce = FakeCommerce()
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    db = tmp_path / "reliable.db"
    monkeypatch.setenv("RAS_DB_PATH", str(db))
    runner = CliRunner()
    run_args = [
        "run",
        "--request-id",
        REQUEST_ID,
        "--actor",
        "cus_1042",
        "--goal",
        GOAL,
        "--scenario",
        str(SCRIPTED / "featured_refund.json"),
        "--approver",
        "appr_001",
        "--approval-answer",
        "yes",
    ]

    first = runner.invoke(cli_module.app, run_args)

    assert first.exit_code == 0
    assert "stop_reason=completed" in first.stdout
    assert len(commerce.refunds) == 1
    state = SQLiteStateStore(db)
    record = state.get_run_by_request(REQUEST_ID)
    assert record is not None
    assert record.status == "completed"

    second = runner.invoke(
        cli_module.app,
        [
            "resume",
            record.run_id,
            "--scenario",
            str(SCRIPTED / "featured_refund.json"),
            "--approval-answer",
            "yes",
        ],
    )

    assert second.exit_code == 0
    assert "stop_reason=completed" in second.stdout
    assert len(commerce.refunds) == 1


async def test_service_recover_pending_resumes_running_run(tmp_path: Path) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    store = SQLiteStateStore(db)
    crashing = CrashOnSecondModelCall(SCRIPTED / "featured_refund.json")
    loop = AgentLoop(
        crashing,
        commerce,
        store,
        Settings(),
        state=store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    with pytest.raises(Crash):
        await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    recovered_store = SQLiteStateStore(db)
    service = RequestService(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=1),
        commerce,
        recovered_store,
        Settings(),
        state=recovered_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
        router_model_client=ScriptedModelClient(SCRIPTED / "empty.json"),
    )
    outcomes = await service.recover_pending()

    assert len(outcomes) == 1
    assert outcomes[0].stop_reason == StopReason.completed
    assert len(commerce.refunds) == 1
    final_record = SQLiteStateStore(db).get_run_by_request(REQUEST_ID)
    assert final_record is not None
    assert final_record.status == "completed"


async def test_awaiting_approval_resume_enforces_wall_clock(tmp_path: Path) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    trace_dir = tmp_path / "traces"
    store = SQLiteStateStore(db)
    loop1 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        Settings(trace_dir=str(trace_dir)),
        state=store,
        approval_source=None,
    )

    paused = await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert paused.awaiting_approval is not None
    record = SQLiteStateStore(db).get_run_by_request(REQUEST_ID)
    assert record is not None
    aged = record.model_copy(update={"started_at": datetime.now(UTC) - timedelta(seconds=61)})
    SQLiteStateStore(db).save_run(aged)

    resume_store = SQLiteStateStore(db)
    loop2 = AgentLoop(
        FailIfCalledClient(),
        commerce,
        resume_store,
        Settings(trace_dir=str(trace_dir)),
        state=resume_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    result = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.limit_time
    assert len(result.steps) == 3
    assert commerce.refunds == {}
    final_record = SQLiteStateStore(db).get_run_by_request(REQUEST_ID)
    assert final_record is not None
    assert final_record.status == "stopped"
    assert final_record.stop_reason == "limit_time"


async def test_approval_resume_does_not_double_count_persisted_write_proposal(
    tmp_path: Path,
) -> None:
    db = tmp_path / "reliable.db"
    commerce = FakeCommerce()
    trace_dir = tmp_path / "traces"
    settings = Settings(
        trace_dir=str(trace_dir),
        write_rate_limit_per_min=1,
    )
    store = SQLiteStateStore(db)
    loop1 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        settings,
        state=store,
        approval_source=None,
    )

    paused = await loop1.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert paused.awaiting_approval is not None

    resume_store = SQLiteStateStore(db)
    loop2 = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=3),
        commerce,
        resume_store,
        settings,
        state=resume_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    result = await loop2.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert len(commerce.refunds) == 1


async def test_run_conflict_resumes_existing_run(tmp_path: Path) -> None:
    db = tmp_path / "reliable.db"
    existing_store = SQLiteStateStore(db)
    existing_store.save_run(
        RunRecord(
            run_id="run_existing",
            request_id=REQUEST_ID,
            actor_id="cus_1042",
            goal=GOAL,
            route_json={"branch": "agent", "task_type": "unspecified"},
            status="completed",
            stop_reason="completed",
            started_at=datetime.now(UTC),
            ended_at=datetime.now(UTC),
        )
    )

    class RaceStore(SQLiteStateStore):
        hide_existing = True

        def get_run_by_request(self, request_id: str) -> RunRecord | None:
            if self.hide_existing:
                type(self).hide_existing = False
                return None
            return super().get_run_by_request(request_id)

    store = RaceStore(db)
    loop = AgentLoop(FailIfCalledClient(), FakeCommerce(), store, Settings())

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL)

    assert result.run_id == "run_existing"
    assert result.stop_reason == StopReason.completed
    assert len(store.list_runs()) == 1

def _usage_totals(budget: BudgetManager, actor_id: str) -> tuple[int, int]:
    for item in budget.usage(actor_id, "default"):
        if item.scope_type == "actor" and item.period == "day":
            return item.tokens, item.requests
    raise AssertionError("actor day usage not found")


async def test_budget_over_limit_usage_is_recorded_and_blocks_next_request(
    tmp_path: Path,
) -> None:
    policy = BudgetPolicy(
        actor_daily=BudgetLimit(tokens=100),
        actor_monthly=BudgetLimit(),
        tenant_daily=BudgetLimit(),
        tenant_monthly=BudgetLimit(),
    )
    budget = BudgetManager(SQLiteBudgetLedger(tmp_path / "budget.db", policy))
    db = tmp_path / "reliable.db"
    store = SQLiteStateStore(db)
    commerce = FakeCommerce()
    service = RequestService(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        Settings(trace_dir=str(tmp_path / "traces"), semantic_cache_enabled=False),
        state=store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
        budget=budget,
        router_model_client=ScriptedModelClient(SCRIPTED / "empty.json"),
    )
    first = await service.handle("req_budget_over_1", "cus_1042", GOAL)
    assert first.stop_reason == StopReason.completed
    assert _usage_totals(budget, "cus_1042") == (250, 1)
    second = await service.handle("req_budget_over_2", "cus_1042", GOAL)
    assert second.stop_reason == StopReason.budget_exceeded
    assert second.detail is not None
    assert "actor_day_tokens_exceeded" in second.detail


async def test_resume_and_recover_skip_budget_preflight_without_double_counting(
    tmp_path: Path,
) -> None:
    budget_db = tmp_path / "budget.db"
    policy = BudgetPolicy(
        actor_daily=BudgetLimit(tokens=1000),
        actor_monthly=BudgetLimit(),
        tenant_daily=BudgetLimit(),
        tenant_monthly=BudgetLimit(),
    )
    budget = BudgetManager(SQLiteBudgetLedger(budget_db, policy))
    db = tmp_path / "reliable.db"
    store = SQLiteStateStore(db)
    commerce = FakeCommerce()
    settings = Settings(trace_dir=str(tmp_path / "traces"), semantic_cache_enabled=False)
    first_service = RequestService(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        store,
        settings,
        state=store,
        approval_source=None,
        budget=budget,
        router_model_client=ScriptedModelClient(SCRIPTED / "empty.json"),
    )
    paused = await first_service.handle(REQUEST_ID, "cus_1042", GOAL)
    assert paused.awaiting_approval is not None
    assert paused.run is not None
    assert _usage_totals(budget, "cus_1042") == (160, 1)

    repeated = await first_service.handle(REQUEST_ID, "cus_1042", GOAL)
    assert repeated.awaiting_approval is not None
    assert _usage_totals(budget, "cus_1042") == (160, 1)

    recovered = await first_service.recover_pending()
    assert len(recovered) == 1
    assert recovered[0].awaiting_approval is not None
    assert _usage_totals(budget, "cus_1042") == (160, 1)

    exhausted_policy = BudgetPolicy(
        actor_daily=BudgetLimit(tokens=100),
        actor_monthly=BudgetLimit(),
        tenant_daily=BudgetLimit(),
        tenant_monthly=BudgetLimit(),
    )
    exhausted_budget = BudgetManager(SQLiteBudgetLedger(budget_db, exhausted_policy))
    resume_store = SQLiteStateStore(db)
    resume_service = RequestService(
        ScriptedModelClient(SCRIPTED / "featured_refund.json", start_turn=3),
        commerce,
        resume_store,
        settings,
        state=resume_store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
        budget=exhausted_budget,
        router_model_client=ScriptedModelClient(SCRIPTED / "empty.json"),
    )
    outcomes = await resume_service.recover_pending()
    assert len(outcomes) == 1
    assert outcomes[0].stop_reason == StopReason.completed
    assert outcomes[0].run is not None
    assert len(outcomes[0].run.steps) == 4
    assert len(commerce.refunds) == 1
    assert _usage_totals(exhausted_budget, "cus_1042") == (250, 1)

    repeated_resume = await resume_service.resume_run(paused.run.run_id)
    assert repeated_resume.stop_reason == StopReason.completed
    assert _usage_totals(exhausted_budget, "cus_1042") == (250, 1)
