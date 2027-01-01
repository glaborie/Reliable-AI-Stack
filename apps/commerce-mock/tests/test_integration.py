from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx
import pytest
from ras_commerce_mock.app import create_app
from ras_contracts import StopReason, TaskType
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import HTTPCommerceClient
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_runtime.store import InMemoryStore
from ras_state import (
    InMemoryStateStore,
    LedgerRecord,
    SQLiteStateStore,
    derive_idempotency_key,
)

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = ROOT / "seed" / "scripted" / "featured_read_only.json"
GOAL = "I was charged twice for order 4471, please refund one of them"


async def test_featured_read_only_run_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    store = InMemoryStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        loop = AgentLoop(
            ScriptedModelClient(SCENARIO),
            HTTPCommerceClient("http://commerce-mock", client=client),
            store,
            Settings(),
        )
        result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    assert store.steps_for(result.run_id) == result.steps
    lookup = result.steps[0].results[0]
    assert lookup.ok is True
    assert lookup.data is not None
    assert lookup.data["order_id"] == "ord_4471"
    assert lookup.data["total_cents"] == 8000
    assert result.steps[1].results[0].tool == "finish"


async def test_order_status_workflow_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        commerce = HTTPCommerceClient("http://commerce-mock", client=client)
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "empty.json"),
            commerce,
            InMemoryStore(),
            Settings(),
        )
        outcome = await service.handle("req_status", "cus_1042", "Where is my order ord_4471?")

    assert outcome.route.branch.value == "fixed_workflow"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.agent_ran is False
    assert outcome.answer is not None
    assert "ord_4471" in outcome.answer
    assert "UPS" in outcome.answer


async def test_read_investigation_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    store = InMemoryStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "read_investigation.json"),
            HTTPCommerceClient("http://commerce-mock", client=client),
            store,
            Settings(),
        )
        outcome = await service.handle("req_investigate", "cus_1042", GOAL)

    assert outcome.route.branch.value == "agent"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.run is not None
    assert len(outcome.run.steps) == 2
    first = outcome.run.steps[0]
    assert [r.tool for r in first.results] == ["list_payments", "get_refund_policy"]
    assert all(r.ok for r in first.results)
    payments = first.results[0]
    assert payments.data is not None
    assert payments.data["total"] == 2
    policy = first.results[1]
    assert policy.data is not None
    assert policy.data["policy_version"] == "v3"


async def test_featured_approved_refund_over_http(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    state = InMemoryStateStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "featured_refund.json"),
            HTTPCommerceClient("http://commerce-mock", client=client),
            InMemoryStore(),
            Settings(),
            state=state,
            approval_source=FixedApprovalSource("approved", "appr_001"),
        )
        outcome = await service.handle("req_demo_0001", "cus_1042", GOAL)

    assert outcome.route.branch.value == "agent"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.run is not None
    assert len(outcome.run.steps) == 4
    refund_result = outcome.run.steps[2].results[0]
    assert refund_result.ok is True
    assert refund_result.receipt is not None
    assert refund_result.receipt["payment_id"] == "pay_4471_b"
    assert refund_result.receipt["amount_cents"] == 4000
    assert refund_result.receipt["status"] == "succeeded"
    key = derive_idempotency_key("req_demo_0001", "pay_4471_b", 4000)
    entries = state.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    assert entries[0].idempotency_key == key
    approvals = state.approvals_for_run(outcome.run.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "approved"
    assert approvals[0].approver_id == "appr_001"
    with sqlite3.connect(db) as connection:
        refunds = connection.execute(
            "SELECT idempotency_key, payment_id, amount_cents, status FROM refunds"
        ).fetchall()
        refunded = connection.execute(
            "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
        ).fetchone()[0]
    assert refunds == [(key, "pay_4471_b", 4000, "succeeded")]
    assert refunded == 4000


async def test_timeout_then_retry_over_http(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    state = InMemoryStateStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        fault = await client.post(
            "/_faults",
            json={
                "endpoint": "POST /payments/*/refunds",
                "mode": "timeout-after-apply",
                "count": 1,
            },
        )
        assert fault.status_code == 200
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "timeout_retry.json"),
            HTTPCommerceClient("http://commerce-mock", client=client),
            InMemoryStore(),
            Settings(ledger_pending_ttl_seconds=0),
            state=state,
            approval_source=FixedApprovalSource("approved", "appr_001"),
        )
        outcome = await service.handle("req_demo_0001", "cus_1042", GOAL)

    assert outcome.stop_reason == StopReason.completed
    assert outcome.run is not None
    assert len(outcome.run.steps) == 5
    first_attempt = outcome.run.steps[2].results[0]
    assert first_attempt.ok is False
    assert first_attempt.error is not None
    assert first_attempt.error.code == "timeout"
    retry = outcome.run.steps[3].results[0]
    assert retry.ok is True
    assert retry.receipt is not None
    assert retry.receipt["status"] == "succeeded"
    entries = state.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    with sqlite3.connect(db) as connection:
        refunds = connection.execute(
            "SELECT payment_id, amount_cents, status FROM refunds"
        ).fetchall()
        refunded = connection.execute(
            "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
        ).fetchone()[0]
    assert refunds == [("pay_4471_b", 4000, "succeeded")]
    assert refunded == 4000


class Crash(BaseException):
    pass


class CrashOnSuccessStore(SQLiteStateStore):
    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path)
        self.crash_next_success = True

    def save_ledger(self, record: LedgerRecord) -> None:
        if record.status == "succeeded" and self.crash_next_success:
            self.crash_next_success = False
            raise Crash()
        super().save_ledger(record)


async def test_crash_after_mock_apply_resume_replays_receipt_once(tmp_path: Path) -> None:
    commerce_db = tmp_path / "commerce.db"
    reliable_db = tmp_path / "reliable.db"
    app = create_app(db_path=commerce_db)
    store = CrashOnSuccessStore(reliable_db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        commerce = HTTPCommerceClient("http://commerce-mock", client=client)
        first_loop = AgentLoop(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "featured_refund.json"),
            commerce,
            store,
            Settings(),
            state=store,
            approval_source=FixedApprovalSource("approved", "appr_001"),
        )
        with pytest.raises(Crash):
            await first_loop.run(
                "req_demo_0001", "cus_1042", GOAL, task_type=TaskType.refund_dispute
            )

        crashed_store = SQLiteStateStore(reliable_db)
        run = crashed_store.get_run_by_request("req_demo_0001")
        assert run is not None
        assert run.status == "running"
        assert len(crashed_store.steps_for(run.run_id)) == 2
        ledger = crashed_store.ledger_entries()
        assert len(ledger) == 1
        assert ledger[0].status == "pending"
        approvals = crashed_store.approvals_for_run(run.run_id)
        assert len(approvals) == 1
        assert approvals[0].status == "approved"
        with sqlite3.connect(commerce_db) as connection:
            assert connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1
            refunded = connection.execute(
                "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
            ).fetchone()[0]
            assert refunded == 4000

        resumed_store = SQLiteStateStore(reliable_db)
        resumed_loop = AgentLoop(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "featured_refund.json", start_turn=2),
            commerce,
            resumed_store,
            Settings(ledger_pending_ttl_seconds=0),
            state=resumed_store,
            approval_source=None,
        )
        result = await resumed_loop.run(
            "req_demo_0001", "cus_1042", GOAL, task_type=TaskType.refund_dispute
        )

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 4
    final_store = SQLiteStateStore(reliable_db)
    final_run = final_store.get_run(result.run_id)
    assert final_run is not None
    assert final_run.status == "completed"
    ledger = final_store.ledger_entries()
    assert len(ledger) == 1
    assert ledger[0].status == "succeeded"
    assert ledger[0].response_json is not None
    assert ledger[0].response_json["status"] == "succeeded"
    with sqlite3.connect(commerce_db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1
        refunded = connection.execute(
            "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
        ).fetchone()[0]
        assert refunded == 4000
