from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import ras_runtime.cli as cli_module
from ras_contracts import GateDecisionType, StopReason, TaskType
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.gate import compute_action_hash
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_state import InMemoryStateStore, RefundTimeout, derive_idempotency_key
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
    },
    "ord_4473": {
        "order_id": "ord_4473",
        "customer_id": "cus_1042",
        "status": "paid",
        "items_summary": "1 x Studio Headphones",
        "total_cents": 4000,
        "created_at": "2026-12-20T12:00:00Z",
    },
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
    ],
    "ord_4473": [
        {
            "payment_id": "pay_4473_a",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 4000,
        }
    ],
}


class FakeCommerce:
    def __init__(self) -> None:
        self.orders = copy.deepcopy(ORDERS)
        self.payments = copy.deepcopy(PAYMENTS)
        self.refunds: dict[str, dict[str, Any]] = {}
        self.refund_calls: list[dict[str, Any]] = []
        self.refunded_cents: dict[str, int] = {}
        self.timeout_after_apply_once = False

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        if order_id not in self.orders:
            raise OrderNotFound(f"No order `{order_id}`.")
        return self.orders[order_id]

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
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
        if self.timeout_after_apply_once:
            self.timeout_after_apply_once = False
            raise RefundTimeout("timeout after apply")
        return receipt


async def test_featured_approved_refund_executes_once() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        InMemoryStateStore(),
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert result.awaiting_approval is None
    assert len(result.steps) == 4
    refund_result = result.steps[2].results[0]
    assert refund_result.ok is True
    assert refund_result.receipt is not None
    assert refund_result.receipt["payment_id"] == "pay_4471_b"
    assert refund_result.receipt["amount_cents"] == 4000
    assert refund_result.receipt["status"] == "succeeded"
    assert len(commerce.refund_calls) == 1
    assert commerce.refunded_cents == {"pay_4471_b": 4000}
    assert len(commerce.refunds) == 1
    key = derive_idempotency_key(REQUEST_ID, "pay_4471_b", 4000)
    assert commerce.refund_calls[0]["idempotency_key"] == key
    entries = state.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    assert entries[0].idempotency_key == key
    assert entries[0].response_json == refund_result.receipt
    approvals = state.approvals_for_run(result.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "approved"
    assert approvals[0].approver_id == "appr_001"
    assert approvals[0].action_hash == compute_action_hash(
        result.run_id,
        "issue_refund",
        {
            "payment_id": "pay_4471_b",
            "amount_cents": 4000,
            "reason": "duplicate charge",
        },
        "v3",
    )


async def test_approval_denied_returns_instructional_error_and_finishes() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        InMemoryStateStore(),
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("denied", "appr_001"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert commerce.refunds == {}
    assert commerce.refunded_cents == {}
    assert state.ledger_entries() == []
    approvals = state.approvals_for_run(result.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "denied"
    assert approvals[0].approver_id == "appr_001"
    refund_result = result.steps[2].results[0]
    assert refund_result.ok is False
    assert refund_result.error is not None
    assert refund_result.error.code == "approval_denied"
    assert refund_result.error.try_next
    assert result.steps[3].results[0].tool == "finish"


async def test_self_approval_denied_by_four_eyes_and_recorded() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        InMemoryStateStore(),
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("approved", "cus_1042"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert commerce.refunds == {}
    assert state.ledger_entries() == []
    approvals = state.approvals_for_run(result.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "denied"
    assert approvals[0].approver_id == "cus_1042"
    refund_result = result.steps[2].results[0]
    assert refund_result.ok is False
    assert refund_result.error is not None
    assert refund_result.error.code == "approval_denied"


async def test_approval_expired_is_recorded_expired_and_no_refund_executes() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        InMemoryStateStore(),
        Settings(approval_ttl_seconds=0),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert commerce.refunds == {}
    assert state.ledger_entries() == []
    approvals = state.approvals_for_run(result.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "expired"
    refund_result = result.steps[2].results[0]
    assert refund_result.ok is False
    assert refund_result.error is not None
    assert refund_result.error.code == "approval_expired"


async def test_already_refunded_payment_gets_no_new_refund() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "already_refunded.json"),
        commerce,
        InMemoryStateStore(),
        Settings(),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert commerce.refunds == {}
    assert commerce.refund_calls == []
    assert state.ledger_entries() == []
    assert state.approvals_for_run(result.run_id) == []
    refund_step = result.steps[2]
    assert refund_step.gate_decisions[0].decision == GateDecisionType.deny
    assert refund_step.gate_decisions[0].check == "schema"
    refund_result = refund_step.results[0]
    assert refund_result.ok is False
    assert refund_result.error is not None
    assert refund_result.error.code == "policy_denied"


async def test_timeout_then_retry_returns_stored_receipt_and_one_refund() -> None:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    commerce.timeout_after_apply_once = True
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "timeout_retry.json"),
        commerce,
        InMemoryStateStore(),
        Settings(ledger_pending_ttl_seconds=0),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )

    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 5
    first_attempt = result.steps[2].results[0]
    assert first_attempt.ok is False
    assert first_attempt.error is not None
    assert first_attempt.error.code == "timeout"
    assert first_attempt.error.try_next
    retry = result.steps[3].results[0]
    assert retry.ok is True
    assert retry.receipt is not None
    assert retry.receipt["status"] == "succeeded"
    assert len(commerce.refunds) == 1
    assert commerce.refunded_cents == {"pay_4471_b": 4000}
    assert len(commerce.refund_calls) == 2
    assert (
        commerce.refund_calls[0]["idempotency_key"] == commerce.refund_calls[1]["idempotency_key"]
    )
    entries = state.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    approvals = state.approvals_for_run(result.run_id)
    assert len(approvals) == 1
    assert approvals[0].status == "approved"


def test_cli_approval_answer_yes_executes_refund(monkeypatch: Any, tmp_path: Path) -> None:
    commerce = FakeCommerce()
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    monkeypatch.setenv("RAS_DB_PATH", str(tmp_path / "reliable.db"))
    monkeypatch.setenv("RAS_TRACE_DIR", str(tmp_path / "traces"))
    result = CliRunner().invoke(
        cli_module.app,
        [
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
        ],
    )

    assert result.exit_code == 0
    assert "stop_reason=completed" in result.stdout
    assert "Approval required: Refund $40.00 on payment pay_4471_b" in result.stdout
    assert len(commerce.refunds) == 1


def test_cli_approval_answer_no_denies_refund(monkeypatch: Any, tmp_path: Path) -> None:
    commerce = FakeCommerce()
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    monkeypatch.setenv("RAS_DB_PATH", str(tmp_path / "reliable.db"))
    monkeypatch.setenv("RAS_TRACE_DIR", str(tmp_path / "traces"))
    result = CliRunner().invoke(
        cli_module.app,
        [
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
            "no",
        ],
    )

    assert result.exit_code == 0
    assert "stop_reason=completed" in result.stdout
    assert commerce.refunds == {}


def test_cli_interactive_approval_prompt_reads_yes(monkeypatch: Any, tmp_path: Path) -> None:
    commerce = FakeCommerce()
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    monkeypatch.setenv("RAS_DB_PATH", str(tmp_path / "reliable.db"))
    monkeypatch.setenv("RAS_TRACE_DIR", str(tmp_path / "traces"))
    result = CliRunner().invoke(
        cli_module.app,
        [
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
        ],
        input="y\n",
    )

    assert result.exit_code == 0
    assert "Approval required:" in result.stdout
    assert "stop_reason=completed" in result.stdout
    assert len(commerce.refunds) == 1
