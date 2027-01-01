from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

from ras_contracts import ApprovalRequest, GateDecisionType, Proposal, RouteBranch, TaskType
from ras_runtime.gate import (
    GateContext,
    PaymentSnapshot,
    PolicyConfig,
    compute_action_hash,
    evaluate,
)
from ras_state import (
    Approvals,
    InMemoryStateStore,
    LedgerExecutor,
    LedgerRecord,
    RefundRejected,
    RefundTimeout,
    derive_idempotency_key,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Gateway:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.receipts: dict[str, dict[str, Any]] = {}
        self.reject_next = 0
        self.timeout_next = 0
        self.timeout_after_apply_next = 0

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "payment_id": payment_id,
                "amount_cents": amount_cents,
                "reason": reason,
                "idempotency_key": idempotency_key,
            }
        )
        if idempotency_key in self.receipts:
            return self.receipts[idempotency_key]
        if self.reject_next > 0:
            self.reject_next -= 1
            raise RefundRejected("payment already refunded")
        if self.timeout_next > 0:
            self.timeout_next -= 1
            raise RefundTimeout("timed out before apply")
        receipt = {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T12:00:00+00:00",
        }
        self.receipts[idempotency_key] = receipt
        if self.timeout_after_apply_next > 0:
            self.timeout_after_apply_next -= 1
            raise RefundTimeout("timed out after apply")
        return receipt


def test_idempotency_key_matches_spec_derivation() -> None:
    expected = hashlib.sha256(b"req_demo_0001|pay_4471_b|4000").hexdigest()[:32]
    assert derive_idempotency_key("req_demo_0001", "pay_4471_b", 4000) == expected


async def test_ledger_pending_to_succeeded_receipt() -> None:
    store = InMemoryStateStore()
    gateway = Gateway()
    ledger = LedgerExecutor(store, gateway, pending_ttl_seconds=30, clock=Clock())

    result = await ledger.refund(
        request_id="req_1",
        run_id="run_1",
        step_no=1,
        payment_id="pay_4471_b",
        amount_cents=4000,
        reason="duplicate charge",
    )

    assert result.ok is True
    assert result.ledger_status == "succeeded"
    assert result.receipt is not None
    assert result.receipt["status"] == "succeeded"
    entries = store.ledger_entries()
    assert len(entries) == 1
    assert entries[0].status == "succeeded"
    assert entries[0].idempotency_key == derive_idempotency_key("req_1", "pay_4471_b", 4000)
    assert entries[0].response_json == result.receipt
    assert len(gateway.calls) == 1


async def test_ledger_succeeded_replay_returns_receipt_without_side_effect() -> None:
    store = InMemoryStateStore()
    gateway = Gateway()
    ledger = LedgerExecutor(store, gateway, pending_ttl_seconds=30, clock=Clock())
    kwargs = {
        "request_id": "req_1",
        "run_id": "run_1",
        "step_no": 1,
        "payment_id": "pay_4471_b",
        "amount_cents": 4000,
        "reason": "duplicate charge",
    }
    first = await ledger.refund(**kwargs)

    second = await ledger.refund(**kwargs)

    assert second.ok is True
    assert second.receipt == first.receipt
    assert len(gateway.calls) == 1
    assert len(store.ledger_entries()) == 1


async def test_ledger_fresh_pending_returns_in_progress_error() -> None:
    store = InMemoryStateStore()
    key = derive_idempotency_key("req_1", "pay_4471_b", 4000)
    store.save_ledger(
        LedgerRecord(
            idempotency_key=key,
            request_id="req_1",
            run_id="run_1",
            step_no=1,
            tool="issue_refund",
            target_id="pay_4471_b",
            amount_cents=4000,
            payload_hash="hash",
            status="pending",
            response_json=None,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    gateway = Gateway()
    ledger = LedgerExecutor(
        store, gateway, pending_ttl_seconds=30, clock=Clock(NOW + timedelta(seconds=5))
    )

    result = await ledger.refund(
        request_id="req_1",
        run_id="run_1",
        step_no=2,
        payment_id="pay_4471_b",
        amount_cents=4000,
        reason="duplicate charge",
    )

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "in_progress"
    assert result.error.try_next
    assert gateway.calls == []
    assert store.get_ledger(key) is not None
    assert store.get_ledger(key).status == "pending"  # type: ignore[union-attr]


async def test_ledger_stale_pending_is_reattempted_under_same_key() -> None:
    store = InMemoryStateStore()
    key = derive_idempotency_key("req_1", "pay_4471_b", 4000)
    store.save_ledger(
        LedgerRecord(
            idempotency_key=key,
            request_id="req_1",
            run_id="run_1",
            step_no=1,
            tool="issue_refund",
            target_id="pay_4471_b",
            amount_cents=4000,
            payload_hash="hash",
            status="pending",
            response_json=None,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    gateway = Gateway()
    ledger = LedgerExecutor(
        store, gateway, pending_ttl_seconds=30, clock=Clock(NOW + timedelta(seconds=31))
    )

    result = await ledger.refund(
        request_id="req_1",
        run_id="run_1",
        step_no=2,
        payment_id="pay_4471_b",
        amount_cents=4000,
        reason="duplicate charge",
    )

    assert result.ok is True
    assert gateway.calls[0]["idempotency_key"] == key
    record = store.get_ledger(key)
    assert record is not None
    assert record.status == "succeeded"
    assert len(store.ledger_entries()) == 1


async def test_ledger_failed_is_retryable() -> None:
    store = InMemoryStateStore()
    gateway = Gateway()
    gateway.reject_next = 1
    ledger = LedgerExecutor(store, gateway, pending_ttl_seconds=30, clock=Clock())
    kwargs = {
        "request_id": "req_1",
        "run_id": "run_1",
        "step_no": 1,
        "payment_id": "pay_4471_b",
        "amount_cents": 4000,
        "reason": "duplicate charge",
    }

    failed = await ledger.refund(**kwargs)
    assert failed.ok is False
    assert failed.error is not None
    assert failed.error.code == "refund_failed"
    assert failed.ledger_status == "failed"
    key = derive_idempotency_key("req_1", "pay_4471_b", 4000)
    record = store.get_ledger(key)
    assert record is not None
    assert record.status == "failed"

    retried = await ledger.refund(**kwargs)
    assert retried.ok is True
    assert retried.ledger_status == "succeeded"
    assert len(gateway.calls) == 2
    assert len(store.ledger_entries()) == 1
    record = store.get_ledger(key)
    assert record is not None
    assert record.status == "succeeded"


async def test_ledger_timeout_stays_pending_then_stale_retry_returns_receipt() -> None:
    store = InMemoryStateStore()
    gateway = Gateway()
    gateway.timeout_after_apply_next = 1
    clock = Clock()
    ledger = LedgerExecutor(store, gateway, pending_ttl_seconds=30, clock=clock)
    kwargs = {
        "request_id": "req_1",
        "run_id": "run_1",
        "step_no": 1,
        "payment_id": "pay_4471_b",
        "amount_cents": 4000,
        "reason": "duplicate charge",
    }

    timed_out = await ledger.refund(**kwargs)
    assert timed_out.ok is False
    assert timed_out.error is not None
    assert timed_out.error.code == "timeout"
    assert timed_out.error.try_next
    key = derive_idempotency_key("req_1", "pay_4471_b", 4000)
    record = store.get_ledger(key)
    assert record is not None
    assert record.status == "pending"

    in_progress = await ledger.refund(**kwargs)
    assert in_progress.ok is False
    assert in_progress.error is not None
    assert in_progress.error.code == "in_progress"
    assert len(gateway.calls) == 1

    clock.now = NOW + timedelta(seconds=31)
    retried = await ledger.refund(**kwargs)
    assert retried.ok is True
    assert retried.receipt is not None
    assert retried.receipt["status"] == "succeeded"
    assert len(gateway.calls) == 2
    assert len(store.ledger_entries()) == 1
    record = store.get_ledger(key)
    assert record is not None
    assert record.status == "succeeded"


def _approval_request(expires_in: timedelta = timedelta(seconds=300)) -> ApprovalRequest:
    return ApprovalRequest(
        approval_id="appr_1",
        action_hash="hash_1",
        display="Refund $40.00 on payment pay_4471_b for order ord_4471 — reason: duplicate charge",
        expires_at=NOW + expires_in,
    )


def test_approval_granted_and_expired_hashes() -> None:
    store = InMemoryStateStore()
    approvals = Approvals(store)
    approvals.request(_approval_request(), run_id="run_1", now=NOW)

    outcome = approvals.decide(
        "appr_1",
        approver_id="appr_001",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )

    assert outcome.decision == "approved"
    record = store.get_approval("appr_1")
    assert record is not None
    assert record.status == "approved"
    assert record.approver_id == "appr_001"
    assert approvals.approved_hashes("run_1", NOW) == ("hash_1",)
    assert approvals.approved_hashes("run_1", NOW + timedelta(seconds=301)) == ()


def test_approval_four_eyes_self_approval_recorded_denied() -> None:
    store = InMemoryStateStore()
    approvals = Approvals(store)
    approvals.request(_approval_request(), run_id="run_1", now=NOW)

    outcome = approvals.decide(
        "appr_1",
        approver_id="cus_1042",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )

    assert outcome.decision == "denied"
    record = store.get_approval("appr_1")
    assert record is not None
    assert record.status == "denied"
    assert record.approver_id == "cus_1042"
    assert approvals.approved_hashes("run_1", NOW) == ()


def test_approval_expired_grant_is_recorded_expired() -> None:
    store = InMemoryStateStore()
    approvals = Approvals(store)
    approvals.request(_approval_request(expires_in=timedelta(seconds=0)), run_id="run_1", now=NOW)

    outcome = approvals.decide(
        "appr_1",
        approver_id="appr_001",
        decision="approved",
        actor_id="cus_1042",
        now=NOW + timedelta(seconds=1),
    )

    assert outcome.decision == "expired"
    record = store.get_approval("appr_1")
    assert record is not None
    assert record.status == "expired"
    assert approvals.approved_hashes("run_1", NOW) == ()


def test_forged_approval_hash_and_changed_args_require_new_approval() -> None:
    proposal = Proposal(
        id="p1",
        tool="issue_refund",
        args={
            "payment_id": "pay_4471_b",
            "amount_cents": 4000,
            "reason": "duplicate charge",
        },
    )
    context = GateContext(
        branch=RouteBranch.agent,
        task_type=TaskType.refund_dispute,
        actor_id="cus_1042",
        run_id="run_1",
        request_id="req_1",
        approved_hashes=("forged_hash",),
        payment=PaymentSnapshot(
            payment_id="pay_4471_b",
            order_id="ord_4471",
            customer_id="cus_1042",
            amount_cents=4000,
            refunded_cents=0,
        ),
        now=NOW,
        scoped_credentials=("orders:read", "payments:read", "refunds:write"),
    )
    config = PolicyConfig()

    forged = evaluate(proposal, context, config)
    assert forged.decision == GateDecisionType.require_approval

    real_hash = compute_action_hash("run_1", "issue_refund", proposal.args, "v3")
    approved_context = context.model_copy(update={"approved_hashes": (real_hash,)})
    assert evaluate(proposal, approved_context, config).decision == GateDecisionType.allow

    changed = Proposal(
        id="p1",
        tool="issue_refund",
        args={
            "payment_id": "pay_4471_b",
            "amount_cents": 4000,
            "reason": "changed reason",
        },
    )
    assert evaluate(changed, approved_context, config).decision == GateDecisionType.require_approval
