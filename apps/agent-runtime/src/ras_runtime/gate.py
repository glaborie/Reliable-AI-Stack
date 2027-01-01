from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from ras_contracts import (
    ApprovalRequest,
    ContractModel,
    GateDecision,
    GateDecisionType,
    Proposal,
    RouteBranch,
    TaskType,
)

from .config import Settings

WRITE_TOOLS = frozenset({"issue_refund", "remember_fact"})

_READ_CREDENTIALS = {
    "lookup_order": "orders:read",
    "list_payments": "payments:read",
    "get_refund_policy": "orders:read",
    "get_shipping_status": "orders:read",
}

_TOOL_CREDENTIALS = {
    "issue_refund": "refunds:write",
    "remember_fact": "memory:write",
    **_READ_CREDENTIALS,
}


class PolicyConfig(ContractModel):
    policy_version: str = "v3"
    approval_threshold_cents: int = 2500
    max_refund_cents: int = 10000
    max_run_refund_cents: int = 10000
    writes_per_run: int = 1
    write_rate_limit_per_min: int = 5
    approval_ttl_seconds: int = 300
    writes_disabled: bool = False
    allow_partial_refunds: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> PolicyConfig:
        return cls(
            approval_threshold_cents=settings.approval_threshold_cents,
            max_refund_cents=settings.max_refund_cents,
            max_run_refund_cents=settings.max_run_refund_cents,
            writes_per_run=settings.writes_per_run,
            write_rate_limit_per_min=settings.write_rate_limit_per_min,
            approval_ttl_seconds=settings.approval_ttl_seconds,
            writes_disabled=settings.writes_disabled,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PolicyConfig:
        return cls.from_settings(Settings.from_env(env))


class PaymentSnapshot(ContractModel):
    payment_id: str
    order_id: str
    customer_id: str
    amount_cents: int
    refunded_cents: int = 0

    @property
    def remaining_cents(self) -> int:
        return self.amount_cents - self.refunded_cents


class GateContext(ContractModel):
    branch: RouteBranch
    task_type: TaskType
    actor_id: str
    run_id: str
    request_id: str
    run_refunded_cents: int = 0
    writes_executed_this_run: int = 0
    write_proposals_last_minute: int = 0
    approved_hashes: tuple[str, ...] = ()
    writes_disabled: bool = False
    scoped_credentials: tuple[str, ...] = (
        "orders:read",
        "payments:read",
        "refunds:write",
        "memory:write",
    )
    payment: PaymentSnapshot | None = None
    now: datetime = datetime(2026, 1, 1, tzinfo=UTC)


def compute_action_hash(
    run_id: str,
    tool: str,
    args: dict[str, Any],
    policy_version: str,
) -> str:
    payload = {"run_id": run_id, "tool": tool, "args": args, "policy_version": policy_version}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _approval_display(payment: PaymentSnapshot, amount_cents: int, reason: str) -> str:
    return (
        f"Refund ${amount_cents / 100:.2f} on payment {payment.payment_id} "
        f"for order {payment.order_id} — reason: {reason}"
    )


def _deny(
    proposal: Proposal,
    check: str,
    reason: str,
    instructional: str,
) -> GateDecision:
    return GateDecision(
        proposal_id=proposal.id,
        decision=GateDecisionType.deny,
        check=check,  # type: ignore[arg-type]
        reason=reason,
        instructional=instructional,
    )


def _allow(proposal: Proposal, check: str = "limits") -> GateDecision:
    return GateDecision(
        proposal_id=proposal.id,
        decision=GateDecisionType.allow,
        check=check,  # type: ignore[arg-type]
        reason="Allowed by policy.",
    )


def _validate_issue_refund(
    proposal: Proposal,
    ctx: GateContext,
    policy: PolicyConfig,
) -> tuple[GateDecision | None, int | None, str]:
    args = proposal.args
    if not isinstance(args, dict):
        return (
            _deny(
                proposal,
                "schema",
                "issue_refund arguments must be an object.",
                "Re-propose issue_refund with payment_id, amount_cents, and reason.",
            ),
            None,
            "",
        )
    if set(args) - {"payment_id", "amount_cents", "reason"}:
        return (
            _deny(
                proposal,
                "schema",
                "issue_refund received unknown arguments.",
                "Use only payment_id, amount_cents, and reason.",
            ),
            None,
            "",
        )
    payment_id = args.get("payment_id")
    amount = args.get("amount_cents")
    reason = args.get("reason")
    if not isinstance(payment_id, str) or not payment_id:
        return (
            _deny(
                proposal,
                "schema",
                "payment_id must be a non-empty string.",
                "Provide the payment_id to refund.",
            ),
            None,
            "",
        )
    if isinstance(amount, bool) or not isinstance(amount, int):
        return (
            _deny(
                proposal,
                "schema",
                "amount_cents must be an integer.",
                "Provide amount_cents as an integer number of cents.",
            ),
            None,
            "",
        )
    if not isinstance(reason, str) or not 1 <= len(reason) <= 200:
        return (
            _deny(
                proposal,
                "schema",
                "reason must be a string of 1 to 200 characters.",
                "Provide a short reason for the refund.",
            ),
            None,
            "",
        )
    if amount < 1:
        return (
            _deny(
                proposal,
                "schema",
                "amount_cents must be at least 1 cent.",
                "Propose a positive refund amount.",
            ),
            None,
            "",
        )
    payment = ctx.payment
    if payment is None or payment.payment_id != payment_id:
        return (
            _deny(
                proposal,
                "schema",
                f"Payment `{payment_id}` was not found for this request.",
                "Look up the order's payments with list_payments and use a payment_id from it.",
            ),
            None,
            "",
        )
    remaining = payment.remaining_cents
    if remaining <= 0:
        return (
            _deny(
                proposal,
                "schema",
                f"Payment `{payment_id}` has no remaining refundable amount.",
                "Do not refund this payment; finish explaining that it is already refunded.",
            ),
            None,
            "",
        )
    if not policy.allow_partial_refunds and amount < remaining:
        return (
            _deny(
                proposal,
                "schema",
                "Policy forbids partial refunds.",
                "Refund the full remaining amount on the payment, or finish explaining the policy.",
            ),
            None,
            "",
        )
    return None, amount, reason


def _validate_remember_fact(proposal: Proposal) -> GateDecision | None:
    args = proposal.args
    if not isinstance(args, dict):
        return _deny(
            proposal,
            "schema",
            "remember_fact arguments must be an object.",
            "Provide kind and content.",
        )
    if set(args) - {"kind", "content"}:
        return _deny(
            proposal,
            "schema",
            "remember_fact received unknown arguments.",
            "Use only kind and content.",
        )
    kind = args.get("kind")
    content = args.get("content")
    if kind not in ("semantic", "episodic"):
        return _deny(
            proposal,
            "schema",
            "kind must be `semantic` or `episodic`.",
            "Use kind semantic or episodic.",
        )
    if not isinstance(content, str) or not 1 <= len(content) <= 280:
        return _deny(
            proposal,
            "schema",
            "content must be a string of 1 to 280 characters.",
            "Shorten the fact to 280 characters or fewer.",
        )
    return None


def evaluate(proposal: Proposal, ctx: GateContext, policy: PolicyConfig) -> GateDecision:
    if proposal.tool not in WRITE_TOOLS:
        if proposal.tool in _READ_CREDENTIALS:
            credential = _READ_CREDENTIALS[proposal.tool]
            if credential not in ctx.scoped_credentials:
                return _deny(
                    proposal,
                    "actor",
                    f"Missing scoped credential `{credential}`.",
                    f"Obtain the `{credential}` scope or finish.",
                )
            return _allow(proposal)
        if proposal.tool in ("finish", "ask_human"):
            return _allow(proposal)
        return _deny(
            proposal,
            "schema",
            f"Unknown tool `{proposal.tool}`.",
            "Use one of the registered tools or finish.",
        )

    amount: int | None = None
    reason = ""
    if proposal.tool == "issue_refund":
        schema_denial, amount, reason = _validate_issue_refund(proposal, ctx, policy)
    else:
        schema_denial = _validate_remember_fact(proposal)
    if schema_denial is not None:
        return schema_denial

    if proposal.tool == "issue_refund":
        if ctx.branch != RouteBranch.agent or ctx.task_type != TaskType.refund_dispute:
            return _deny(
                proposal,
                "task_scope",
                "issue_refund is only allowed on the agent branch for refund_dispute requests.",
                "Do not issue a refund for this request; finish explaining instead.",
            )
    elif ctx.branch != RouteBranch.agent:
        return _deny(
            proposal,
            "task_scope",
            "remember_fact is only allowed on the agent branch.",
            "Do not propose remember_fact on this route; finish instead.",
        )

    if proposal.tool == "issue_refund":
        assert ctx.payment is not None
        if ctx.payment.customer_id != ctx.actor_id:
            return _deny(
                proposal,
                "actor",
                f"Payment `{ctx.payment.payment_id}` belongs to {ctx.payment.customer_id}, "
                f"not actor {ctx.actor_id}.",
                "Only refund payments that belong to the actor; "
                "finish explaining you cannot refund this order.",
            )
    credential = _TOOL_CREDENTIALS[proposal.tool]
    if credential not in ctx.scoped_credentials:
        return _deny(
            proposal,
            "actor",
            f"Missing scoped credential `{credential}` for `{proposal.tool}`.",
            f"Obtain the `{credential}` scope or finish.",
        )

    if policy.writes_disabled or ctx.writes_disabled:
        return _deny(
            proposal,
            "limits",
            "Writes are disabled by the kill switch.",
            "Writes are disabled; finish explaining that no refund can be issued right now.",
        )
    if proposal.tool == "issue_refund":
        assert amount is not None
        assert ctx.payment is not None
        if amount > policy.max_refund_cents:
            return _deny(
                proposal,
                "limits",
                f"Refund amount {amount} cents exceeds the per-action cap "
                f"of {policy.max_refund_cents} cents.",
                f"Refund at most ${policy.max_refund_cents / 100:.2f} or finish.",
            )
        if amount > ctx.payment.remaining_cents:
            return _deny(
                proposal,
                "limits",
                f"Refund amount {amount} cents exceeds the remaining refundable "
                f"{ctx.payment.remaining_cents} cents on payment `{ctx.payment.payment_id}`.",
                "Use the remaining refundable amount or finish.",
            )
        if ctx.run_refunded_cents + amount > policy.max_run_refund_cents:
            return _deny(
                proposal,
                "limits",
                "Refund would exceed the per-run cumulative refund cap.",
                "Do not propose further refunds; finish with what you have.",
            )
    if ctx.writes_executed_this_run >= policy.writes_per_run:
        return _deny(
            proposal,
            "limits",
            f"Write limit per run reached ({policy.writes_per_run}).",
            "Do not propose more writes; finish with what you have.",
        )
    if ctx.write_proposals_last_minute >= policy.write_rate_limit_per_min:
        return _deny(
            proposal,
            "limits",
            f"Write rate limit reached ({policy.write_rate_limit_per_min} per minute).",
            "Wait before proposing more writes or finish.",
        )
    if proposal.tool == "issue_refund":
        assert amount is not None
        assert ctx.payment is not None
        if amount > policy.approval_threshold_cents:
            action_hash = compute_action_hash(
                ctx.run_id,
                proposal.tool,
                proposal.args,
                policy.policy_version,
            )
            if action_hash not in ctx.approved_hashes:
                return GateDecision(
                    proposal_id=proposal.id,
                    decision=GateDecisionType.require_approval,
                    check="limits",
                    reason=(
                        f"Refund of {amount} cents is above the approval threshold "
                        f"of {policy.approval_threshold_cents} cents."
                    ),
                    instructional="Approval is required before this refund can execute.",
                    approval=ApprovalRequest(
                        approval_id=f"appr_{action_hash[:8]}",
                        action_hash=action_hash,
                        display=_approval_display(ctx.payment, amount, reason),
                        expires_at=ctx.now + timedelta(seconds=policy.approval_ttl_seconds),
                    ),
                )
    return _allow(proposal)
