from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from ras_contracts import ApprovalOutcome, ApprovalRequest


class FixedApprovalSource:
    def __init__(
        self,
        decision: Literal["approved", "denied", "expired"] | None,
        approver_id: str | None = "appr_001",
    ) -> None:
        self._decision: Literal["approved", "denied", "expired"] | None = decision
        self._approver_id: str | None = approver_id

    async def decide(
        self,
        request: ApprovalRequest,
        *,
        actor_id: str,
    ) -> ApprovalOutcome | None:
        decision = self._decision
        if decision is None:
            return None
        return ApprovalOutcome(
            approval_id=request.approval_id,
            decision=decision,
            approver_id=self._approver_id,
            decided_at=datetime.now(UTC),
        )


class CallbackApprovalSource:
    def __init__(
        self,
        callback: Callable[[ApprovalRequest], ApprovalOutcome | None],
    ) -> None:
        self._callback = callback

    async def decide(
        self,
        request: ApprovalRequest,
        *,
        actor_id: str,
    ) -> ApprovalOutcome | None:
        return self._callback(request)
