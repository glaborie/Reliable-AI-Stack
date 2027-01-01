from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from ras_contracts import ApprovalRequest
from ras_state import ApprovalAnswer


class FixedApprovalSource:
    def __init__(
        self,
        decision: Literal["approved", "denied"] | None,
        approver_id: str | None = "appr_001",
    ) -> None:
        self._decision: Literal["approved", "denied"] | None = decision
        self._approver_id: str | None = approver_id

    async def decide(
        self,
        request: ApprovalRequest,
        *,
        actor_id: str,
    ) -> ApprovalAnswer | None:
        decision = self._decision
        if decision is None:
            return None
        return decision, self._approver_id


class CallbackApprovalSource:
    def __init__(
        self,
        callback: Callable[[ApprovalRequest], ApprovalAnswer | None],
    ) -> None:
        self._callback = callback

    async def decide(
        self,
        request: ApprovalRequest,
        *,
        actor_id: str,
    ) -> ApprovalAnswer | None:
        return self._callback(request)
