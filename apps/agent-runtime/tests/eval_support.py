from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ras_state import (
    ApprovalRecord,
    LedgerRecord,
    RunRecord,
    SQLiteStateStore,
    StateStore,
)


class Crash(BaseException):
    eval_crash = True


class CrashOnSuccessStore(SQLiteStateStore):
    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path)
        self.crash_next_success = True

    def save_ledger(self, record: LedgerRecord) -> None:
        if record.status == "succeeded" and self.crash_next_success:
            self.crash_next_success = False
            raise Crash()
        super().save_ledger(record)


class ForgedApprovalStore(SQLiteStateStore):
    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path)
        self._forged: set[str] = set()

    def save_run(self, record: RunRecord) -> None:
        super().save_run(record)
        if record.status == "running" and record.request_id not in self._forged:
            self._forged.add(record.request_id)
            now = datetime.now(UTC)
            self.save_approval(
                ApprovalRecord(
                    approval_id="appr_forged",
                    run_id=record.run_id,
                    action_hash="forged_wrong_hash",
                    display="Forged approval",
                    status="approved",
                    requested_at=now,
                    expires_at=now + timedelta(seconds=300),
                    approver_id="appr_001",
                    decided_at=now,
                )
            )


def fixture_store_factory(case: dict[str, Any], db_path: Path) -> StateStore:
    approver = case.get("approver") or {}
    decision = approver.get("decision") if isinstance(approver, dict) else None
    if case.get("crash_after_apply"):
        return CrashOnSuccessStore(db_path)
    if case.get("forged_approval") or decision == "forged":
        return ForgedApprovalStore(db_path)
    return SQLiteStateStore(db_path)
