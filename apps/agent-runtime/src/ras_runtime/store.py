from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from ras_contracts import GateDecision, Proposal, ToolResult


@dataclass(frozen=True)
class StepRecord:
    run_id: str
    step_no: int
    ctx_hash: str
    prefix_hash: str
    proposals: list[Proposal]
    results: list[ToolResult]
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    created_at: datetime
    gate_decisions: list[GateDecision] = field(default_factory=list)


class Store(Protocol):
    def save_step(self, step: StepRecord) -> None: ...

    def steps_for(self, run_id: str) -> list[StepRecord]: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._steps: dict[str, list[StepRecord]] = {}

    def save_step(self, step: StepRecord) -> None:
        self._steps.setdefault(step.run_id, []).append(step)

    def steps_for(self, run_id: str) -> list[StepRecord]:
        return list(self._steps.get(run_id, []))
