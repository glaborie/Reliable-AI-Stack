from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ras_contracts import ModelRequest, ModelResponse, Proposal, ProposalBatch, Usage


class ScriptedModelClient:
    """Serves hand-written turns from a scenario fixture, in order."""

    def __init__(self, scenario_path: str | Path, start_turn: int = 0) -> None:
        payload = json.loads(Path(scenario_path).read_text())
        turns: Any = payload.get("turns") if isinstance(payload, dict) else payload
        if not isinstance(turns, list):
            raise ValueError("scripted scenario must hold a list of turns")
        if start_turn < 0:
            raise ValueError("start_turn must be non-negative")
        self._turns: list[dict[str, Any]] = turns
        self._index = start_turn

    async def complete(self, req: ModelRequest) -> ModelResponse:
        if self._index >= len(self._turns):
            raise RuntimeError(f"scripted scenario exhausted after {len(self._turns)} turns")
        turn = self._turns[self._index]
        self._index += 1
        batch = ProposalBatch(
            proposals=[Proposal.model_validate(item) for item in turn.get("proposals", [])],
            text=turn.get("text"),
        )
        usage = Usage.model_validate({"tokens_in": 0, "tokens_out": 0, **turn.get("usage", {})})
        return ModelResponse(batch=batch, usage=usage, raw={})
