from __future__ import annotations

from ras_state import InMemoryStateStore, StepRecord
from ras_state import StateStore as Store


class InMemoryStore(InMemoryStateStore):
    pass


__all__ = ["InMemoryStore", "StepRecord", "Store"]
