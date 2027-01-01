from __future__ import annotations

from typing import Any

from ras_contracts import ModelRequest, ModelResponse


class CountingModelClient:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        return await self._inner.complete(req)
