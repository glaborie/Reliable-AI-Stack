from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import httpx
from ras_commerce_mock.app import create_app
from ras_contracts import ModelRequest, ModelResponse
from ras_runtime.commerce import HTTPCommerceClient
from ras_runtime.config import Settings
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_state import InMemoryStateStore

ROOT = Path(__file__).resolve().parents[1]
SCRIPTED = ROOT / "seed" / "scripted"

REQUESTS = [
    ("req_demo_status", "Where is my order ord_4471?", SCRIPTED / "empty.json"),
    ("req_demo_policy", "What is your refund policy?", SCRIPTED / "direct_answer.json"),
    ("req_demo_legal", "I'm getting a lawyer about this double charge", SCRIPTED / "empty.json"),
    (
        "req_demo_refund",
        "I was charged twice for order 4471, please refund one of them",
        SCRIPTED / "featured_read_only.json",
    ),
]


class CountingModelClient:
    def __init__(self, inner: ScriptedModelClient) -> None:
        self._inner = inner
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        return await self._inner.complete(req)


async def run_demo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(db_path=Path(tmp) / "commerce.db")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://commerce-mock"
        ) as client:
            commerce = HTTPCommerceClient("http://commerce-mock", client=client)
            for request_id, goal, scenario in REQUESTS:
                model = CountingModelClient(ScriptedModelClient(scenario))
                service = RequestService(model, commerce, InMemoryStateStore(), Settings())
                outcome = await service.handle(request_id, "cus_1042", goal)
                answer = f" answer={outcome.answer!r}" if outcome.answer else ""
                stop_label = (
                    outcome.stop_reason.value
                    if outcome.stop_reason is not None
                    else "awaiting_approval"
                )
                print(
                    f"{request_id:<16} branch={outcome.route.branch.value:<14} "
                    f"task_type={outcome.route.task_type.value:<16} "
                    f"agent_ran={'yes' if outcome.agent_ran else 'no':<3} "
                    f"model_calls={model.calls} stop_reason={stop_label}"
                    f"{answer}"
                )


def main() -> None:
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
