from __future__ import annotations

from pathlib import Path

import httpx
from ras_commerce_mock.app import create_app
from ras_contracts import StopReason
from ras_runtime.commerce import HTTPCommerceClient
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_runtime.store import InMemoryStore

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = ROOT / "seed" / "scripted" / "featured_read_only.json"
GOAL = "I was charged twice for order 4471, please refund one of them"


async def test_featured_read_only_run_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    store = InMemoryStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        loop = AgentLoop(
            ScriptedModelClient(SCENARIO),
            HTTPCommerceClient("http://commerce-mock", client=client),
            store,
            Settings(),
        )
        result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    assert store.steps_for(result.run_id) == result.steps
    lookup = result.steps[0].results[0]
    assert lookup.ok is True
    assert lookup.data is not None
    assert lookup.data["order_id"] == "ord_4471"
    assert lookup.data["total_cents"] == 8000
    assert result.steps[1].results[0].tool == "finish"


async def test_order_status_workflow_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        commerce = HTTPCommerceClient("http://commerce-mock", client=client)
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "empty.json"),
            commerce,
            InMemoryStore(),
            Settings(),
        )
        outcome = await service.handle("req_status", "cus_1042", "Where is my order ord_4471?")

    assert outcome.route.branch.value == "fixed_workflow"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.agent_ran is False
    assert outcome.answer is not None
    assert "ord_4471" in outcome.answer
    assert "UPS" in outcome.answer


async def test_read_investigation_over_http(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    store = InMemoryStore()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        service = RequestService(
            ScriptedModelClient(ROOT / "seed" / "scripted" / "read_investigation.json"),
            HTTPCommerceClient("http://commerce-mock", client=client),
            store,
            Settings(),
        )
        outcome = await service.handle("req_investigate", "cus_1042", GOAL)

    assert outcome.route.branch.value == "agent"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.run is not None
    assert len(outcome.run.steps) == 2
    first = outcome.run.steps[0]
    assert [r.tool for r in first.results] == ["list_payments", "get_refund_policy"]
    assert all(r.ok for r in first.results)
    payments = first.results[0]
    assert payments.data is not None
    assert payments.data["total"] == 2
    policy = first.results[1]
    assert policy.data is not None
    assert policy.data["policy_version"] == "v3"
