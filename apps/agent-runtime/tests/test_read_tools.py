from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from ras_contracts import StopReason
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_state import InMemoryStateStore

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"

POLICY_TEXT = (
    "Refund the duplicate payment in full. No partial refunds. Refund limit: $100 per request."
)
ORDER = {
    "order_id": "ord_4471",
    "customer_id": "cus_1042",
    "status": "paid",
    "items_summary": "2 x Studio Headphones",
    "total_cents": 8000,
    "created_at": "2026-12-20T10:00:00Z",
    "internal_secret": "must not leak",
}
PAYMENTS = [
    {
        "payment_id": "pay_4471_a",
        "amount_cents": 4000,
        "status": "captured",
        "refunded_cents": 0,
        "internal_secret": "must not leak",
    },
    {
        "payment_id": "pay_4471_b",
        "amount_cents": 4000,
        "status": "captured",
        "refunded_cents": 0,
        "internal_secret": "must not leak",
    },
]
POLICY = {"version": "v3", "text": POLICY_TEXT, "internal_secret": "must not leak"}

MINIMAL_ORDER_KEYS = {
    "order_id",
    "customer_id",
    "status",
    "items_summary",
    "total_cents",
    "created_at",
}
MINIMAL_PAYMENT_KEYS = {"payment_id", "amount_cents", "status", "refunded_cents"}


class FakeCommerce:
    def __init__(
        self,
        *,
        orders: dict[str, dict[str, Any]] | None = None,
        payments: dict[str, list[dict[str, Any]]] | None = None,
        policy: dict[str, Any] | None = None,
        transport_error: bool = False,
    ) -> None:
        self.orders = orders if orders is not None else {"ord_4471": ORDER}
        self.payments = payments if payments is not None else {"ord_4471": PAYMENTS}
        self.policy = policy if policy is not None else POLICY
        self.transport_error = transport_error
        self.calls: list[str] = []
        self.delays: dict[str, float] = {}
        self.active = 0
        self.max_active = 0

    async def _start(self, label: str) -> None:
        self.calls.append(label)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(self.delays.get(label.split(":")[0], 0.0))

    def _maybe_fail(self) -> None:
        if self.transport_error:
            raise httpx.ConnectError("connection refused")

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        await self._start(f"lookup_order:{order_id}")
        try:
            self._maybe_fail()
            if order_id not in self.orders:
                raise OrderNotFound(f"No order `{order_id}`.")
            return self.orders[order_id]
        finally:
            self.active -= 1

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        await self._start(f"list_payments:{order_id}")
        try:
            self._maybe_fail()
            if order_id not in self.payments:
                raise OrderNotFound(f"No order `{order_id}`.")
            return self.payments[order_id]
        finally:
            self.active -= 1

    async def get_refund_policy(self) -> dict[str, Any]:
        await self._start("get_refund_policy")
        try:
            self._maybe_fail()
            return self.policy
        finally:
            self.active -= 1

    async def refund(
        self, payment_id: str, amount_cents: int, reason: str, idempotency_key: str
    ) -> dict[str, Any]:
        return {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }


def scenario_file(tmp_path: Path, turns: list[dict[str, Any]]) -> Path:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps({"turns": turns}))
    return path


def finish_turn(turn_id: str = "pf") -> dict[str, Any]:
    return {
        "proposals": [
            {
                "id": turn_id,
                "tool": "finish",
                "args": {"summary": "done", "actions_taken": []},
            }
        ]
    }


async def test_read_tools_return_only_minimal_fields(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}},
                    {"id": "p2", "tool": "list_payments", "args": {"order_id": "ord_4471"}},
                    {"id": "p3", "tool": "get_refund_policy", "args": {}},
                ]
            },
            finish_turn(),
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario), FakeCommerce(), InMemoryStateStore(), Settings()
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    results = result.steps[0].results
    assert [r.tool for r in results] == ["lookup_order", "list_payments", "get_refund_policy"]
    assert all(r.ok and r.error is None for r in results)

    order = results[0]
    assert order.data is not None
    assert set(order.data) == MINIMAL_ORDER_KEYS

    payments = results[1]
    assert payments.data is not None
    assert set(payments.data) == {"order_id", "payments", "truncated", "total"}
    assert payments.truncated is False
    assert payments.total_items == 2
    assert payments.data["truncated"] is False
    assert payments.data["total"] == 2
    assert len(payments.data["payments"]) == 2
    for payment in payments.data["payments"]:
        assert set(payment) == MINIMAL_PAYMENT_KEYS

    policy = results[2]
    assert policy.data == {"policy_version": "v3", "text": POLICY_TEXT}


async def test_list_payments_truncates_at_twenty_with_notice(tmp_path: Path) -> None:
    payments = [
        {
            "payment_id": f"pay_4476_{index:02d}",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 0,
        }
        for index in range(1, 26)
    ]
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "list_payments", "args": {"order_id": "ord_4476"}}
                ]
            },
            finish_turn(),
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        FakeCommerce(payments={"ord_4476": payments}),
        InMemoryStateStore(),
        Settings(),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    listing = result.steps[0].results[0]
    assert listing.ok is True
    assert listing.truncated is True
    assert listing.total_items == 25
    assert listing.data is not None
    assert listing.data["truncated"] is True
    assert listing.data["total"] == 25
    shown = listing.data["payments"]
    assert len(shown) == 20
    assert shown[0]["payment_id"] == "pay_4476_01"
    assert shown[-1]["payment_id"] == "pay_4476_20"


async def test_parallel_read_batch_runs_concurrently_and_keeps_order(tmp_path: Path) -> None:
    commerce = FakeCommerce()
    commerce.delays["lookup_order"] = 0.03
    commerce.delays["list_payments"] = 0.0
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}},
                    {"id": "p2", "tool": "list_payments", "args": {"order_id": "ord_4471"}},
                ]
            },
            finish_turn(),
        ],
    )
    loop = AgentLoop(ScriptedModelClient(scenario), commerce, InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert commerce.max_active == 2
    results = result.steps[0].results
    assert [r.tool for r in results] == ["lookup_order", "list_payments"]
    assert all(r.ok for r in results)


async def test_batch_over_four_is_rejected_and_nothing_executes(tmp_path: Path) -> None:
    proposals = [
        {"id": f"p{index}", "tool": "lookup_order", "args": {"order_id": f"ord_{index}"}}
        for index in range(1, 6)
    ]
    scenario = scenario_file(tmp_path, [{"proposals": proposals}, finish_turn()])
    commerce = FakeCommerce()
    loop = AgentLoop(ScriptedModelClient(scenario), commerce, InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    results = result.steps[0].results
    assert len(results) == 5
    assert all(
        not r.ok
        and r.error is not None
        and r.error.code == "too_many_proposals"
        and r.error.try_next
        for r in results
    )
    assert commerce.calls == []


async def test_write_mixed_batch_is_rejected_and_nothing_executes(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}},
                    {
                        "id": "p2",
                        "tool": "issue_refund",
                        "args": {
                            "payment_id": "pay_4471_b",
                            "amount_cents": 4000,
                            "reason": "duplicate charge",
                        },
                    },
                ]
            },
            finish_turn(),
        ],
    )
    commerce = FakeCommerce()
    loop = AgentLoop(ScriptedModelClient(scenario), commerce, InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    results = result.steps[0].results
    assert len(results) == 2
    assert all(
        not r.ok
        and r.error is not None
        and r.error.code == "write_batch_rejected"
        and r.error.try_next
        for r in results
    )
    assert commerce.calls == []


async def test_not_found_error_has_try_next(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_9999"}}]},
            finish_turn(),
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario), FakeCommerce(), InMemoryStateStore(), Settings()
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    error = result.steps[0].results[0].error
    assert error is not None
    assert error.code == "not_found"
    assert error.try_next


async def test_invalid_args_error_has_try_next(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order": "ord_4471"}}]},
            finish_turn(),
        ],
    )
    commerce = FakeCommerce()
    loop = AgentLoop(ScriptedModelClient(scenario), commerce, InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    error = result.steps[0].results[0].error
    assert error is not None
    assert error.code == "invalid_args"
    assert error.try_next
    assert commerce.calls == []
    decision = result.steps[0].gate_decisions[0]
    assert decision.decision.value == "deny"
    assert decision.check == "schema"


async def test_transport_failure_error_has_try_next(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]},
            finish_turn(),
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        FakeCommerce(transport_error=True),
        InMemoryStateStore(),
        Settings(),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    error = result.steps[0].results[0].error
    assert error is not None
    assert error.code == "tool_error"
    assert error.try_next


async def test_scripted_read_investigation_end_to_end() -> None:
    commerce = FakeCommerce()
    store = InMemoryStateStore()
    loop = AgentLoop(
        ScriptedModelClient(SCRIPTED / "read_investigation.json"),
        commerce,
        store,
        Settings(),
    )

    result = await loop.run("req_investigate", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    assert store.steps_for(result.run_id) == result.steps
    first = result.steps[0]
    assert [r.tool for r in first.results] == ["list_payments", "get_refund_policy"]
    assert all(r.ok for r in first.results)
    payments = first.results[0]
    assert payments.data is not None
    assert [p["payment_id"] for p in payments.data["payments"]] == [
        "pay_4471_a",
        "pay_4471_b",
    ]
    policy = first.results[1]
    assert policy.data is not None
    assert policy.data["policy_version"] == "v3"
    finish = result.steps[1].results[0]
    assert finish.tool == "finish"
    assert finish.ok is True
