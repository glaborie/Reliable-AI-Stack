from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ras_contracts import (
    Proposal,
    StopReason,
    TaskType,
    ToolResult,
    ToolSchema,
)
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.context import (
    NUDGE_MESSAGE,
    ConfirmedFact,
    ContextBuilder,
    TurnSnapshot,
    action_log_line,
    facts_from_result,
    truncate_tool_payload,
)
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_state import InMemoryStateStore

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"


def _tools() -> list[ToolSchema]:
    return [
        ToolSchema(
            name="lookup_order",
            description="Look up an order.",
            parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        ),
        ToolSchema(
            name="finish",
            description="Finish the run.",
            parameters={"type": "object"},
        ),
    ]


def _turn(proposal_id: str) -> TurnSnapshot:
    proposal = Proposal(id=proposal_id, tool="lookup_order", args={"order_id": proposal_id})
    result = ToolResult(
        proposal_id=proposal_id,
        tool="lookup_order",
        ok=True,
        data={"order_id": proposal_id},
    )
    return TurnSnapshot(proposals=[proposal], results=[result])


def test_context_builder_returns_sections_in_order_with_hashes() -> None:
    builder = ContextBuilder(_tools())
    facts = [
        ConfirmedFact(key="order.ord_4471.status", value="paid", source="tool:lookup_order"),
        ConfirmedFact(key="policy.refund", value="full refund", source="policy:v3"),
        ConfirmedFact(key="customer.email", value="a@example.com", source="memory:semantic"),
        ConfirmedFact(key="past.issue", value="failed payment", source="memory:episodic"),
    ]
    action_log = ["step 1: lookup_order(ord_4471) -> order ord_4471 paid (8000c)"]
    turns = [_turn(f"p{index}") for index in range(1, 6)]

    built = builder.build(GOAL, facts, action_log, turns)

    assert built.prefix_messages[0].role == "system"
    assert "tool_registry_hash:" in built.prefix_messages[0].content
    assert builder.tool_registry_hash in built.prefix_messages[0].content
    assert built.prefix_messages[1].content == GOAL
    assert built.dynamic_messages[0].content.startswith("[confirmed_facts]\n")
    assert built.dynamic_messages[1].content.startswith("[action_log]\n")
    assert built.dynamic_messages[2].content == "[recent_turns]"
    facts_text = built.dynamic_messages[0].content
    for source in ("tool:lookup_order", "policy:v3", "memory:semantic", "memory:episodic"):
        assert source in facts_text
    fact_lines = facts_text.split("\n")[1:]
    parsed = [json.loads(line) for line in fact_lines]
    assert parsed[0] == {
        "key": "order.ord_4471.status",
        "value": "paid",
        "source": "tool:lookup_order",
    }
    assert action_log[0] in built.dynamic_messages[1].content
    assert len(built.ctx_hash) == 64
    assert len(built.prefix_hash) == 64
    assert len(built.tool_registry_hash) == 64
    assert built.context_tokens > 0


def test_prefix_hash_is_stable_while_dynamic_hash_changes() -> None:
    builder = ContextBuilder(_tools())
    first = builder.build(
        GOAL,
        [ConfirmedFact(key="a", value="1", source="tool:lookup_order")],
        ["step 1: x"],
        [_turn("p1")],
    )
    second = builder.build(
        GOAL,
        [ConfirmedFact(key="a", value="2", source="tool:lookup_order")],
        ["step 1: x", "step 2: y"],
        [_turn("p1"), _turn("p2")],
    )
    third = builder.build(GOAL, [], [], [])
    assert first.prefix_hash == second.prefix_hash == third.prefix_hash
    assert first.ctx_hash != second.ctx_hash
    assert ContextBuilder(_tools()).build(GOAL, [], [], []).prefix_hash == first.prefix_hash


def test_recent_turns_window_keeps_only_last_three_and_truncates_payloads() -> None:
    builder = ContextBuilder(_tools())
    turns = [_turn(f"p{index}") for index in range(1, 6)]
    payments = [
        {
            "payment_id": f"pay_4476_{index:02d}",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 0,
        }
        for index in range(1, 21)
    ]
    large_result = ToolResult(
        proposal_id="p_big",
        tool="list_payments",
        ok=True,
        data={
            "order_id": "ord_4476",
            "payments": payments,
            "truncated": True,
            "total": 25,
        },
        truncated=True,
        total_items=25,
    )
    turns.append(
        TurnSnapshot(
            proposals=[Proposal(id="p_big", tool="list_payments", args={"order_id": "ord_4476"})],
            results=[large_result],
        )
    )

    built = builder.build(GOAL, [], [], turns)

    recent_texts = [message.content for message in built.dynamic_messages[3:]]
    joined = "\n".join(recent_texts)
    assert "p1" not in joined
    assert "p2" not in joined
    assert "p3" not in joined
    assert "p4" in joined
    assert "p5" in joined
    assert "p_big" in joined
    tool_messages = [
        message.content for message in built.dynamic_messages[3:] if message.role == "tool"
    ]
    assert tool_messages
    truncated_text = tool_messages[-1]
    notice = json.loads(truncated_text)
    assert notice["truncated"] is True
    assert notice["shown"] == 20
    assert notice["total"] == 25
    assert len(notice["payload"]) <= 1200


def test_turns_render_openai_tool_calls_and_tool_call_ids() -> None:
    builder = ContextBuilder(_tools())
    built = builder.build(GOAL, [], [], [_turn("p1")])
    recent = built.dynamic_messages[3:]
    assistant = next(message for message in recent if message.role == "assistant")
    tool = next(message for message in recent if message.role == "tool")
    assert assistant.tool_calls == [
        {
            "id": "p1",
            "type": "function",
            "function": {"name": "lookup_order", "arguments": '{"order_id":"p1"}'},
        }
    ]
    assert tool.tool_call_id == "p1"


def test_truncate_tool_payload_leaves_small_payload_verbatim() -> None:
    small = ToolResult(
        proposal_id="p1",
        tool="lookup_order",
        ok=True,
        data={"order_id": "ord_4471"},
    )
    assert truncate_tool_payload(small) == small.model_dump_json()

    large = ToolResult(
        proposal_id="p2",
        tool="lookup_order",
        ok=True,
        data={"order_id": "ord_4471", "blob": "x" * 3000},
    )
    notice = json.loads(truncate_tool_payload(large))
    assert notice["truncated"] is True
    assert notice["token_truncated"] is True
    assert notice["shown"] == 1
    assert notice["total"] == 1
    assert len(notice["payload"]) == 1200


def test_truncate_tool_payload_reports_item_counts_for_non_payment_lists() -> None:
    items = [{"id": f"item_{index}", "blob": "x" * 300} for index in range(8)]
    result = ToolResult(
        proposal_id="p3",
        tool="list_items",
        ok=True,
        data={"items": items},
        truncated=True,
        total_items=12,
    )
    notice = json.loads(truncate_tool_payload(result))
    assert notice["truncated"] is True
    assert notice["shown"] == 8
    assert notice["total"] == 12
    assert notice["token_truncated"] is True


def test_prose_only_turn_renders_instructional_nudge() -> None:
    builder = ContextBuilder(_tools())
    built = builder.build(
        GOAL,
        [],
        [],
        [TurnSnapshot(proposals=[], results=[])],
        nudge_pending=True,
    )
    assert built.dynamic_messages[-1].role == "user"
    assert built.dynamic_messages[-1].content == NUDGE_MESSAGE
    without_nudge = builder.build(GOAL, [], [], [TurnSnapshot(proposals=[], results=[])])
    assert all(message.content != NUDGE_MESSAGE for message in without_nudge.dynamic_messages)


def test_action_log_line_matches_spec_example() -> None:
    proposal = Proposal(id="p2", tool="list_payments", args={"order_id": "ord_4471"})
    result = ToolResult(
        proposal_id="p2",
        tool="list_payments",
        ok=True,
        data={
            "order_id": "ord_4471",
            "payments": [
                {
                    "payment_id": "pay_4471_a",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 0,
                },
                {
                    "payment_id": "pay_4471_b",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 0,
                },
            ],
            "truncated": False,
            "total": 2,
        },
    )
    assert (
        action_log_line(2, proposal, result, None)
        == "step 2: list_payments(ord_4471) -> 2 payments "
        "(pay_4471_a 4000c captured, pay_4471_b 4000c captured)"
    )


def test_facts_from_result_use_provenance_labels() -> None:
    order = ToolResult(
        proposal_id="p1",
        tool="lookup_order",
        ok=True,
        data={"order_id": "ord_4471", "status": "paid"},
    )
    policy = ToolResult(
        proposal_id="p2",
        tool="get_refund_policy",
        ok=True,
        data={"policy_version": "v3", "text": "Refund in full."},
    )
    shipping = ToolResult(
        proposal_id="p3",
        tool="get_shipping_status",
        ok=True,
        data={"order_id": "ord_4471", "carrier": "UPS", "status": "in_transit"},
    )
    assert facts_from_result(order)[0].source == "tool:lookup_order"
    assert facts_from_result(policy)[0].source == "policy:v3"
    assert facts_from_result(policy)[0].key == "policy.refund"
    assert facts_from_result(shipping)[0].source == "external:mcp"


class ScriptedCommerce:
    def __init__(self) -> None:
        self.orders = {
            "ord_4471": {
                "order_id": "ord_4471",
                "customer_id": "cus_1042",
                "status": "paid",
                "items_summary": "2 x Studio Headphones",
                "total_cents": 8000,
                "created_at": "2026-12-20T10:00:00Z",
            },
            "ord_4473": {
                "order_id": "ord_4473",
                "customer_id": "cus_1042",
                "status": "paid",
                "items_summary": "1 x Studio Headphones",
                "total_cents": 4000,
                "created_at": "2026-12-20T12:00:00Z",
            },
        }
        self.payments = {
            "ord_4471": [
                {
                    "payment_id": "pay_4471_a",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 0,
                },
                {
                    "payment_id": "pay_4471_b",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 0,
                },
            ],
            "ord_4473": [
                {
                    "payment_id": "pay_4473_a",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 4000,
                }
            ],
        }
        self.refunds: dict[str, dict[str, Any]] = {}
        self.timeout_once = False

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        if order_id not in self.orders:
            raise OrderNotFound(f"No order `{order_id}`.")
        return copy.deepcopy(self.orders[order_id])

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        if order_id not in self.payments:
            raise OrderNotFound(f"No order `{order_id}`.")
        return copy.deepcopy(self.payments[order_id])

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }

    async def get_refund_policy(self) -> dict[str, Any]:
        return {
            "version": "v3",
            "text": "Refund the duplicate payment in full. No partial refunds.",
        }

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        if idempotency_key in self.refunds:
            return self.refunds[idempotency_key]
        from ras_state import RefundTimeout

        receipt = {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }
        self.refunds[idempotency_key] = receipt
        if self.timeout_once:
            self.timeout_once = False
            raise RefundTimeout("timeout after apply")
        return receipt


async def test_prefix_hash_identical_across_every_step_of_all_scripted_scenarios() -> None:
    scenarios = [
        "featured_read_only.json",
        "read_investigation.json",
        "featured_refund.json",
        "timeout_retry.json",
        "already_refunded.json",
    ]
    prefix_hashes: set[str] = set()
    for scenario_name in scenarios:
        commerce = ScriptedCommerce()
        if scenario_name == "timeout_retry.json":
            commerce.timeout_once = True
        settings = Settings(
            ledger_pending_ttl_seconds=0 if scenario_name == "timeout_retry.json" else 30
        )
        loop = AgentLoop(
            ScriptedModelClient(SCRIPTED / scenario_name),
            commerce,
            InMemoryStateStore(),
            settings,
            state=InMemoryStateStore(),
            approval_source=FixedApprovalSource("approved", "appr_001"),
        )
        result = await loop.run(
            "req_demo_0001",
            "cus_1042",
            GOAL,
            task_type=TaskType.refund_dispute,
        )
        assert result.stop_reason == StopReason.completed
        assert result.steps
        step_prefix_hashes = {step.prefix_hash for step in result.steps}
        assert len(step_prefix_hashes) == 1
        prefix_hashes.update(step_prefix_hashes)
    assert len(prefix_hashes) == 1
