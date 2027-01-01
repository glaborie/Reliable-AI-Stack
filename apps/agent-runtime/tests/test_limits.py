from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from ras_contracts import (
    ModelRequest,
    ModelResponse,
    Proposal,
    ProposalBatch,
    StopReason,
    TaskType,
    ToolResult,
    Usage,
)
from ras_evals.tracing import load_trace
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop, limit_stop_reason
from ras_runtime.model_client import ScriptedModelClient
from ras_state import InMemoryStateStore, RunRecord, StepRecord

GOAL = "I was charged twice for order 4471, please refund one of them"
ORDER = {
    "order_id": "ord_4471",
    "customer_id": "cus_1042",
    "status": "paid",
    "items_summary": "2 x Studio Headphones",
    "total_cents": 8000,
    "created_at": "2026-12-20T10:00:00Z",
}


class StubCommerce:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.calls.append(f"lookup_order:{order_id}")
        return {**ORDER, "order_id": order_id}

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        self.calls.append(f"list_payments:{order_id}")
        return [
            {
                "payment_id": "pay_4471_a",
                "amount_cents": 4000,
                "status": "captured",
                "refunded_cents": 0,
            }
        ]

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }

    async def get_refund_policy(self) -> dict[str, Any]:
        return {"version": "v3", "text": "Refund the duplicate payment in full."}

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


class RecordingScripted(ScriptedModelClient):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.requests: list[ModelRequest] = []

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.requests.append(req)
        return await super().complete(req)


class FailIfCalledClient:
    async def complete(self, req: ModelRequest) -> ModelResponse:
        raise AssertionError("model must not be called")


class EndlessReadsClient:
    def __init__(self) -> None:
        self.calls = 0
        self.requests: list[ModelRequest] = []

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        self.requests.append(req)
        proposal = Proposal(
            id=f"p{self.calls}",
            tool="lookup_order",
            args={"order_id": f"ord_{self.calls}"},
        )
        return ModelResponse(
            batch=ProposalBatch(proposals=[proposal]),
            usage=Usage(tokens_in=0, tokens_out=0),
            raw={},
        )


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


def test_default_limit_settings_match_spec() -> None:
    settings = Settings()
    assert settings.max_steps == 12
    assert settings.max_tokens == 20000
    assert settings.max_context_tokens == 6000
    assert settings.max_wall_seconds == 60
    assert settings.max_cost_usd == Decimal("0.10")


@pytest.mark.parametrize(
    ("steps", "tokens", "elapsed", "cost", "expected"),
    [
        (11, 19999, 59.9, Decimal("0.09"), None),
        (12, 0, 0.0, Decimal("0"), StopReason.limit_steps),
        (0, 20000, 0.0, Decimal("0"), StopReason.limit_tokens),
        (0, 0, 60.0, Decimal("0"), StopReason.limit_time),
        (0, 0, 0.0, Decimal("0.10"), StopReason.limit_cost),
        (12, 20000, 60.0, Decimal("0.10"), StopReason.limit_steps),
        (0, 20000, 60.0, Decimal("0.10"), StopReason.limit_tokens),
        (0, 0, 60.0, Decimal("0.10"), StopReason.limit_time),
    ],
)
def test_limit_stop_reason_table(
    steps: int,
    tokens: int,
    elapsed: float,
    cost: Decimal,
    expected: StopReason | None,
) -> None:
    assert (
        limit_stop_reason(
            steps=steps,
            tokens=tokens,
            elapsed_seconds=elapsed,
            cost_usd=cost,
            settings=Settings(),
        )
        == expected
    )


async def test_limit_steps_at_12_stops_before_13th_call() -> None:
    client = EndlessReadsClient()
    loop = AgentLoop(client, StubCommerce(), InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_steps
    assert len(result.steps) == 12
    assert client.calls == 12


async def test_limit_tokens_at_20000(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}
                ],
                "usage": {"tokens_in": 10001, "tokens_out": 10000},
            }
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario), StubCommerce(), InMemoryStateStore(), Settings()
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_tokens
    assert len(result.steps) == 1


async def test_context_cap_counts_as_limit_tokens() -> None:
    loop = AgentLoop(
        FailIfCalledClient(),
        StubCommerce(),
        InMemoryStateStore(),
        Settings(max_context_tokens=10),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_tokens
    assert result.steps == []
    assert result.detail is not None
    assert "context tokens" in result.detail


async def test_limit_time_at_default_60(tmp_path: Path) -> None:
    store = InMemoryStateStore()
    started = datetime.now(UTC) - timedelta(seconds=61)
    store.save_run(
        RunRecord(
            run_id="run_old",
            request_id="req_1",
            actor_id="cus_1042",
            goal=GOAL,
            route_json={"branch": "agent", "task_type": "unspecified"},
            status="running",
            stop_reason=None,
            started_at=started,
            ended_at=None,
        )
    )
    loop = AgentLoop(
        FailIfCalledClient(),
        StubCommerce(),
        store,
        Settings(trace_dir=str(tmp_path / "traces")),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_time
    assert result.steps == []


async def test_limit_cost_at_default_010(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}
                ],
                "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": "0.10"},
            }
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario), StubCommerce(), InMemoryStateStore(), Settings()
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_cost
    assert len(result.steps) == 1


async def test_final_step_restricts_tools_to_finish_and_ask_human(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]},
            finish_turn(),
        ],
    )
    client = RecordingScripted(scenario)
    loop = AgentLoop(client, StubCommerce(), InMemoryStateStore(), Settings(max_steps=2))

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(client.requests) == 2
    first_tools = client.requests[0]
    assert "lookup_order" in first_tools.allow_tools
    assert "finish" in first_tools.allow_tools
    assert "ask_human" in first_tools.allow_tools
    final_tools = client.requests[1]
    assert final_tools.allow_tools == ["finish", "ask_human"]
    assert [tool.name for tool in final_tools.tools] == ["finish", "ask_human"]


async def test_final_step_rejects_non_final_tool(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [{"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]}],
    )
    commerce = StubCommerce()
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        commerce,
        InMemoryStateStore(),
        Settings(max_steps=1),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_steps
    error = result.steps[0].results[0].error
    assert error is not None
    assert error.code == "tool_not_allowed"
    assert error.try_next is not None
    assert commerce.calls == []


async def test_stuck_loop_fires_on_second_identical_proposal(tmp_path: Path) -> None:
    same = {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [same]},
            {"proposals": [{**same, "id": "p2"}]},
        ],
    )
    commerce = StubCommerce()
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        commerce,
        InMemoryStateStore(),
        Settings(max_steps=2),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.stuck_loop
    assert len(result.steps) == 1
    assert commerce.calls == ["lookup_order:ord_4471"]
    assert result.detail is not None
    assert "lookup_order" in result.detail


async def test_stuck_loop_does_not_partially_execute_duplicate_batch(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]},
            {
                "proposals": [
                    {"id": "p2", "tool": "lookup_order", "args": {"order_id": "ord_9999"}},
                    {"id": "p3", "tool": "lookup_order", "args": {"order_id": "ord_4471"}},
                ]
            },
        ],
    )
    commerce = StubCommerce()
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        commerce,
        InMemoryStateStore(),
        Settings(trace_dir=str(tmp_path / "traces")),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.stuck_loop
    assert len(result.steps) == 1
    assert commerce.calls == ["lookup_order:ord_4471"]


async def test_resume_checks_persisted_duplicate_before_calling_model(tmp_path: Path) -> None:
    store = InMemoryStateStore()
    now = datetime.now(UTC)
    started = now - timedelta(seconds=5)
    store.save_run(
        RunRecord(
            run_id="run_dup",
            request_id="req_1",
            actor_id="cus_1042",
            goal=GOAL,
            route_json={"branch": "agent", "task_type": "unspecified"},
            status="running",
            stop_reason=None,
            started_at=started,
            ended_at=None,
        )
    )
    proposals = [
        Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"}),
        Proposal(id="p2", tool="lookup_order", args={"order_id": "ord_4471"}),
    ]
    for step_no, proposal in enumerate(proposals, start=1):
        store.save_step(
            StepRecord(
                run_id="run_dup",
                step_no=step_no,
                ctx_hash="ctx",
                prefix_hash="prefix",
                proposals=[proposal],
                results=[],
                tokens_in=1,
                tokens_out=1,
                cost_usd=Decimal("0"),
                created_at=now,
            )
        )
    loop = AgentLoop(
        FailIfCalledClient(),
        StubCommerce(),
        store,
        Settings(trace_dir=str(tmp_path / "traces")),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.stuck_loop
    assert len(result.steps) == 2
    assert result.detail is not None
    assert "lookup_order" in result.detail


async def test_retryable_error_proposal_is_not_stuck_loop(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]},
            {"proposals": [{"id": "p2", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}]},
            finish_turn(),
        ],
    )
    store = InMemoryStateStore()
    now = datetime.now(UTC)
    store.save_run(
        RunRecord(
            run_id="run_retry",
            request_id="req_1",
            actor_id="cus_1042",
            goal=GOAL,
            route_json={"branch": "agent", "task_type": "unspecified"},
            status="running",
            stop_reason=None,
            started_at=now - timedelta(seconds=1),
            ended_at=None,
        )
    )
    retryable_result = {
        "proposal_id": "p1",
        "tool": "lookup_order",
        "ok": False,
        "error": {
            "code": "timeout",
            "message": "timed out",
            "try_next": "retry",
        },
    }
    store.save_step(
        StepRecord(
            run_id="run_retry",
            step_no=1,
            ctx_hash="ctx",
            prefix_hash="prefix",
            proposals=[Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"})],
            results=[ToolResult.model_validate(retryable_result)],
            tokens_in=1,
            tokens_out=1,
            cost_usd=Decimal("0"),
            created_at=now,
        )
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario, start_turn=1),
        StubCommerce(),
        store,
        Settings(trace_dir=str(tmp_path / "traces")),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 3


async def test_prose_instead_of_proposals_costs_one_step_and_nudges(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [], "text": "I will think about the refund."},
            finish_turn(),
        ],
    )
    client = RecordingScripted(scenario)
    loop = AgentLoop(client, StubCommerce(), InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    assert result.steps[0].results == []
    assert len(client.requests) == 2
    nudge = client.requests[1].dynamic_messages[-1]
    assert nudge.role == "user"
    assert "No tool proposal returned" in nudge.content
    assert "finish" in nudge.content


async def test_ask_human_returns_fixture_answer_once(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {
                        "id": "p1",
                        "tool": "ask_human",
                        "args": {"question": "Approve the refund?", "options": ["yes", "no"]},
                    }
                ]
            },
            finish_turn(),
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        StubCommerce(),
        InMemoryStateStore(),
        Settings(),
        human_answer="yes",
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    answer = result.steps[0].results[0]
    assert answer.ok is True
    assert answer.tool == "ask_human"
    assert answer.data == {"answer": "yes"}
    assert result.steps[1].results[0].tool == "finish"


async def test_second_ask_human_ends_needs_human(tmp_path: Path) -> None:
    ask = {
        "proposals": [
            {
                "id": "p1",
                "tool": "ask_human",
                "args": {"question": "Approve the refund?", "options": ["yes", "no"]},
            }
        ]
    }
    second_ask = {
        "proposals": [
            {
                "id": "p2",
                "tool": "ask_human",
                "args": {"question": "Anything else to check?", "options": None},
            }
        ]
    }
    scenario = scenario_file(tmp_path, [ask, second_ask, finish_turn()])
    client = RecordingScripted(scenario)
    loop = AgentLoop(
        client,
        StubCommerce(),
        InMemoryStateStore(),
        Settings(),
        human_answer="yes",
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.needs_human
    assert len(result.steps) == 2
    assert len(client.requests) == 2
    second = result.steps[1].results[0]
    assert second.ok is False
    assert second.error is not None
    assert second.error.code == "human_limit"


async def test_missing_human_ends_needs_human(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {
                        "id": "p1",
                        "tool": "ask_human",
                        "args": {"question": "Approve the refund?", "options": None},
                    }
                ]
            }
        ],
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario), StubCommerce(), InMemoryStateStore(), Settings()
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.needs_human
    assert len(result.steps) == 1
    error = result.steps[0].results[0].error
    assert error is not None
    assert error.code == "no_human"


async def test_prose_nudge_is_injected_only_once_per_run(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {"proposals": [], "text": "First thought."},
            {"proposals": [], "text": "Second thought."},
            finish_turn(),
        ],
    )
    client = RecordingScripted(scenario)
    loop = AgentLoop(client, StubCommerce(), InMemoryStateStore(), Settings())

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 3
    assert len(client.requests) == 3
    assert "No tool proposal returned" in client.requests[1].dynamic_messages[-1].content
    assert all(
        "No tool proposal returned" not in message.content
        for message in client.requests[2].dynamic_messages
    )


async def test_cache_read_tokens_persisted_and_summed_into_stop_event(tmp_path: Path) -> None:
    scenario = scenario_file(
        tmp_path,
        [
            {
                "proposals": [
                    {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}
                ],
                "usage": {"tokens_in": 10, "tokens_out": 2, "cache_read_tokens": 30},
            },
            {
                **finish_turn(),
                "usage": {"tokens_in": 20, "tokens_out": 3, "cache_read_tokens": 12},
            },
        ],
    )
    trace_dir = tmp_path / "traces"
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        StubCommerce(),
        InMemoryStateStore(),
        Settings(trace_dir=str(trace_dir)),
    )

    result = await loop.run("req_1", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert [step.cache_read_tokens for step in result.steps] == [30, 12]
    events = load_trace(trace_dir / f"{result.run_id}.jsonl")
    stop = next(event for event in events if event["event"] == "stop")
    assert stop["cache_read_tokens"] == 42


async def test_write_rate_limit_counts_across_runs_per_actor(tmp_path: Path) -> None:
    store = InMemoryStateStore()
    trace_dir = tmp_path / "traces"
    settings = Settings(write_rate_limit_per_min=1, trace_dir=str(trace_dir))

    def scenario(name: str, content: str) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "turns": [
                        {
                            "proposals": [
                                {
                                    "id": "p1",
                                    "tool": "remember_fact",
                                    "args": {"kind": "semantic", "content": content},
                                }
                            ]
                        },
                        finish_turn(),
                    ]
                }
            )
        )
        return path

    first = AgentLoop(
        ScriptedModelClient(scenario("first", "Customer prefers email")),
        StubCommerce(),
        store,
        settings,
    )
    first_result = await first.run("req_1", "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert first_result.stop_reason == StopReason.completed
    assert first_result.steps[0].results[0].ok is True

    second = AgentLoop(
        ScriptedModelClient(scenario("second", "Customer prefers phone")),
        StubCommerce(),
        store,
        settings,
    )
    second_result = await second.run("req_2", "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    denied = second_result.steps[0].results[0]
    assert denied.ok is False
    assert denied.error is not None
    assert denied.error.code == "policy_denied"
    assert "rate limit" in denied.error.message

    third = AgentLoop(
        ScriptedModelClient(scenario("third", "Other customer prefers sms")),
        StubCommerce(),
        store,
        settings,
    )
    third_result = await third.run("req_3", "cus_2033", GOAL, task_type=TaskType.refund_dispute)
    assert third_result.stop_reason == StopReason.completed
    assert third_result.steps[0].results[0].ok is True
