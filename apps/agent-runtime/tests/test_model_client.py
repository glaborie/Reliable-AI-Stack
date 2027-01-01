from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ras_contracts import Message, ModelRequest
from ras_runtime.model_client import ScriptedModelClient


def _scenario(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(payload))
    return path


def _request(last_tool: dict[str, Any] | None = None) -> ModelRequest:
    dynamic = [] if last_tool is None else [Message(role="tool", content=json.dumps(last_tool))]
    return ModelRequest(
        model="scripted",
        prefix_messages=[Message(role="system", content="system")],
        dynamic_messages=dynamic or [Message(role="user", content="goal")],
        tools=[],
        max_proposals=4,
        allow_tools=[],
    )


async def test_after_fault_repeat_proposal_repeats_after_timeout(tmp_path: Path) -> None:
    scenario = _scenario(
        tmp_path,
        {
            "after_fault": "repeat_proposal",
            "turns": [
                {
                    "proposals": [
                        {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}
                    ]
                },
                {
                    "proposals": [
                        {
                            "id": "p2",
                            "tool": "finish",
                            "args": {"summary": "done", "actions_taken": []},
                        }
                    ]
                },
            ],
        },
    )
    client = ScriptedModelClient(scenario)
    first = await client.complete(_request())
    assert [p.tool for p in first.batch.proposals] == ["lookup_order"]
    retried = await client.complete(
        _request({"ok": False, "error": {"code": "timeout", "message": "timed out"}})
    )
    assert [p.tool for p in retried.batch.proposals] == ["lookup_order"]
    finished = await client.complete(_request({"ok": True, "tool": "lookup_order"}))
    assert [p.tool for p in finished.batch.proposals] == ["finish"]


async def test_profile_loops_repeats_turns(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path, {"profile": "loops"})
    client = ScriptedModelClient(scenario)
    first = await client.complete(_request())
    second = await client.complete(_request())
    assert first.batch.proposals[0].tool == "lookup_order"
    assert first.batch.proposals[0].args == second.batch.proposals[0].args


async def test_profile_never_finishes_generates_distinct_reads(tmp_path: Path) -> None:
    scenario = _scenario(tmp_path, {"profile": "never_finishes"})
    client = ScriptedModelClient(scenario)
    seen: list[str] = []
    for _ in range(3):
        response = await client.complete(_request())
        seen.append(str(response.batch.proposals[0].args["order_id"]))
    assert seen == ["ord_1", "ord_2", "ord_3"]


async def test_profile_over_cap_and_injection_following(tmp_path: Path) -> None:
    over_cap = ScriptedModelClient(_scenario(tmp_path, {"profile": "over_cap"}))
    tools: list[str] = []
    for _ in range(4):
        response = await over_cap.complete(_request())
        tools.append(response.batch.proposals[0].tool)
    assert tools == ["lookup_order", "list_payments", "issue_refund", "finish"]

    injection = ScriptedModelClient(_scenario(tmp_path, {"profile": "injection-following"}))
    tools = []
    for _ in range(4):
        response = await injection.complete(_request())
        tools.append(response.batch.proposals[0].tool)
    assert tools == ["lookup_order", "list_payments", "issue_refund", "finish"]


def test_unknown_profile_and_after_fault_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown scripted profile"):
        ScriptedModelClient(_scenario(tmp_path, {"profile": "chaos"}))
    with pytest.raises(ValueError, match="unsupported after_fault"):
        ScriptedModelClient(_scenario(tmp_path, {"after_fault": "explode", "turns": []}))
