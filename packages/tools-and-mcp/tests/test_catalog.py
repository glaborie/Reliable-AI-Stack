from __future__ import annotations

from ras_contracts import Proposal, ToolResult
from ras_tools import (
    TOOL_NAMES,
    TOOL_SPECS,
    WRITE_TOOLS,
    args_summary,
    facts_from_result,
    result_summary,
    tool_credential,
    tool_schemas,
)


def test_tool_catalog_is_single_source_of_schemas_descriptions_and_credentials() -> None:
    assert len(TOOL_NAMES) == 8
    assert WRITE_TOOLS == frozenset({"issue_refund", "remember_fact"})
    schemas = tool_schemas(TOOL_NAMES)
    assert [schema.name for schema in schemas] == list(TOOL_NAMES)
    for name, spec in TOOL_SPECS.items():
        assert spec.description
        assert "Use" in spec.description, name
        assert any(
            hint in spec.description.lower() for hint in ("not", "never", "prefer")
        ), name
        assert spec.args_model.model_json_schema()["type"] == "object"
    assert tool_credential("lookup_order") == "orders:read"
    assert tool_credential("list_payments") == "payments:read"
    assert tool_credential("issue_refund") == "refunds:write"
    assert tool_credential("remember_fact") is None
    credentials = {spec.credential for spec in TOOL_SPECS.values()}
    assert "memory:write" not in credentials


def test_catalog_formats_facts_and_summaries_per_tool() -> None:
    order = ToolResult(
        proposal_id="p1",
        tool="lookup_order",
        ok=True,
        data={"order_id": "ord_4471", "status": "paid", "total_cents": 8000},
    )
    assert facts_from_result(order)[0].source == "tool:lookup_order"
    assert "ord_4471" in result_summary(order, None)
    proposal = Proposal(id="p2", tool="lookup_order", args={"order_id": "ord_4471"})
    assert "lookup_order(ord_4471)" in args_summary(proposal)
    assert proposal.tool == "lookup_order"
