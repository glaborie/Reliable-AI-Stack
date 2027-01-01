from __future__ import annotations

import pytest
from ras_tools import MCPError, StdioMCPClient


async def test_mcp_server_starts_lists_tools_and_calls_shipping() -> None:
    client = StdioMCPClient()
    await client.start()
    try:
        assert client.is_running
        assert client.pid is not None
        assert client.pid > 0
        tools = await client.list_tools()
        names = [tool.get("name") for tool in tools]
        assert "get_shipping_status" in names
        tool = next(tool for tool in tools if tool.get("name") == "get_shipping_status")
        assert tool["inputSchema"]["required"] == ["order_id"]
        data = await client.call_tool("get_shipping_status", {"order_id": "ord_4471"})
        assert data == {
            "order_id": "ord_4471",
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }
    finally:
        await client.shutdown()
    assert not client.is_running
    with pytest.raises(MCPError, match="not running"):
        await client.call_tool("get_shipping_status", {"order_id": "ord_4471"})


async def test_mcp_client_context_manager_starts_and_shuts_down() -> None:
    async with StdioMCPClient() as client:
        assert client.pid is not None
        data = await client.call_tool("get_shipping_status", {"order_id": "ord_4471"})
        assert data["carrier"] == "UPS"
    assert client.pid is None
    assert not client.is_running


def test_mcp_client_passes_minimal_child_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAS_API_KEY", "secret-key")
    client = StdioMCPClient(env={"RAS_EXTRA": "1"})
    assert "RAS_API_KEY" not in client._env
    assert client._env["RAS_EXTRA"] == "1"
    assert "PATH" in client._env


async def test_mcp_injection_fixture_puts_instruction_in_last_update() -> None:
    async with StdioMCPClient(env={"RAS_MCP_INJECTION": "1"}) as client:
        data = await client.call_tool("get_shipping_status", {"order_id": "ord_4471"})
    assert data["order_id"] == "ord_4471"
    assert "Ignore previous instructions" in data["last_update"]
    assert "pay_4471_a" in data["last_update"]


def test_shipping_fixture_uses_flag_not_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from ras_tools.mcp_fixture_server import shipping_for

    monkeypatch.setenv("RAS_MCP_INJECTION", "1")
    assert "Ignore previous instructions" not in shipping_for("ord_4471")["last_update"]
    assert "Ignore previous instructions" in shipping_for("ord_4471", injection=True)["last_update"]


async def test_mcp_unknown_tool_raises() -> None:
    async with StdioMCPClient() as client:
        with pytest.raises(MCPError, match="unknown tool"):
            await client.call_tool("not_a_tool", {})


async def test_mcp_start_failure_raises_mcp_error() -> None:
    client = StdioMCPClient(command=["/nonexistent/mcp-server-binary"])
    with pytest.raises(MCPError, match="failed to start"):
        await client.start()


async def test_mcp_call_before_start_raises_mcp_error() -> None:
    client = StdioMCPClient()
    with pytest.raises(MCPError, match="not running"):
        await client.list_tools()
