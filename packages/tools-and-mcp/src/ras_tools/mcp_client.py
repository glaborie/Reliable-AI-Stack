from __future__ import annotations

import asyncio
import json
import os
import sys
from types import TracebackType
from typing import Any


class MCPError(Exception):
    """The MCP transport, handshake, or tool call failed."""


class StdioMCPClient:
    """Minimal MCP stdio client that starts, talks to, and shuts down a server."""

    def __init__(
        self,
        command: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        timeout: float = 5.0,
    ) -> None:
        self._command = command or [sys.executable, "-m", "ras_tools.mcp_fixture_server"]
        if command is None and (env or {}).get("RAS_MCP_INJECTION") == "1":
            self._command.append("--injection")
        child_env = {key: os.environ[key] for key in ("PATH", "PYTHONPATH") if key in os.environ}
        if env:
            child_env.update(env)
        self._env = child_env
        self._timeout = timeout
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._lock = asyncio.Lock()

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self) -> None:
        if self.is_running:
            return
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=self._env,
            )
        except OSError as exc:
            self._process = None
            raise MCPError(f"failed to start MCP server: {exc}") from exc
        try:
            await self._request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "ras-adapter", "version": "0.1.0"},
                },
            )
            await self._notify("notifications/initialized", {})
        except Exception:
            await self.shutdown()
            raise

    async def _write(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise MCPError("MCP server is not running")
        process.stdin.write((json.dumps(payload, separators=(",", ":")) + "\n").encode())
        await process.stdin.drain()

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    async def _read_message(self) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise MCPError("MCP server is not running")
        try:
            line = await asyncio.wait_for(process.stdout.readline(), timeout=self._timeout)
        except TimeoutError as exc:
            raise MCPError("MCP server response timed out") from exc
        if not line:
            raise MCPError("MCP server closed stdout")
        try:
            message = json.loads(line.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MCPError(f"invalid MCP message: {exc}") from exc
        if not isinstance(message, dict):
            raise MCPError("MCP message must be an object")
        return message

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.is_running:
            raise MCPError("MCP server is not running")
        async with self._lock:
            request_id = self._next_id
            self._next_id += 1
            await self._write(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            )
            while True:
                message = await self._read_message()
                if message.get("id") != request_id:
                    continue
                if "error" in message:
                    error = message["error"]
                    detail = error.get("message", str(error)) if isinstance(error, dict) else error
                    raise MCPError(str(detail))
                result = message.get("result", {})
                if not isinstance(result, dict):
                    raise MCPError("MCP result must be an object")
                return result

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._request("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            raise MCPError("MCP tools/list returned no tools list")
        return [tool for tool in tools if isinstance(tool, dict)]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content")
        text = ""
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict):
                text = str(first.get("text", ""))
        if result.get("isError"):
            raise MCPError(f"MCP tool `{name}` failed: {text}")
        if not text:
            raise MCPError(f"MCP tool `{name}` returned no text content")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPError(f"MCP tool `{name}` returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise MCPError(f"MCP tool `{name}` returned non-object data")
        return data

    async def shutdown(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except Exception:
                pass
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except TimeoutError:
                process.kill()
                await process.wait()

    async def __aenter__(self) -> StdioMCPClient:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.shutdown()
