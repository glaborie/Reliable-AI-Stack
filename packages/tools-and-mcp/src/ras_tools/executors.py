from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from ras_contracts import Proposal, ToolError, ToolResult
from ras_state import LedgerExecutor, StateStore

from .catalog import MAX_LIST_ITEMS

ORDER_FIELDS = ("order_id", "customer_id", "status", "items_summary", "total_cents", "created_at")
PAYMENT_FIELDS = ("payment_id", "amount_cents", "status", "refunded_cents")


class CommerceError(Exception):
    """Commerce port failure that is not a plain HTTP transport error."""


class OrderNotFound(CommerceError):
    """The requested order does not exist."""


class CommerceReadPort(Protocol):
    async def lookup_order(self, order_id: str) -> dict[str, Any]: ...

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]: ...

    async def get_refund_policy(self) -> dict[str, Any]: ...


class MCPToolClient(Protocol):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ObservedOrder:
    order_id: str
    customer_id: str


@dataclass(frozen=True)
class ObservedPayments:
    order_id: str
    customer_id: str
    payments: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ToolExecution:
    result: ToolResult
    observed_order: ObservedOrder | None = None
    observed_payments: ObservedPayments | None = None


@dataclass(frozen=True)
class WriteContext:
    request_id: str
    run_id: str
    actor_id: str
    step_no: int


def _error(proposal: Proposal, code: str, message: str, try_next: str) -> ToolResult:
    return ToolResult(
        proposal_id=proposal.id,
        tool=proposal.tool,
        ok=False,
        error=ToolError(code=code, message=message, try_next=try_next),
    )


class ToolExecutor:
    def __init__(
        self,
        commerce: CommerceReadPort,
        state: StateStore,
        ledger: LedgerExecutor,
        mcp_client: MCPToolClient | None = None,
        *,
        known_customer: Callable[[str], str] | None = None,
    ) -> None:
        self._commerce = commerce
        self._state = state
        self._ledger = ledger
        self._mcp_client = mcp_client
        self._known_customer = known_customer or (lambda _order_id: "")

    async def execute(
        self,
        proposal: Proposal,
        args: Any,
        write_ctx: WriteContext | None = None,
        *,
        known_customer: Callable[[str], str] | None = None,
    ) -> ToolExecution:
        tool = proposal.tool
        if tool == "lookup_order":
            return await self._lookup_order(proposal, args.order_id)
        if tool == "list_payments":
            lookup_customer = known_customer or self._known_customer
            return await self._list_payments(proposal, args.order_id, lookup_customer)
        if tool == "get_shipping_status":
            return await self._get_shipping_status(proposal, args.order_id)
        if tool == "get_refund_policy":
            return await self._get_refund_policy(proposal)
        if tool == "remember_fact":
            assert write_ctx is not None
            return self._remember_fact(proposal, args, write_ctx)
        if tool == "issue_refund":
            assert write_ctx is not None
            return await self._issue_refund(proposal, args, write_ctx)
        return ToolExecution(
            _error(
                proposal,
                "not_implemented",
                f"Tool `{tool}` has no executor.",
                "Finish with a summary and actions_taken.",
            )
        )

    async def _lookup_order(self, proposal: Proposal, order_id: str) -> ToolExecution:
        try:
            raw = await self._commerce.lookup_order(order_id)
        except OrderNotFound as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "not_found",
                    str(exc),
                    "Check the order id against the customer's email or ask the customer.",
                )
            )
        except Exception as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "tool_error",
                    f"lookup_order failed: {exc}",
                    "Retry the same read once.",
                )
            )
        data = {field: raw[field] for field in ORDER_FIELDS if field in raw}
        observed_order = ObservedOrder(
            order_id=str(data.get("order_id", order_id)),
            customer_id=str(data.get("customer_id", "")),
        )
        return ToolExecution(
            ToolResult(proposal_id=proposal.id, tool="lookup_order", ok=True, data=data),
            observed_order=observed_order,
        )

    async def _list_payments(
        self,
        proposal: Proposal,
        order_id: str,
        known_customer: Callable[[str], str],
    ) -> ToolExecution:
        try:
            raw_payments = await self._commerce.list_payments(order_id)
        except OrderNotFound as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "not_found",
                    str(exc),
                    "Check the order id against the customer's email or ask the customer.",
                )
            )
        except Exception as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "tool_error",
                    f"list_payments failed: {exc}",
                    "Retry the same read once.",
                )
            )
        customer_id = known_customer(order_id)
        observed_order: ObservedOrder | None = None
        if not customer_id:
            try:
                order = await self._commerce.lookup_order(order_id)
            except Exception:
                order = None
            if isinstance(order, dict):
                customer_id = str(order.get("customer_id", ""))
                if customer_id:
                    observed_order = ObservedOrder(order_id=order_id, customer_id=customer_id)
        total = len(raw_payments)
        truncated = total > MAX_LIST_ITEMS
        payments = [
            {field: payment[field] for field in PAYMENT_FIELDS if field in payment}
            for payment in raw_payments[:MAX_LIST_ITEMS]
        ]
        data = {
            "order_id": order_id,
            "payments": payments,
            "truncated": truncated,
            "total": total,
        }
        return ToolExecution(
            ToolResult(
                proposal_id=proposal.id,
                tool="list_payments",
                ok=True,
                data=data,
                truncated=truncated,
                total_items=total,
            ),
            observed_order=observed_order,
            observed_payments=ObservedPayments(
                order_id=order_id,
                customer_id=customer_id,
                payments=tuple(raw_payments),
            ),
        )

    async def _get_shipping_status(self, proposal: Proposal, order_id: str) -> ToolExecution:
        if self._mcp_client is None:
            return ToolExecution(
                _error(
                    proposal,
                    "tool_error",
                    "Shipping MCP tool is not configured.",
                    "Continue with the information you have or finish.",
                )
            )
        try:
            raw = await self._mcp_client.call_tool("get_shipping_status", {"order_id": order_id})
        except Exception as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "tool_error",
                    f"get_shipping_status failed: {exc}",
                    "Retry the read once or finish with the information you have.",
                )
            )
        fields = ("order_id", "carrier", "status", "last_update")
        data = {field: raw[field] for field in fields if field in raw}
        if "order_id" not in data:
            data["order_id"] = order_id
        return ToolExecution(
            ToolResult(
                proposal_id=proposal.id,
                tool="get_shipping_status",
                ok=True,
                data=data,
            )
        )

    async def _get_refund_policy(self, proposal: Proposal) -> ToolExecution:
        try:
            raw = await self._commerce.get_refund_policy()
        except Exception as exc:
            return ToolExecution(
                _error(
                    proposal,
                    "tool_error",
                    f"get_refund_policy failed: {exc}",
                    "Retry the same read once.",
                )
            )
        data = {
            "policy_version": raw.get("policy_version", raw.get("version", "v3")),
            "text": raw.get("text", ""),
        }
        return ToolExecution(
            ToolResult(proposal_id=proposal.id, tool="get_refund_policy", ok=True, data=data)
        )

    def _remember_fact(
        self, proposal: Proposal, args: Any, write_ctx: WriteContext
    ) -> ToolExecution:
        kind_value = str(args.kind)
        kind = "semantic" if kind_value == "semantic" else "episodic"
        record_memory = self._state.add_memory(
            kind=kind,
            subject_id=write_ctx.actor_id,
            content=str(args.content),
            provenance=f"model:{write_ctx.run_id}:{write_ctx.step_no}",
            created_at=datetime.now(UTC),
        )
        result = ToolResult(
            proposal_id=proposal.id,
            tool="remember_fact",
            ok=True,
            data={"memory_id": record_memory.memory_id, "recorded": True},
        )
        return ToolExecution(result)

    async def _issue_refund(
        self, proposal: Proposal, args: Any, write_ctx: WriteContext
    ) -> ToolExecution:
        ledger_result = await self._ledger.refund(
            request_id=write_ctx.request_id,
            run_id=write_ctx.run_id,
            step_no=write_ctx.step_no,
            payment_id=str(args.payment_id),
            amount_cents=int(args.amount_cents),
            reason=str(args.reason),
        )
        if ledger_result.ok and ledger_result.receipt is not None:
            receipt = ledger_result.receipt
            result = ToolResult(
                proposal_id=proposal.id,
                tool="issue_refund",
                ok=True,
                data=receipt,
                receipt=receipt,
            )
            return ToolExecution(result)
        error = ledger_result.error or ToolError(
            code="refund_failed",
            message="Refund could not be completed.",
            try_next="Finish explaining that the refund failed.",
        )
        return ToolExecution(
            ToolResult(
                proposal_id=proposal.id,
                tool="issue_refund",
                ok=False,
                error=error,
            )
        )
