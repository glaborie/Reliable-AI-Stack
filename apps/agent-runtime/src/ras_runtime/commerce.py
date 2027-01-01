from __future__ import annotations

from typing import Any, Protocol

import httpx


class CommerceError(Exception):
    """Commerce port failure that is not a plain HTTP transport error."""


class OrderNotFound(CommerceError):
    """The requested order does not exist."""


class CommerceClient(Protocol):
    async def lookup_order(self, order_id: str) -> dict[str, Any]: ...


class HTTPCommerceClient:
    """Commerce port backed by commerce-mock over HTTP."""

    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        if self._client is not None:
            response = await self._client.get(f"/orders/{order_id}")
        else:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=5.0) as client:
                response = await client.get(f"/orders/{order_id}")
        if response.status_code == 404:
            detail = response.json().get("detail", f"No order `{order_id}`.")
            raise OrderNotFound(str(detail))
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise CommerceError("unexpected order payload")
        return data
