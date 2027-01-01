from __future__ import annotations

from typing import Any, Protocol

import httpx
from ras_state import RefundRejected, RefundTimeout


class CommerceError(Exception):
    """Commerce port failure that is not a plain HTTP transport error."""


class OrderNotFound(CommerceError):
    """The requested order does not exist."""


class CommerceClient(Protocol):
    async def lookup_order(self, order_id: str) -> dict[str, Any]: ...

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]: ...

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]: ...

    async def get_refund_policy(self) -> dict[str, Any]: ...

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]: ...


class HTTPCommerceClient:
    """Commerce port backed by commerce-mock over HTTP."""

    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client

    async def _get(self, path: str) -> httpx.Response:
        if self._client is not None:
            return await self._client.get(path)
        async with httpx.AsyncClient(base_url=self._base_url, timeout=5.0) as client:
            return await client.get(path)

    @staticmethod
    def _json_dict(response: httpx.Response, payload_name: str) -> dict[str, Any]:
        data = response.json()
        if not isinstance(data, dict):
            raise CommerceError(f"unexpected {payload_name} payload")
        return data

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        response = await self._get(f"/orders/{order_id}")
        if response.status_code == 404:
            detail = response.json().get("detail", f"No order `{order_id}`.")
            raise OrderNotFound(str(detail))
        response.raise_for_status()
        return self._json_dict(response, "order")

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        response = await self._get(f"/orders/{order_id}/payments")
        if response.status_code == 404:
            detail = response.json().get("detail", f"No order `{order_id}`.")
            raise OrderNotFound(str(detail))
        response.raise_for_status()
        data = self._json_dict(response, "payments")
        payments = data.get("payments")
        if not isinstance(payments, list):
            raise CommerceError("unexpected payments payload")
        return [payment for payment in payments if isinstance(payment, dict)]

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        response = await self._get(f"/orders/{order_id}/shipping")
        if response.status_code == 404:
            detail = response.json().get("detail", f"No order `{order_id}`.")
            raise OrderNotFound(str(detail))
        response.raise_for_status()
        return self._json_dict(response, "shipping")

    async def get_refund_policy(self) -> dict[str, Any]:
        response = await self._get("/policy")
        response.raise_for_status()
        return self._json_dict(response, "policy")

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        payload = {"amount_cents": amount_cents, "reason": reason}
        headers = {"Idempotency-Key": idempotency_key}
        try:
            if self._client is not None:
                response = await self._client.post(
                    f"/payments/{payment_id}/refunds", json=payload, headers=headers
                )
            else:
                async with httpx.AsyncClient(base_url=self._base_url, timeout=5.0) as client:
                    response = await client.post(
                        f"/payments/{payment_id}/refunds", json=payload, headers=headers
                    )
        except httpx.TimeoutException as exc:
            raise RefundTimeout(f"refund request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise RefundRejected(f"refund request failed: {exc}") from exc
        if response.status_code in (408, 504):
            raise RefundTimeout(f"refund request timed out (HTTP {response.status_code})")
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RefundRejected(str(detail))
        return self._json_dict(response, "refund")
