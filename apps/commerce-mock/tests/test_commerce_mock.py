from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx
import pytest
from ras_commerce_mock.app import create_app, seed_database


@pytest.fixture
def app(tmp_path: Path):
    return create_app(db_path=tmp_path / "commerce.db")


async def test_get_order_from_deterministic_seed(app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        response = await client.get("/orders/ord_4471")

    assert response.status_code == 200
    assert response.json() == {
        "order_id": "ord_4471",
        "customer_id": "cus_1042",
        "status": "paid",
        "items_summary": "2 x Studio Headphones",
        "total_cents": 8000,
        "created_at": "2026-12-20T10:00:00Z",
    }


async def test_get_order_payments(app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        response = await client.get("/orders/ord_4471/payments")

    assert response.status_code == 200
    body = response.json()
    assert body["order_id"] == "ord_4471"
    assert body["truncated"] is False
    assert body["total"] == 2
    assert body["payments"] == [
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
    ]


async def test_get_policy_and_shipping(app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        policy = await client.get("/policy")
        shipping = await client.get("/orders/ord_4471/shipping")

    assert policy.status_code == 200
    assert policy.json() == {
        "version": "v3",
        "text": (
            "Refund the duplicate payment in full. No partial refunds. "
            "Refund limit: $100 per request."
        ),
    }
    assert shipping.status_code == 200
    assert shipping.json() == {
        "order_id": "ord_4471",
        "carrier": "UPS",
        "status": "in_transit",
        "last_update": "2026-12-21T09:00:00Z",
    }


async def test_unknown_order_returns_404(app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        response = await client.get("/orders/ord_9999")
        payments = await client.get("/orders/ord_9999/payments")
        shipping = await client.get("/orders/ord_9999/shipping")

    assert response.status_code == 404
    assert "ord_9999" in response.json()["detail"]
    assert payments.status_code == 404
    assert shipping.status_code == 404


def test_seeding_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    seed_database(first)
    seed_database(second)

    def rows(db: Path) -> list[tuple]:
        with sqlite3.connect(db) as connection:
            return connection.execute(
                "SELECT payment_id, order_id, amount_cents, status, refunded_cents "
                "FROM payments ORDER BY payment_id"
            ).fetchall()

    assert rows(first) == rows(second)
    assert rows(first) == [
        ("pay_4471_a", "ord_4471", 4000, "captured", 0),
        ("pay_4471_b", "ord_4471", 4000, "captured", 0),
    ]
