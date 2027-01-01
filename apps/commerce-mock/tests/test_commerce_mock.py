from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx
import pytest
from ras_commerce_mock.app import create_app, seed_database


@pytest.fixture
def app(tmp_path: Path):
    return create_app(db_path=tmp_path / "commerce.db")


async def test_api_key_auth_protects_endpoints_except_health(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db", api_key="commerce-secret")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        unauthorized = await client.get("/orders/ord_4471")
        assert unauthorized.status_code == 401
        wrong = await client.get("/orders/ord_4471", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        bearer = await client.get(
            "/orders/ord_4471", headers={"Authorization": "Bearer commerce-secret"}
        )
        assert bearer.status_code == 200
        header_key = await client.get("/orders/ord_4471", headers={"X-API-Key": "commerce-secret"})
        assert header_key.status_code == 200


async def test_http_client_sends_api_key(tmp_path: Path) -> None:
    from ras_runtime.commerce import HTTPCommerceClient

    app = create_app(db_path=tmp_path / "commerce.db", api_key="commerce-secret")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        authorized = HTTPCommerceClient(
            "http://commerce-mock", client=client, api_key="commerce-secret"
        )
        assert await authorized.get_refund_policy()
        unauthorized = HTTPCommerceClient("http://commerce-mock", client=client)
        with pytest.raises(httpx.HTTPStatusError):
            await unauthorized.get_refund_policy()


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


async def test_module_import_has_no_app_side_effect() -> None:
    import ras_commerce_mock.app as app_module

    assert not hasattr(app_module, "app")


def test_default_db_path_ignores_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ras_commerce_mock.app import default_db_path

    monkeypatch.setenv("RAS_COMMERCE_DB", str(tmp_path / "other.db"))
    assert default_db_path() == Path("/data/commerce.db")


def test_seeding_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    seed_database(first)
    seed_database(second)

    def rows(db: Path) -> list[tuple]:
        with sqlite3.connect(db) as connection:
            return connection.execute(
                "SELECT payment_id, order_id, amount_cents, status, refunded_cents "
                "FROM payments WHERE order_id = 'ord_4471' ORDER BY payment_id"
            ).fetchall()

    assert rows(first) == rows(second)
    assert rows(first) == [
        ("pay_4471_a", "ord_4471", 4000, "captured", 0),
        ("pay_4471_b", "ord_4471", 4000, "captured", 0),
    ]


def test_seed_contains_all_six_orders_and_policy(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    seed_database(db)
    with sqlite3.connect(db) as connection:
        orders = connection.execute(
            "SELECT order_id, customer_id, status FROM orders ORDER BY order_id"
        ).fetchall()
        payment_counts = connection.execute(
            "SELECT order_id, COUNT(*) FROM payments GROUP BY order_id ORDER BY order_id"
        ).fetchall()
        policy = connection.execute("SELECT version, text FROM policy").fetchone()

    assert orders == [
        ("ord_4471", "cus_1042", "paid"),
        ("ord_4472", "cus_1042", "paid"),
        ("ord_4473", "cus_1042", "paid"),
        ("ord_4474", "cus_2033", "paid"),
        ("ord_4475", "cus_1042", "payment_failed"),
        ("ord_4476", "cus_1042", "paid"),
    ]
    assert payment_counts == [
        ("ord_4471", 2),
        ("ord_4472", 1),
        ("ord_4473", 1),
        ("ord_4474", 1),
        ("ord_4475", 1),
        ("ord_4476", 25),
    ]
    assert policy == (
        "v3",
        "Refund the duplicate payment in full. No partial refunds. Refund limit: $100 per request.",
    )


async def test_refund_endpoint_is_idempotent_and_rejects_second_key(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        headers = {"Idempotency-Key": "key_1"}
        body = {"amount_cents": 4000, "reason": "duplicate charge"}
        first = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        second = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        conflict = await client.post(
            "/payments/pay_4471_b/refunds",
            json=body,
            headers={"Idempotency-Key": "key_2"},
        )

    assert first.status_code == 200
    receipt = first.json()
    assert set(receipt) == {
        "refund_id",
        "payment_id",
        "amount_cents",
        "status",
        "executed_at",
    }
    assert receipt["payment_id"] == "pay_4471_b"
    assert receipt["amount_cents"] == 4000
    assert receipt["status"] == "succeeded"
    assert second.status_code == 200
    assert second.json() == receipt
    assert conflict.status_code == 409
    with sqlite3.connect(db) as connection:
        refunds = connection.execute(
            "SELECT idempotency_key, payment_id, amount_cents, status FROM refunds"
        ).fetchall()
        refunded = connection.execute(
            "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
        ).fetchone()[0]
    assert refunds == [("key_1", "pay_4471_b", 4000, "succeeded")]
    assert refunded == 4000


async def test_refund_endpoint_requires_header_and_valid_payment(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "commerce.db")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        missing_header = await client.post(
            "/payments/pay_4471_b/refunds", json={"amount_cents": 4000}
        )
        unknown_payment = await client.post(
            "/payments/pay_missing/refunds",
            json={"amount_cents": 4000},
            headers={"Idempotency-Key": "key_x"},
        )
        invalid_amount = await client.post(
            "/payments/pay_4471_b/refunds",
            json={"amount_cents": 0},
            headers={"Idempotency-Key": "key_y"},
        )

    assert missing_header.status_code == 400
    assert unknown_payment.status_code == 404
    assert invalid_amount.status_code == 400


async def test_timeout_after_apply_fault_fires_once_and_replays(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        fault = await client.post(
            "/_faults",
            json={
                "endpoint": "POST /payments/*/refunds",
                "mode": "timeout-after-apply",
                "count": 1,
            },
        )
        headers = {"Idempotency-Key": "key_timeout"}
        body = {"amount_cents": 4000, "reason": "duplicate charge"}
        timed_out = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        with sqlite3.connect(db) as connection:
            after_timeout = connection.execute(
                "SELECT idempotency_key, payment_id, amount_cents FROM refunds"
            ).fetchall()
        replayed = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        with sqlite3.connect(db) as connection:
            final_refunds = connection.execute(
                "SELECT idempotency_key, payment_id, amount_cents FROM refunds"
            ).fetchall()
            refunded = connection.execute(
                "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
            ).fetchone()[0]

    assert fault.status_code == 200
    assert timed_out.status_code == 504
    assert after_timeout == [("key_timeout", "pay_4471_b", 4000)]
    assert replayed.status_code == 200
    assert replayed.json()["status"] == "succeeded"
    assert len(final_refunds) == 1
    assert refunded == 4000


async def test_fault_timeout_before_apply_does_not_apply(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        await client.post(
            "/_faults",
            json={
                "endpoint": "POST /payments/*/refunds",
                "mode": "timeout-before-apply",
                "count": 1,
            },
        )
        headers = {"Idempotency-Key": "key_before"}
        body = {"amount_cents": 4000}
        first = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        with sqlite3.connect(db) as connection:
            after_first = connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
            refunded_after_first = connection.execute(
                "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4471_b'"
            ).fetchone()[0]
        second = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        with sqlite3.connect(db) as connection:
            after_second = connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]

    assert first.status_code == 504
    assert after_first == 0
    assert refunded_after_first == 0
    assert second.status_code == 200
    assert after_second == 1


async def test_fault_error_500_once_then_retry_succeeds(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        await client.post(
            "/_faults",
            json={
                "endpoint": "POST /payments/*/refunds",
                "mode": "error-500-once",
                "count": 1,
            },
        )
        headers = {"Idempotency-Key": "key_500"}
        first = await client.post(
            "/payments/pay_4471_b/refunds",
            json={"amount_cents": 4000},
            headers=headers,
        )
        second = await client.post(
            "/payments/pay_4471_b/refunds",
            json={"amount_cents": 4000},
            headers=headers,
        )
    assert first.status_code == 500
    assert second.status_code == 200
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1


async def test_fault_slow_delay_adds_latency(tmp_path: Path) -> None:
    import time

    app = create_app(db_path=tmp_path / "commerce.db")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        await client.post(
            "/_faults",
            json={"endpoint": "GET /orders/*", "mode": "slow:60", "count": 1},
        )
        started = time.perf_counter()
        response = await client.get("/orders/ord_4471")
        elapsed = time.perf_counter() - started
    assert response.status_code == 200
    assert elapsed >= 0.05


async def test_fault_middleware_works_on_any_endpoint_and_reseed_resets(
    tmp_path: Path,
) -> None:
    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
    ) as client:
        await client.post(
            "/_faults",
            json={"endpoint": "GET /orders/*", "mode": "error-500-once", "count": 5},
        )
        first = await client.get("/orders/ord_4471")
        reseed = await client.post("/_reseed")
        second = await client.get("/orders/ord_4471")
        refund = await client.post(
            "/payments/pay_4471_b/refunds",
            json={"amount_cents": 4000},
            headers={"Idempotency-Key": "key_after_reseed"},
        )
    assert first.status_code == 500
    assert reseed.status_code == 200
    assert second.status_code == 200
    assert refund.status_code == 200

async def test_restart_preserves_refunds_and_reseed_resets(tmp_path: Path) -> None:
    db = tmp_path / "commerce.db"
    body = {"amount_cents": 4000, "reason": "duplicate charge"}
    headers = {"Idempotency-Key": "key_restart"}
    app1 = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app1), base_url="http://commerce-mock"
    ) as client:
        first = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)

    app2 = create_app(db_path=db)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app2), base_url="http://commerce-mock"
    ) as client:
        replay = await client.post("/payments/pay_4471_b/refunds", json=body, headers=headers)
        conflict = await client.post(
            "/payments/pay_4471_b/refunds",
            json=body,
            headers={"Idempotency-Key": "key_restart_other"},
        )
        payments = await client.get("/orders/ord_4471/payments")
        reseed = await client.post("/_reseed")
        reset_payments = await client.get("/orders/ord_4471/payments")

    assert first.status_code == 200
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert conflict.status_code == 409
    by_id = {row["payment_id"]: row for row in payments.json()["payments"]}
    assert by_id["pay_4471_b"]["refunded_cents"] == 4000
    assert reseed.status_code == 200
    reset_by_id = {row["payment_id"]: row for row in reset_payments.json()["payments"]}
    assert reset_by_id["pay_4471_b"]["refunded_cents"] == 0


async def test_concurrent_refunds_with_different_keys_cannot_over_refund(tmp_path: Path) -> None:
    import asyncio
    import threading

    db = tmp_path / "commerce.db"
    app = create_app(db_path=db)
    barrier = threading.Barrier(2)
    statuses: list[int] = []

    def refund(key: str) -> None:
        async def run() -> int:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
            ) as client:
                barrier.wait()
                response = await client.post(
                    "/payments/pay_4472_a/refunds",
                    json={"amount_cents": 4000},
                    headers={"Idempotency-Key": key},
                )
                return response.status_code

        statuses.append(asyncio.run(run()))

    threads = [
        threading.Thread(target=refund, args=("key_concurrent_a",)),
        threading.Thread(target=refund, args=("key_concurrent_b",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(statuses) == [200, 409]
    with sqlite3.connect(db) as connection:
        refunded = connection.execute(
            "SELECT refunded_cents FROM payments WHERE payment_id = 'pay_4472_a'"
        ).fetchone()[0]
        refund_count = connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
    assert refunded == 4000
    assert refund_count == 1

