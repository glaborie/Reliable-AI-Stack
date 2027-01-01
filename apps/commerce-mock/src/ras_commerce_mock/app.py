from __future__ import annotations

import asyncio
import fnmatch
import hmac
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from ras_contracts import FaultBody, RefundBody

_DROP_SCHEMA = """
DROP TABLE IF EXISTS refunds;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS shipping;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS policy;
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    items_summary TEXT NOT NULL,
    total_cents INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payments (
    payment_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount_cents INTEGER NOT NULL,
    status TEXT NOT NULL,
    refunded_cents INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS refunds (
    idempotency_key TEXT PRIMARY KEY,
    refund_id TEXT NOT NULL UNIQUE,
    payment_id TEXT NOT NULL REFERENCES payments(payment_id),
    amount_cents INTEGER NOT NULL,
    status TEXT NOT NULL,
    executed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shipping (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    carrier TEXT NOT NULL,
    status TEXT NOT NULL,
    last_update TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy (
    version TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
"""


def _repo_root() -> Path:
    for parent in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (parent / "seed" / "commerce.yaml").exists():
            return parent
    for parent in Path(__file__).resolve().parents:
        if (parent / "seed" / "commerce.yaml").exists():
            return parent
    return Path.cwd().resolve()


def default_seed_path() -> Path:
    return _repo_root() / "seed" / "commerce.yaml"


def default_db_path() -> Path:
    return Path("/data/commerce.db")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def seed_database(
    db_path: str | Path,
    seed_path: str | Path | None = None,
    *,
    reset: bool = False,
) -> None:
    path = Path(seed_path) if seed_path is not None else default_seed_path()
    payload: dict[str, Any] = yaml.safe_load(path.read_text())
    db = Path(db_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(db)) as connection, connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if tables:
            if not reset:
                return
            connection.executescript(_DROP_SCHEMA)
        connection.executescript(_SCHEMA)
        policy = payload.get("policy")
        if policy is not None:
            connection.execute(
                "INSERT INTO policy (version, text) VALUES (?, ?)",
                (policy["version"], policy["text"]),
            )
        for order in payload["orders"]:
            connection.execute(
                "INSERT INTO orders (order_id, customer_id, status, items_summary, "
                "total_cents, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    order["order_id"],
                    order["customer_id"],
                    order["status"],
                    order["items_summary"],
                    order["total_cents"],
                    order["created_at"],
                ),
            )
            for payment in order.get("payments", []):
                connection.execute(
                    "INSERT INTO payments (payment_id, order_id, amount_cents, status, "
                    "refunded_cents) VALUES (?, ?, ?, ?, ?)",
                    (
                        payment["payment_id"],
                        order["order_id"],
                        payment["amount_cents"],
                        payment["status"],
                        payment["refunded_cents"],
                    ),
                )
            shipping = order.get("shipping")
            if shipping is not None:
                connection.execute(
                    "INSERT INTO shipping (order_id, carrier, status, last_update) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        order["order_id"],
                        shipping["carrier"],
                        shipping["status"],
                        shipping["last_update"],
                    ),
                )


def _receipt_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "refund_id": row["refund_id"],
        "payment_id": row["payment_id"],
        "amount_cents": row["amount_cents"],
        "status": row["status"],
        "executed_at": row["executed_at"],
    }


def create_app(
    db_path: str | Path | None = None,
    seed_path: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else default_db_path()
    seed_database(resolved_db, seed_path)
    faults: list[dict[str, Any]] = []
    api = FastAPI(title="ras-commerce-mock")

    @api.middleware("http")
    async def auth_middleware(request: Request, call_next: Any) -> Any:
        if api_key is None or not api_key:
            return await call_next(request)
        if request.url.path == "/health":
            return await call_next(request)
        authorization = request.headers.get("Authorization")
        presented: str | None = None
        if authorization is not None:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                presented = parts[1].strip()
        if presented is None:
            presented = request.headers.get("X-API-Key")
        if presented is None or not hmac.compare_digest(presented, api_key):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        return await call_next(request)

    def consume_fault(method: str, path: str) -> str | None:
        for fault in faults:
            if fault["count"] <= 0:
                continue
            target = f"{method} {path}"
            if not fnmatch.fnmatchcase(target, str(fault["endpoint"])):
                continue
            fault["count"] -= 1
            return str(fault["mode"])
        return None

    @api.middleware("http")
    async def fault_middleware(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/_"):
            return await call_next(request)
        mode = consume_fault(request.method, request.url.path)
        if mode == "timeout-before-apply":
            return JSONResponse(
                status_code=504, content={"detail": "Request timed out before apply."}
            )
        if mode == "error-500-once":
            return JSONResponse(status_code=500, content={"detail": "Injected server error."})
        if mode is not None and mode.startswith("slow:"):
            await asyncio.sleep(int(mode.split(":", 1)[1]) / 1000)
        response = await call_next(request)
        if mode == "timeout-after-apply":
            return JSONResponse(
                status_code=504, content={"detail": "Request timed out after apply."}
            )
        return response

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/_faults")
    def add_fault(fault: FaultBody) -> dict[str, Any]:
        faults.append(fault.model_dump())
        return {"faults": list(faults)}

    @api.post("/_reseed")
    def reseed() -> dict[str, str]:
        faults.clear()
        seed_database(resolved_db, seed_path, reset=True)
        return {"status": "reseeded"}

    @api.get("/policy")
    def get_policy() -> dict[str, Any]:
        with closing(_connect(resolved_db)) as connection:
            row = connection.execute("SELECT version, text FROM policy LIMIT 1").fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No policy seeded.")
        return dict(row)

    @api.get("/orders/{order_id}/shipping")
    def get_shipping(order_id: str) -> dict[str, Any]:
        with closing(_connect(resolved_db)) as connection:
            row = connection.execute(
                "SELECT order_id, carrier, status, last_update FROM shipping WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"No shipping for order `{order_id}`.")
        return dict(row)

    @api.get("/orders/{order_id}")
    def get_order(order_id: str) -> dict[str, Any]:
        with closing(_connect(resolved_db)) as connection:
            row = connection.execute(
                "SELECT order_id, customer_id, status, items_summary, total_cents, created_at "
                "FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"No order `{order_id}`.")
        return dict(row)

    @api.get("/orders/{order_id}/payments")
    def get_payments(order_id: str) -> dict[str, Any]:
        with closing(_connect(resolved_db)) as connection:
            order = connection.execute(
                "SELECT 1 FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if order is None:
                raise HTTPException(status_code=404, detail=f"No order `{order_id}`.")
            rows = connection.execute(
                "SELECT payment_id, amount_cents, status, refunded_cents FROM payments "
                "WHERE order_id = ? ORDER BY payment_id",
                (order_id,),
            ).fetchall()
        payments = [dict(row) for row in rows]
        return {
            "order_id": order_id,
            "payments": payments,
            "truncated": False,
            "total": len(payments),
        }

    @api.post("/payments/{payment_id}/refunds")
    async def create_refund(
        payment_id: str,
        body: RefundBody,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        if not idempotency_key:
            raise HTTPException(status_code=400, detail="Idempotency-Key header is required.")

        with closing(_connect(resolved_db)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            payment = connection.execute(
                "SELECT payment_id, amount_cents, refunded_cents FROM payments "
                "WHERE payment_id = ?",
                (payment_id,),
            ).fetchone()
            if payment is None:
                raise HTTPException(status_code=404, detail=f"No payment `{payment_id}`.")
            existing = connection.execute(
                "SELECT refund_id, payment_id, amount_cents, status, executed_at "
                "FROM refunds WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["payment_id"] != payment_id
                    or existing["amount_cents"] != body.amount_cents
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency-Key already used for a different refund.",
                    )
                receipt = _receipt_from_row(existing)
            else:
                remaining = int(payment["amount_cents"]) - int(payment["refunded_cents"])
                if remaining <= 0 or int(payment["refunded_cents"]) > 0:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Payment `{payment_id}` is already refunded.",
                    )
                if body.amount_cents < 1 or body.amount_cents > remaining:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Refund amount must be between 1 and {remaining} cents "
                            f"for payment `{payment_id}`."
                        ),
                    )
                refund_id = f"ref_{payment_id}_{idempotency_key[:8]}"
                executed_at = datetime.now(UTC).isoformat()
                connection.execute(
                    "INSERT INTO refunds (idempotency_key, refund_id, payment_id, "
                    "amount_cents, status, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        idempotency_key,
                        refund_id,
                        payment_id,
                        body.amount_cents,
                        "succeeded",
                        executed_at,
                    ),
                )
                connection.execute(
                    "UPDATE payments SET refunded_cents = refunded_cents + ? WHERE payment_id = ?",
                    (body.amount_cents, payment_id),
                )
                receipt = {
                    "refund_id": refund_id,
                    "payment_id": payment_id,
                    "amount_cents": body.amount_cents,
                    "status": "succeeded",
                    "executed_at": executed_at,
                }
        return receipt

    return api
