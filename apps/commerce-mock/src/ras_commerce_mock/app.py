from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException

_SCHEMA = """
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS shipping;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS policy;
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    items_summary TEXT NOT NULL,
    total_cents INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE payments (
    payment_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount_cents INTEGER NOT NULL,
    status TEXT NOT NULL,
    refunded_cents INTEGER NOT NULL
);
CREATE TABLE shipping (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    carrier TEXT NOT NULL,
    status TEXT NOT NULL,
    last_update TEXT NOT NULL
);
CREATE TABLE policy (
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
    # Defaults to a repo-local file so a clean clone can seed without container mounts.
    return Path(os.environ.get("RAS_COMMERCE_DB", "data/commerce.db"))


def _connect(db_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def seed_database(db_path: str | Path, seed_path: str | Path | None = None) -> None:
    path = Path(seed_path) if seed_path is not None else default_seed_path()
    payload: dict[str, Any] = yaml.safe_load(path.read_text())
    db = Path(db_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(db)) as connection, connection:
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


def create_app(db_path: str | Path | None = None, seed_path: str | Path | None = None) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else default_db_path()
    seed_database(resolved_db, seed_path)
    api = FastAPI(title="ras-commerce-mock")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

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

    return api


app = create_app()
