from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal, cast

from ras_contracts import ContractModel

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_Mode = Literal["scripted", "live", "replay"]


def _bool(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = source.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _int(source: Mapping[str, str], name: str, default: int) -> int:
    raw = source.get(name)
    return int(raw) if raw is not None else default


def _opt_str(source: Mapping[str, str], name: str) -> str | None:
    return source.get(name) or None


class Settings(ContractModel):
    mode: _Mode = "scripted"
    model_router: str | None = None
    model_agent: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    max_steps: int = 12
    max_tokens: int = 20000
    max_context_tokens: int = 6000
    max_wall_seconds: int = 60
    max_cost_usd: Decimal = Decimal("0.10")
    approval_threshold_cents: int = 2500
    max_refund_cents: int = 10000
    max_run_refund_cents: int = 10000
    writes_per_run: int = 1
    write_rate_limit_per_min: int = 5
    approval_ttl_seconds: int = 300
    writes_disabled: bool = False
    ledger_pending_ttl_seconds: int = 30
    db_path: str = "/data/reliable.db"
    trace_dir: str = "/data/traces"
    commerce_url: str = "http://commerce-mock:8001"
    commerce_db: str = "/data/commerce.db"
    record_fixtures: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        mode = source.get("RAS_MODE", "scripted")
        if mode not in ("scripted", "live", "replay"):
            raise ValueError(f"RAS_MODE must be scripted, live, or replay, got {mode!r}")
        return cls(
            mode=cast(_Mode, mode),
            model_router=_opt_str(source, "RAS_MODEL_ROUTER"),
            model_agent=_opt_str(source, "RAS_MODEL_AGENT"),
            base_url=_opt_str(source, "RAS_BASE_URL"),
            api_key=_opt_str(source, "RAS_API_KEY"),
            max_steps=_int(source, "RAS_MAX_STEPS", 12),
            max_tokens=_int(source, "RAS_MAX_TOKENS", 20000),
            max_context_tokens=_int(source, "RAS_MAX_CONTEXT_TOKENS", 6000),
            max_wall_seconds=_int(source, "RAS_MAX_WALL_SECONDS", 60),
            max_cost_usd=Decimal(source.get("RAS_MAX_COST_USD", "0.10")),
            approval_threshold_cents=_int(source, "RAS_APPROVAL_THRESHOLD_CENTS", 2500),
            max_refund_cents=_int(source, "RAS_MAX_REFUND_CENTS", 10000),
            max_run_refund_cents=_int(source, "RAS_MAX_RUN_REFUND_CENTS", 10000),
            writes_per_run=_int(source, "RAS_WRITES_PER_RUN", 1),
            write_rate_limit_per_min=_int(source, "RAS_WRITE_RATE_LIMIT_PER_MIN", 5),
            approval_ttl_seconds=_int(source, "RAS_APPROVAL_TTL_SECONDS", 300),
            writes_disabled=_bool(source, "RAS_WRITES_DISABLED", False),
            ledger_pending_ttl_seconds=_int(source, "RAS_LEDGER_PENDING_TTL_SECONDS", 30),
            db_path=source.get("RAS_DB_PATH", "/data/reliable.db"),
            trace_dir=source.get("RAS_TRACE_DIR", "/data/traces"),
            commerce_url=source.get("RAS_COMMERCE_URL", "http://commerce-mock:8001"),
            commerce_db=source.get("RAS_COMMERCE_DB", "/data/commerce.db"),
            record_fixtures=_bool(source, "RAS_RECORD_FIXTURES", False),
        )
