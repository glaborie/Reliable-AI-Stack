from __future__ import annotations

import json
import os
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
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


def _float(source: Mapping[str, str], name: str, default: float) -> float:
    raw = source.get(name)
    return float(raw) if raw is not None else default


def _opt_int(source: Mapping[str, str], name: str) -> int | None:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return None
    return int(raw)


def _opt_decimal(source: Mapping[str, str], name: str) -> Decimal | None:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return Decimal(raw.strip())
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a decimal, got {raw!r}") from exc


def _api_keys(source: Mapping[str, str], name: str) -> dict[str, str]:
    raw = source.get(name)
    if raw is None or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"{name} JSON must be an object")
        return {str(key): str(caller) for key, caller in parsed.items()}
    mapping: dict[str, str] = {}
    for entry in text.split(","):
        item = entry.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"{name} entries must be caller=key pairs, got {item!r}")
        caller, key = item.split("=", 1)
        caller = caller.strip()
        key = key.strip()
        if not caller or not key:
            raise ValueError(f"{name} entries must be caller=key pairs, got {item!r}")
        mapping[key] = caller
    return mapping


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
    semantic_routing: bool = True
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.85
    semantic_cache_ttl_seconds: float = 300.0
    semantic_cache_max_entries: int = 128
    semantic_cache_db: str | None = None
    tenant_id: str = "default"
    actor_daily_cost_usd: Decimal | None = None
    actor_daily_tokens: int | None = None
    actor_daily_requests: int | None = None
    actor_monthly_cost_usd: Decimal | None = None
    actor_monthly_tokens: int | None = None
    actor_monthly_requests: int | None = None
    tenant_daily_cost_usd: Decimal | None = None
    tenant_daily_tokens: int | None = None
    tenant_daily_requests: int | None = None
    tenant_monthly_cost_usd: Decimal | None = None
    tenant_monthly_tokens: int | None = None
    tenant_monthly_requests: int | None = None
    global_daily_cost_usd: Decimal | None = None
    global_daily_tokens: int | None = None
    global_daily_requests: int | None = None
    global_monthly_cost_usd: Decimal | None = None
    global_monthly_tokens: int | None = None
    global_monthly_requests: int | None = None
    auth_required: bool = False
    auth_secret: str | None = None
    auth_token: str | None = None
    auth_token_ttl_seconds: int = 300
    api_keys: dict[str, str] = {}
    commerce_api_key: str | None = None
    guardrails_enabled: bool = False
    dlp_enabled: bool = False
    metrics_enabled: bool = False
    log_json: bool = False
    log_level: str = "INFO"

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
            semantic_routing=_bool(source, "RAS_SEMANTIC_ROUTING", True),
            semantic_cache_enabled=_bool(source, "RAS_SEMANTIC_CACHE", True),
            semantic_cache_threshold=_float(source, "RAS_SEMANTIC_CACHE_THRESHOLD", 0.85),
            semantic_cache_ttl_seconds=_float(source, "RAS_SEMANTIC_CACHE_TTL_SECONDS", 300.0),
            semantic_cache_max_entries=_int(source, "RAS_SEMANTIC_CACHE_MAX_ENTRIES", 128),
            semantic_cache_db=_opt_str(source, "RAS_SEMANTIC_CACHE_DB"),
            tenant_id=source.get("RAS_TENANT_ID") or "default",
            actor_daily_cost_usd=_opt_decimal(source, "RAS_BUDGET_ACTOR_DAILY_COST_USD"),
            actor_daily_tokens=_opt_int(source, "RAS_BUDGET_ACTOR_DAILY_TOKENS"),
            actor_daily_requests=_opt_int(source, "RAS_BUDGET_ACTOR_DAILY_REQUESTS"),
            actor_monthly_cost_usd=_opt_decimal(source, "RAS_BUDGET_ACTOR_MONTHLY_COST_USD"),
            actor_monthly_tokens=_opt_int(source, "RAS_BUDGET_ACTOR_MONTHLY_TOKENS"),
            actor_monthly_requests=_opt_int(source, "RAS_BUDGET_ACTOR_MONTHLY_REQUESTS"),
            tenant_daily_cost_usd=_opt_decimal(source, "RAS_BUDGET_TENANT_DAILY_COST_USD"),
            tenant_daily_tokens=_opt_int(source, "RAS_BUDGET_TENANT_DAILY_TOKENS"),
            tenant_daily_requests=_opt_int(source, "RAS_BUDGET_TENANT_DAILY_REQUESTS"),
            tenant_monthly_cost_usd=_opt_decimal(source, "RAS_BUDGET_TENANT_MONTHLY_COST_USD"),
            tenant_monthly_tokens=_opt_int(source, "RAS_BUDGET_TENANT_MONTHLY_TOKENS"),
            tenant_monthly_requests=_opt_int(source, "RAS_BUDGET_TENANT_MONTHLY_REQUESTS"),
            global_daily_cost_usd=_opt_decimal(source, "RAS_BUDGET_GLOBAL_DAILY_COST_USD"),
            global_daily_tokens=_opt_int(source, "RAS_BUDGET_GLOBAL_DAILY_TOKENS"),
            global_daily_requests=_opt_int(source, "RAS_BUDGET_GLOBAL_DAILY_REQUESTS"),
            global_monthly_cost_usd=_opt_decimal(source, "RAS_BUDGET_GLOBAL_MONTHLY_COST_USD"),
            global_monthly_tokens=_opt_int(source, "RAS_BUDGET_GLOBAL_MONTHLY_TOKENS"),
            global_monthly_requests=_opt_int(source, "RAS_BUDGET_GLOBAL_MONTHLY_REQUESTS"),
            auth_required=_bool(source, "RAS_AUTH_REQUIRED", False),
            auth_secret=_opt_str(source, "RAS_AUTH_SECRET"),
            auth_token=_opt_str(source, "RAS_AUTH_TOKEN"),
            auth_token_ttl_seconds=_int(source, "RAS_AUTH_TOKEN_TTL_SECONDS", 300),
            api_keys=_api_keys(source, "RAS_API_KEYS"),
            commerce_api_key=_opt_str(source, "RAS_COMMERCE_API_KEY"),
            guardrails_enabled=_bool(source, "RAS_GUARDRAILS_ENABLED", False),
            dlp_enabled=_bool(source, "RAS_DLP_ENABLED", False),
            metrics_enabled=_bool(source, "RAS_METRICS_ENABLED", False),
            log_json=_bool(source, "RAS_LOG_JSON", False),
            log_level=(source.get("RAS_LOG_LEVEL") or "INFO").upper(),
        )
