"""Self-contained authentication primitives: signed tokens, API keys, approver four-eyes.

No environment reads: callers supply configuration via ``AuthConfig`` or keyword arguments.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

Role = Literal["customer", "approver", "service", "admin"]
ROLES: frozenset[str] = frozenset({"customer", "approver", "service", "admin"})
APPROVER_ROLES: frozenset[str] = frozenset({"approver", "admin"})

_TOKEN_VERSION = 1


class AuthError(Exception):
    """Typed authentication/authorization failure; messages never contain secrets or tokens."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message or code)


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def _secret_bytes(secret: str) -> bytes:
    if not secret:
        raise ValueError("auth secret must not be empty")
    return secret.encode("utf-8")


def _sign(secret: str, payload_segment: str) -> str:
    digest = hmac.new(_secret_bytes(secret), payload_segment.encode("utf-8"), hashlib.sha256)
    return _b64encode(digest.digest())


def _now_seconds(now: float | None) -> float:
    return time.time() if now is None else float(now)


def _validate_role(role: str) -> Role:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    return cast(Role, role)


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    subject_id: str
    role: Role
    scopes: frozenset[str]
    expires_at: float
    token_id: str | None = None


@dataclass(frozen=True, slots=True)
class AuthConfig:
    secret: str
    required: bool = True
    # Maps api key -> caller id. Use ``hash_api_key`` when persisting keys.
    api_keys: Mapping[str, str] = field(default_factory=dict)
    token_ttl_seconds: int = 300


def issue_token(
    subject_id: str,
    role: str,
    scopes: Sequence[str] | frozenset[str],
    *,
    secret: str,
    ttl_seconds: int,
    now: float | None = None,
    token_id: str | None = None,
) -> str:
    if not subject_id:
        raise ValueError("subject_id must not be empty")
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive")
    issued_at = _now_seconds(now)
    payload: dict[str, Any] = {
        "v": _TOKEN_VERSION,
        "sub": subject_id,
        "role": _validate_role(role),
        "scopes": sorted(set(scopes)),
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
    }
    if token_id is not None:
        payload["jti"] = token_id
    encoded = _b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return f"{encoded}.{_sign(secret, encoded)}"


def issue_scoped_credential_token(
    subject_id: str,
    scopes: Sequence[str] | frozenset[str],
    *,
    secret: str,
    ttl_seconds: int,
    role: str = "service",
    now: float | None = None,
    token_id: str | None = None,
) -> str:
    return issue_token(
        subject_id,
        role,
        scopes,
        secret=secret,
        ttl_seconds=ttl_seconds,
        now=now,
        token_id=token_id,
    )


def verify_token(
    token: str,
    *,
    secret: str,
    now: float | None = None,
    required_role: str | None = None,
    required_scopes: Sequence[str] = (),
    allowed_clock_skew_seconds: float = 0,
) -> AuthPrincipal:
    if not isinstance(token, str) or token.count(".") != 1:
        raise AuthError("invalid_token", "malformed token")
    encoded, signature = token.split(".", 1)
    if not encoded or not signature:
        raise AuthError("invalid_token", "malformed token")
    expected = _sign(secret, encoded)
    if not hmac.compare_digest(expected.encode("utf-8"), signature.encode("utf-8")):
        raise AuthError("invalid_token", "bad token signature")
    try:
        payload = json.loads(_b64decode(encoded))
    except (ValueError, UnicodeDecodeError):
        raise AuthError("invalid_token", "malformed token payload") from None
    if not isinstance(payload, dict) or payload.get("v") != _TOKEN_VERSION:
        raise AuthError("invalid_token", "unsupported token payload")
    subject_id = payload.get("sub")
    role = payload.get("role")
    scopes = payload.get("scopes")
    expires_at = payload.get("exp")
    token_id = payload.get("jti")
    if (
        not isinstance(subject_id, str)
        or not subject_id
        or not isinstance(role, str)
        or role not in ROLES
        or not isinstance(scopes, list)
        or not all(isinstance(s, str) for s in scopes)
        or not isinstance(expires_at, (int, float))
        or isinstance(expires_at, bool)
        or (token_id is not None and not isinstance(token_id, str))
    ):
        raise AuthError("invalid_token", "malformed token payload")
    if _now_seconds(now) > expires_at + allowed_clock_skew_seconds:
        raise AuthError("expired_token", "token expired")
    principal = AuthPrincipal(
        subject_id=subject_id,
        role=cast(Role, role),
        scopes=frozenset(scopes),
        expires_at=float(expires_at),
        token_id=token_id,
    )
    if required_role is not None and principal.role != required_role:
        raise AuthError("insufficient_role", "role not permitted")
    missing = set(required_scopes) - principal.scopes
    if missing:
        raise AuthError("insufficient_scope", "required scope missing")
    return principal


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _key_pairs(
    configured_keys: Mapping[str, str] | Sequence[str],
) -> list[tuple[str, str]]:
    if isinstance(configured_keys, Mapping):
        return [(str(key), str(caller)) for key, caller in configured_keys.items()]
    return [(str(key), str(key)) for key in configured_keys]


def verify_bearer_header(
    header: str | None,
    configured_keys: Mapping[str, str] | Sequence[str],
) -> str:
    """Return caller id for ``Authorization: Bearer <key>``.

    ``configured_keys`` maps api key -> caller id; a plain sequence uses the key as caller id.
    """
    if not header:
        raise AuthError("invalid_bearer", "missing authorization header")
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AuthError("invalid_bearer", "malformed authorization header")
    presented = parts[1].strip()
    if any(char.isspace() for char in presented):
        raise AuthError("invalid_bearer", "malformed authorization header")
    matched: str | None = None
    for key, caller in _key_pairs(configured_keys):
        same = hmac.compare_digest(presented.encode("utf-8"), key.encode("utf-8"))
        if same and matched is None:
            matched = caller
    if matched is None:
        raise AuthError("invalid_api_key", "unknown api key")
    return matched


def require_bearer(
    header: str | None,
    configured_keys: Mapping[str, str] | Sequence[str],
) -> str:
    return verify_bearer_header(header, configured_keys)


def require_distinct_approver(
    actor_id: str,
    approver_id: str,
    *,
    actor_role: str | None = None,
    approver_role: str | None = None,
) -> None:
    if not actor_id or not approver_id or actor_id == approver_id:
        raise AuthError("four_eyes_violation", "approver must be distinct from actor")
    if approver_role is not None and approver_role not in APPROVER_ROLES:
        raise AuthError("insufficient_role", "approver role required")
    if actor_role is not None and actor_role not in ROLES:
        raise AuthError("insufficient_role", "unknown actor role")
