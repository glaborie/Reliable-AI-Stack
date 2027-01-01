from __future__ import annotations

import pytest
from ras_runtime.auth import (
    AuthConfig,
    AuthError,
    AuthPrincipal,
    hash_api_key,
    issue_scoped_credential_token,
    issue_token,
    require_bearer,
    require_distinct_approver,
    verify_bearer_header,
    verify_token,
)

SECRET = "test-signing-secret-value"


def test_token_round_trip() -> None:
    token = issue_token(
        "cust_1",
        "customer",
        ["refunds:read", "refunds:write"],
        secret=SECRET,
        ttl_seconds=60,
        now=1000,
        token_id="tok_1",
    )
    principal = verify_token(token, secret=SECRET, now=1060)
    assert principal == AuthPrincipal(
        subject_id="cust_1",
        role="customer",
        scopes=frozenset({"refunds:read", "refunds:write"}),
        expires_at=1060,
        token_id="tok_1",
    )


def test_token_issue_is_deterministic_with_injected_now() -> None:
    first = issue_token("svc", "service", ["a"], secret=SECRET, ttl_seconds=30, now=500)
    second = issue_token("svc", "service", ["a"], secret=SECRET, ttl_seconds=30, now=500)
    assert first == second


def test_token_tamper_rejected() -> None:
    token = issue_token(
        "cust_1", "customer", ["refunds:read"], secret=SECRET, ttl_seconds=60, now=100
    )
    payload, signature = token.split(".")
    tampered_payload = payload[:-1] + ("A" if payload[-1] != "A" else "B")
    with pytest.raises(AuthError) as payload_err:
        verify_token(f"{tampered_payload}.{signature}", secret=SECRET, now=101)
    assert payload_err.value.code == "invalid_token"
    tampered_sig = signature[:-1] + ("A" if signature[-1] != "A" else "B")
    with pytest.raises(AuthError) as sig_err:
        verify_token(f"{payload}.{tampered_sig}", secret=SECRET, now=101)
    assert sig_err.value.code == "invalid_token"
    with pytest.raises(AuthError) as secret_err:
        verify_token(token, secret="other-secret", now=101)
    assert secret_err.value.code == "invalid_token"


@pytest.mark.parametrize("bad", ["", "not-a-token", "a.b.c", ".sig", "payload."])
def test_token_malformed_rejected(bad: str) -> None:
    with pytest.raises(AuthError) as err:
        verify_token(bad, secret=SECRET, now=100)
    assert err.value.code == "invalid_token"


def test_token_expiry_and_clock_skew() -> None:
    token = issue_token("cust_1", "customer", [], secret=SECRET, ttl_seconds=10, now=100)
    assert verify_token(token, secret=SECRET, now=110).subject_id == "cust_1"
    with pytest.raises(AuthError) as err:
        verify_token(token, secret=SECRET, now=110.5)
    assert err.value.code == "expired_token"
    # Skew allows slightly late verification.
    assert (
        verify_token(token, secret=SECRET, now=110.5, allowed_clock_skew_seconds=1).expires_at
        == 110
    )
    with pytest.raises(AuthError) as skew_err:
        verify_token(token, secret=SECRET, now=112, allowed_clock_skew_seconds=1)
    assert skew_err.value.code == "expired_token"


def test_token_role_and_scope_checks() -> None:
    token = issue_token("svc", "service", ["budget:write"], secret=SECRET, ttl_seconds=60, now=0)
    assert (
        verify_token(
            token, secret=SECRET, now=1, required_role="service", required_scopes=("budget:write",)
        ).role
        == "service"
    )
    with pytest.raises(AuthError) as role_err:
        verify_token(token, secret=SECRET, now=1, required_role="admin")
    assert role_err.value.code == "insufficient_role"
    with pytest.raises(AuthError) as scope_err:
        verify_token(token, secret=SECRET, now=1, required_scopes=("budget:write", "admin"))
    assert scope_err.value.code == "insufficient_scope"


def test_scoped_credential_token_helper() -> None:
    token = issue_scoped_credential_token(
        "tool_call_1", ["refunds:write"], secret=SECRET, ttl_seconds=20, now=200
    )
    principal = verify_token(
        token, secret=SECRET, now=210, required_role="service", required_scopes=("refunds:write",)
    )
    assert principal.subject_id == "tool_call_1"
    assert principal.expires_at == 220


def test_invalid_issue_args() -> None:
    with pytest.raises(ValueError):
        issue_token("", "service", [], secret=SECRET, ttl_seconds=10)
    with pytest.raises(ValueError):
        issue_token("x", "service", [], secret=SECRET, ttl_seconds=0)
    with pytest.raises(ValueError):
        issue_token("x", "wizard", [], secret=SECRET, ttl_seconds=10)
    with pytest.raises(ValueError):
        issue_token("x", "service", [], secret="", ttl_seconds=10)


def test_errors_never_leak_secret_or_token() -> None:
    token = issue_token("cust_1", "customer", [], secret=SECRET, ttl_seconds=10, now=0)
    errors: list[AuthError] = []
    for kwargs in [
        {"secret": "wrong-secret-xyz"},
        {"secret": SECRET, "now": 100},
        {"secret": SECRET, "now": 1, "required_role": "admin"},
        {"secret": SECRET, "now": 1, "required_scopes": ("missing",)},
    ]:
        with pytest.raises(AuthError) as err:
            verify_token(token, **kwargs)  # type: ignore[arg-type]
        errors.append(err.value)
    for err in errors:
        message = str(err) + repr(err.args)
        assert SECRET not in message
        assert token not in message
        assert token.split(".")[1] not in message
        assert "wrong-secret-xyz" not in message
    with pytest.raises(AuthError) as bearer_err:
        verify_bearer_header("Bearer super-secret-key", ["other-key"])
    assert "super-secret-key" not in str(bearer_err.value)


def test_bearer_header_mapping_and_sequence() -> None:
    keys = {"key-alpha": "caller_a", "key-beta": "caller_b"}
    assert verify_bearer_header("Bearer key-beta", keys) == "caller_b"
    assert verify_bearer_header("bearer   key-alpha", keys) == "caller_a"
    assert require_bearer("Bearer key-alpha", keys) == "caller_a"
    assert verify_bearer_header("Bearer s3", ["s1", "s2", "s3"]) == "s3"


@pytest.mark.parametrize(
    "header",
    [None, "", "Bearer", "Basic abc", "Bearer ", "Token abc", "Bearer a b"],
)
def test_bearer_header_malformed(header: str | None) -> None:
    with pytest.raises(AuthError) as err:
        verify_bearer_header(header, {"k": "caller"})
    assert err.value.code == "invalid_bearer"


def test_bearer_unknown_key() -> None:
    with pytest.raises(AuthError) as err:
        verify_bearer_header("Bearer nope", {"k": "caller"})
    assert err.value.code == "invalid_api_key"
    with pytest.raises(AuthError) as empty_err:
        verify_bearer_header("Bearer k", {})
    assert empty_err.value.code == "invalid_api_key"


def test_hash_api_key() -> None:
    digest = hash_api_key("secret-key")
    assert digest == hash_api_key("secret-key")
    assert digest != "secret-key"
    assert len(digest) == 64


def test_four_eyes() -> None:
    require_distinct_approver("cust_1", "appr_1")
    require_distinct_approver("cust_1", "admin_1", actor_role="customer", approver_role="admin")
    require_distinct_approver("cust_1", "appr_1", actor_role="customer", approver_role="approver")
    with pytest.raises(AuthError) as same:
        require_distinct_approver("cust_1", "cust_1")
    assert same.value.code == "four_eyes_violation"
    with pytest.raises(AuthError) as blank:
        require_distinct_approver("", "appr_1")
    assert blank.value.code == "four_eyes_violation"
    with pytest.raises(AuthError) as wrong_role:
        require_distinct_approver("cust_1", "svc_1", approver_role="service")
    assert wrong_role.value.code == "insufficient_role"
    with pytest.raises(AuthError) as bad_actor_role:
        require_distinct_approver("cust_1", "appr_1", actor_role="root")
    assert bad_actor_role.value.code == "insufficient_role"


def test_auth_config_defaults() -> None:
    config = AuthConfig(secret="s", api_keys={"k": "caller"})
    assert config.required is True
    assert config.token_ttl_seconds == 300
    assert config.api_keys["k"] == "caller"
