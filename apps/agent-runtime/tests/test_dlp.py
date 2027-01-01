from __future__ import annotations

from ras_runtime.dlp import (
    CustomPattern,
    DLPFinding,
    DLPPolicy,
    RedactionResult,
    contains_sensitive,
    find_violations,
    redact_text,
    redact_value,
    redact_value_with_findings,
)

CARD = "4111 1111 1111 1111"
SSN = "123-45-6789"
EMAIL = "jane.doe@example.com"
PHONE = "+1-555-123-4567"
API_KEY = "sk-test-abcdefghijklmnopqrstuvwxyz123456"
AWS_KEY = "AKIAABCDEFGHIJKLMNOP"
BEARER = "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
PASSWORD = "password=hunter2secret"
GENERIC_SECRET = "Ab3" + "x" * 30


def categories(text: str, policy: DLPPolicy | None = None) -> list[str]:
    return [finding.category for finding in find_violations(text, policy)]


def test_detects_and_redacts_each_builtin_category() -> None:
    cases = [
        (EMAIL, "email"),
        (PHONE, "phone"),
        (CARD, "credit_card"),
        (SSN, "ssn"),
        (API_KEY, "api_key"),
        (AWS_KEY, "aws_key"),
        (BEARER, "bearer_token"),
        (PASSWORD, "credential"),
        (GENERIC_SECRET, "generic_secret"),
    ]
    for raw, expected in cases:
        findings = find_violations(raw)
        assert findings, f"expected {expected} to be detected"
        assert expected in [finding.category for finding in findings]
        result = redact_text(raw)
        assert isinstance(result, RedactionResult)
        assert result.redacted != raw
        assert raw not in result.redacted
        assert "[REDACTED]" in result.redacted
        assert result.findings
        assert all(isinstance(finding, DLPFinding) for finding in result.findings)


def test_findings_never_contain_raw_secret_values() -> None:
    text = " ".join([EMAIL, PHONE, CARD, SSN, API_KEY, AWS_KEY, BEARER, PASSWORD, GENERIC_SECRET])
    findings = find_violations(text)
    rendered = repr(findings)
    for raw in [EMAIL, PHONE, CARD, SSN, API_KEY, AWS_KEY, BEARER, PASSWORD, GENERIC_SECRET]:
        assert raw not in rendered
        assert raw not in {finding.preview for finding in findings}
    assert all(finding.preview.endswith(":***") for finding in findings)
    assert all(0 <= finding.start < finding.end <= len(text) for finding in findings)


def test_offsets_cover_matched_values_in_order() -> None:
    text = f"Contact {EMAIL} or use {API_KEY}."
    findings = find_violations(text)
    assert [finding.category for finding in findings] == ["email", "api_key"]
    assert text[findings[0].start : findings[0].end] == EMAIL
    assert text[findings[1].start : findings[1].end] == API_KEY
    assert [finding.start for finding in findings] == sorted(finding.start for finding in findings)


def test_validates_luhn_ssn_and_plausible_numbers() -> None:
    assert find_violations("4111 1111 1111 1112") == []
    assert find_violations("000-12-1234") == []
    assert find_violations("666-12-1234") == []
    assert find_violations("900-12-1234") == []
    assert find_violations("order 4471 on 2027-01-01 total 42") == []


def test_credential_redaction_preserves_key_name() -> None:
    result = redact_text(PASSWORD)
    assert result.redacted == "password=[REDACTED]"
    assert result.findings[0].category == "credential"


def test_bearer_redaction_preserves_scheme() -> None:
    result = redact_text(BEARER)
    assert result.redacted == "Bearer [REDACTED]"
    assert result.findings[0].category == "bearer_token"


def test_idempotent_redaction() -> None:
    text = f"Reach {EMAIL} with key {API_KEY} and card {CARD}."
    first = redact_text(text)
    second = redact_text(first.redacted)
    assert second.redacted == first.redacted
    assert second.findings == ()


def test_custom_marker_is_idempotent_even_when_marker_matches_custom_rule() -> None:
    policy = DLPPolicy(
        redaction_marker="[SECRET]",
        custom_patterns=(CustomPattern(name="secret_tag", pattern=r"SECRET"),),
    )
    first = redact_text("token=SECRET", policy)
    assert "SECRET" in first.redacted
    second = redact_text(first.redacted, policy)
    assert second.redacted == first.redacted
    assert second.findings == ()


def test_policy_category_toggles() -> None:
    text = f"{EMAIL} {API_KEY}"
    policy = DLPPolicy(disabled_categories=frozenset({"email"}))
    result = redact_text(text, policy)
    assert EMAIL in result.redacted
    assert API_KEY not in result.redacted
    assert [finding.category for finding in result.findings] == ["api_key"]


def test_policy_disabled_returns_input_unchanged() -> None:
    result = redact_text(f"email {EMAIL}", DLPPolicy(enabled=False))
    assert result.redacted == f"email {EMAIL}"
    assert result.findings == ()
    assert find_violations(EMAIL, DLPPolicy(enabled=False)) == []
    assert not contains_sensitive(EMAIL, DLPPolicy(enabled=False))


def test_allowlist_exempts_matches() -> None:
    policy = DLPPolicy(allowlist_patterns=(r"support@example\.com",))
    text = "support@example.com and jane.doe@example.com"
    result = redact_text(text, policy)
    assert "support@example.com" in result.redacted
    assert "jane.doe@example.com" not in result.redacted
    assert result.redacted == "support@example.com and [REDACTED]"


def test_custom_patterns() -> None:
    policy = DLPPolicy(custom_patterns=(CustomPattern(name="employee_id", pattern=r"EMP-\d{5}"),))
    text = "Employee EMP-12345 called."
    assert categories(text, policy) == ["employee_id"]
    result = redact_text(text, policy)
    assert result.redacted == "Employee [REDACTED] called."
    assert result.findings[0].rule == "custom:employee_id"
    assert "EMP-12345" not in repr(result.findings)
    disabled = DLPPolicy(
        disabled_categories=frozenset({"employee_id"}),
        custom_patterns=policy.custom_patterns,
    )
    assert find_violations(text, disabled) == []


def test_redact_value_recurses_dict_list_tuple_and_model_dump() -> None:
    class ModelLike:
        def model_dump(self) -> dict[str, object]:
            return {"note": f"email {EMAIL}", "nested": [API_KEY]}

    payload = {
        "contact": f"{EMAIL}",
        "items": [{"secret": PASSWORD}, (AWS_KEY, 42)],
        "safe": 7,
        "model": ModelLike(),
    }
    result = redact_value(payload)
    rendered = repr(result)
    for raw in [EMAIL, API_KEY, AWS_KEY, PASSWORD, "hunter2secret"]:
        assert raw not in rendered
    assert result["safe"] == 7
    assert isinstance(result["items"][1], tuple)
    assert isinstance(result["model"], dict)
    assert result["items"][1][1] == 42


def test_redact_value_handles_non_string_scalars() -> None:
    assert redact_value(None) is None
    assert redact_value(123) == 123
    assert redact_value(3.5) == 3.5
    assert redact_value(True) is True


def test_contains_sensitive() -> None:
    assert contains_sensitive(f"write to {EMAIL}")
    assert not contains_sensitive("order 4471 refund status")


def test_redact_value_with_findings_collects_nested_and_key_findings() -> None:
    class ModelLike:
        def model_dump(self) -> dict[str, object]:
            return {"note": f"email {EMAIL}"}

    payload = {f"key-{EMAIL}": [API_KEY, (AWS_KEY, {"model": ModelLike()})]}
    cleaned, findings = redact_value_with_findings(payload)
    assert cleaned == redact_value(payload)
    assert repr(cleaned).find(EMAIL) == -1
    assert {finding.category for finding in findings} == {"email", "api_key", "aws_key"}
    assert all(isinstance(finding, DLPFinding) for finding in findings)
