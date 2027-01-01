"""Deterministic data-loss-prevention detection and redaction for PII and secrets."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MARKER = "[REDACTED]"

BUILTIN_CATEGORIES = frozenset(
    {
        "email",
        "phone",
        "credit_card",
        "ssn",
        "api_key",
        "bearer_token",
        "aws_key",
        "credential",
        "generic_secret",
    }
)


@dataclass(frozen=True)
class CustomPattern:
    name: str
    pattern: str


@dataclass(frozen=True)
class DLPPolicy:
    enabled: bool = True
    disabled_categories: frozenset[str] = frozenset()
    redaction_marker: str = DEFAULT_MARKER
    allowlist_patterns: tuple[str, ...] = ()
    custom_patterns: tuple[CustomPattern, ...] = ()


@dataclass(frozen=True)
class DLPFinding:
    category: str
    start: int
    end: int
    preview: str
    rule: str = ""


@dataclass(frozen=True)
class RedactionResult:
    redacted: str
    findings: tuple[DLPFinding, ...] = field(default_factory=tuple)


def _luhn_valid(value: str) -> bool:
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _ssn_valid(value: str) -> bool:
    match = re.fullmatch(r"(\d{3})-(\d{2})-(\d{4})", value)
    if match is None:
        return False
    area, group, serial = (int(part) for part in match.groups())
    if area == 0 or area == 666 or area >= 900:
        return False
    return group != 0 and serial != 0


def _generic_secret_valid(value: str) -> bool:
    return (
        len(value) >= 32 and any(ch.isalpha() for ch in value) and any(ch.isdigit() for ch in value)
    )


@dataclass(frozen=True)
class _Rule:
    category: str
    name: str
    regex: re.Pattern[str]
    group: int = 0
    validator: Callable[[str], bool] | None = None


def _rule(
    category: str,
    name: str,
    pattern: str,
    *,
    group: int = 0,
    flags: int = 0,
    validator: Callable[[str], bool] | None = None,
) -> _Rule:
    return _Rule(
        category=category,
        name=name,
        regex=re.compile(pattern, flags),
        group=group,
        validator=validator,
    )


_RULES: tuple[_Rule, ...] = (
    _rule(
        "email",
        "email",
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        flags=re.IGNORECASE,
    ),
    _rule(
        "phone",
        "phone",
        r"(?<![\w.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w.-])",
    ),
    _rule(
        "credit_card",
        "credit_card",
        r"(?<![\w-])(\d(?:[ -]?\d){12,18})(?![\w-])",
        group=1,
        validator=_luhn_valid,
    ),
    _rule(
        "ssn",
        "ssn",
        r"(?<![\w-])(\d{3}-\d{2}-\d{4})(?![\w-])",
        group=1,
        validator=_ssn_valid,
    ),
    _rule(
        "aws_key",
        "aws_access_key_id",
        r"(?<![A-Z0-9])(?:AKIA|ASIA|AIDA|AROA)[A-Z0-9]{16}(?![A-Z0-9])",
    ),
    _rule(
        "api_key",
        "api_key_prefix",
        r"(?<![A-Za-z0-9])(?:sk|pk|rk)-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}",
    ),
    _rule(
        "api_key",
        "github_token",
        r"(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}",
    ),
    _rule(
        "bearer_token",
        "bearer_token",
        r"\bBearer\s+([A-Za-z0-9._~+/=-]{8,})",
        group=1,
        flags=re.IGNORECASE,
    ),
    _rule(
        "credential",
        "credential_assignment",
        r"(?i)(?<![\w-])(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
        r"refresh[_-]?token|client[_-]?secret|secret[_-]?key|aws[_-]?secret[_-]?access[_-]?key|"
        r"secret|password|passwd|pwd|token)[\"']?\s*[:=]\s*[\"']?([^\s\"'&,;]{4,})[\"']?",
        group=1,
    ),
    _rule(
        "generic_secret",
        "long_token",
        r"(?<![\w+/=-])[A-Za-z0-9+/=_-]{32,}(?![\w+/=-])",
        validator=_generic_secret_valid,
    ),
)


def _preview(category: str) -> str:
    # Only category + mask; raw matched values never leave the detector.
    return f"{category}:***"


def _marker_spans(text: str, marker: str) -> list[tuple[int, int]]:
    if not marker:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(marker, start)
        if index < 0:
            break
        spans.append((index, index + len(marker)))
        start = index + len(marker)
    return spans


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)


def _compile_custom(
    policy: DLPPolicy,
) -> list[_Rule]:
    rules: list[_Rule] = []
    for custom in policy.custom_patterns:
        if custom.name in policy.disabled_categories:
            continue
        rules.append(
            _rule(
                custom.name,
                f"custom:{custom.name}",
                custom.pattern,
                validator=None,
            )
        )
    return rules


def find_violations(text: str, policy: DLPPolicy | None = None) -> list[DLPFinding]:
    active_policy = policy or DLPPolicy()
    if not active_policy.enabled or not text:
        return []
    marker_spans = _marker_spans(text, active_policy.redaction_marker)
    allow_spans: list[tuple[int, int]] = []
    for pattern in active_policy.allowlist_patterns:
        allow_spans.extend(match.span() for match in re.finditer(pattern, text))

    candidates: list[tuple[int, int, int, DLPFinding]] = []
    rules = list(_RULES) + _compile_custom(active_policy)
    for priority, rule in enumerate(rules):
        if rule.category in active_policy.disabled_categories:
            continue
        for match in rule.regex.finditer(text):
            start, end = match.span(rule.group)
            if start < 0 or end <= start:
                continue
            value = match.group(rule.group)
            if rule.validator is not None and not rule.validator(value):
                continue
            if _overlaps(start, end, marker_spans) or _overlaps(start, end, allow_spans):
                continue
            finding = DLPFinding(
                category=rule.category,
                start=start,
                end=end,
                preview=_preview(rule.category),
                rule=rule.name,
            )
            candidates.append((start, priority, -(end - start), finding))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    selected: list[DLPFinding] = []
    occupied: list[tuple[int, int]] = []
    for _start, _priority, _neg_len, finding in candidates:
        if _overlaps(finding.start, finding.end, occupied):
            continue
        occupied.append((finding.start, finding.end))
        selected.append(finding)
    return selected


def redact_text(text: str, policy: DLPPolicy | None = None) -> RedactionResult:
    active_policy = policy or DLPPolicy()
    findings = find_violations(text, active_policy)
    if not active_policy.enabled or not findings:
        return RedactionResult(redacted=text, findings=())
    pieces: list[str] = []
    cursor = 0
    for finding in findings:
        pieces.append(text[cursor : finding.start])
        pieces.append(active_policy.redaction_marker)
        cursor = finding.end
    pieces.append(text[cursor:])
    return RedactionResult(redacted="".join(pieces), findings=tuple(findings))


def redact_value_with_findings(
    obj: Any, policy: DLPPolicy | None = None
) -> tuple[Any, list[DLPFinding]]:
    if isinstance(obj, str):
        result = redact_text(obj, policy)
        return result.redacted, list(result.findings)
    if isinstance(obj, (list, tuple)):
        items: list[Any] = []
        findings: list[DLPFinding] = []
        for item in obj:
            cleaned, item_findings = redact_value_with_findings(item, policy)
            items.append(cleaned)
            findings.extend(item_findings)
        return (type(obj)(items) if isinstance(obj, list) else tuple(items)), findings
    if isinstance(obj, dict):
        cleaned_dict: dict[Any, Any] = {}
        findings = []
        for key, value in obj.items():
            if isinstance(key, str):
                key_result = redact_text(key, policy)
                clean_key: Any = key_result.redacted
                findings.extend(key_result.findings)
            else:
                clean_key = key
            cleaned, value_findings = redact_value_with_findings(value, policy)
            cleaned_dict[clean_key] = cleaned
            findings.extend(value_findings)
        return cleaned_dict, findings
    # ContractModel-like pydantic objects are flattened to redacted dicts.
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(mode="json")
        except TypeError:
            dumped = model_dump()
        return redact_value_with_findings(dumped, policy)
    return obj, []


def redact_value(obj: Any, policy: DLPPolicy | None = None) -> Any:
    cleaned, _findings = redact_value_with_findings(obj, policy)
    return cleaned


def contains_sensitive(text: str, policy: DLPPolicy | None = None) -> bool:
    return bool(find_violations(text, policy))
