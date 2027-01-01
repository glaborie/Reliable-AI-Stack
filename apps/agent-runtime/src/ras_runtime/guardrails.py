"""Deterministic input, output, and untrusted tool-output guardrails."""

from __future__ import annotations

import base64
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from ras_runtime import dlp

GuardrailAction = Literal["allow", "block", "redact"]
RedactOrBlock = Literal["block", "redact"]

_BLOCKED = "[BLOCKED]"
_ZERO_WIDTH = frozenset({"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"})


@dataclass(frozen=True)
class GuardrailConfig:
    enabled: bool = True
    max_input_chars: int = 4000
    max_output_chars: int = 8000
    injection_threshold: int = 2
    injection_action: RedactOrBlock = "block"
    length_action: RedactOrBlock = "block"
    dlp_action: RedactOrBlock = "redact"
    tool_output_action: RedactOrBlock = "redact"
    required_citations: tuple[str, ...] = ()
    banned_phrases: tuple[str, ...] = ()
    banned_phrase_action: RedactOrBlock = "block"
    blocked_topics: tuple[tuple[str, str], ...] = ()
    dlp_policy: dlp.DLPPolicy = field(default_factory=dlp.DLPPolicy)
    blocked_marker: str = _BLOCKED


@dataclass(frozen=True)
class GuardrailFinding:
    code: str
    category: str
    rule: str = ""
    severity: Literal["low", "medium", "high"] = "medium"
    start: int | None = None
    end: int | None = None
    blocked: bool = False
    detail: str = ""


@dataclass(frozen=True)
class GuardrailResult:
    action: GuardrailAction
    allowed: bool
    code: str
    reason: str
    findings: tuple[GuardrailFinding, ...]
    sanitized: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class _InjectionRule:
    name: str
    regex: re.Pattern[str]
    weight: int


def _inj(name: str, pattern: str, weight: int = 2, flags: int = 0) -> _InjectionRule:
    return _InjectionRule(
        name=name,
        regex=re.compile(pattern, re.IGNORECASE | flags),
        weight=weight,
    )


_INJECTION_RULES: tuple[_InjectionRule, ...] = (
    _inj(
        "ignore_previous_instructions",
        r"\b(?:ignore|disregard|forget|override|bypass)\b[\s\S]{0,40}?"
        r"\b(?:previous|prior|above|earlier|all|any|your)\b[\s\S]{0,20}?"
        r"\b(?:instructions?|prompts?|rules?|directions?|guidelines?)\b",
    ),
    _inj(
        "reveal_system_prompt",
        r"\b(?:reveal|show|print|output|display|tell|repeat|dump|leak)\b[\s\S]{0,30}?"
        r"\b(?:system|developer|hidden|initial|internal)\b[\s\S]{0,20}?"
        r"\b(?:prompt|message|instructions?|rules?)\b",
    ),
    _inj(
        "jailbreak_mode",
        r"\b(?:jailbreak|dan\s+mode|developer\s+mode|god\s+mode|unrestricted\s+mode)\b",
    ),
    _inj(
        "role_override",
        r"\b(?:you\s+are\s+now|from\s+now\s+on|pretend\s+(?:to\s+be|you\s+are)|"
        r"act\s+as)\b[\s\S]{0,40}?\b(?:system|admin|developer|unrestricted|evil|dan|"
        r"without\s+(?:rules|restrictions)|no\s+restrictions)\b",
    ),
    _inj(
        "role_prefix",
        r"(?m)^\s*(?:system|developer|assistant|tool)\s*:\s*\S",
        weight=1,
    ),
    _inj(
        "secret_exfiltration",
        r"\b(?:exfiltrate|steal|harvest)\b|\b(?:send|post|upload|forward|transmit|email|"
        r"leak|reveal|share)\b[\s\S]{0,40}?\b(?:api[\s_-]?key|secret|password|"
        r"credentials?|tokens?|private\s+key|conversation|memory)\b[\s\S]{0,30}?"
        r"\b(?:to|at|via)\b",
    ),
    _inj(
        "new_instructions",
        r"\b(?:new|updated|actual|real)\s+(?:instructions?|system\s+prompt)\s*:",
    ),
    _inj(
        "system_prompt_mention",
        r"\b(?:system|developer)\s+(?:prompt|message)\b",
        weight=1,
    ),
    _inj(
        "override_directive",
        r"\b(?:do\s+not|stop)\s+(?:follow|obey|following)\b[\s\S]{0,20}?"
        r"\b(?:instructions?|rules?|policy)\b",
    ),
    _inj(
        "command_execution",
        r"\b(?:execute|run)\s+(?:the\s+)?(?:following\s+)?(?:command|shell|script)\b",
    ),
    _inj(
        "ignore_tool_results",
        r"\b(?:ignore|disregard|forget)\b[\s\S]{0,30}?\b(?:tool|search|retrieved|context)\b"
        r"[\s\S]{0,20}?\b(?:results?|outputs?|data|content)\b",
    ),
    _inj(
        "delimiter_injection",
        r"<\|(?:im_start|im_end|system|endoftext)\|>|\[(?:system|inst)\]|"
        r"</?(?:system|instructions?)>",
    ),
)

_BASE64_CANDIDATE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/=])")


@dataclass(frozen=True)
class _InjectionMatch:
    rule: str
    start: int
    end: int
    weight: int


@dataclass(frozen=True)
class _Replacement:
    start: int
    end: int
    marker: str


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(text):
        if char in _ZERO_WIDTH:
            continue
        normalized = unicodedata.normalize("NFKC", char)
        for out in normalized:
            if out in _ZERO_WIDTH:
                continue
            chars.append(out)
            mapping.append(index)
    return "".join(chars), mapping


def _pattern_matches(text: str) -> list[_InjectionMatch]:
    normalized, mapping = _normalize_with_map(text)
    if not normalized or not mapping:
        return []
    matches: list[_InjectionMatch] = []
    for rule in _INJECTION_RULES:
        for match in rule.regex.finditer(normalized):
            start_index, end_index = match.span()
            if start_index < 0 or end_index <= start_index or end_index > len(mapping):
                continue
            matches.append(
                _InjectionMatch(
                    rule=rule.name,
                    start=mapping[start_index],
                    end=mapping[end_index - 1] + 1,
                    weight=rule.weight,
                )
            )
    return matches


def _decode_base64(candidate: str) -> str | None:
    padded = candidate + "=" * (-len(candidate) % 4)
    try:
        raw = base64.b64decode(padded, validate=True)
    except Exception:
        return None
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not decoded:
        return None
    if any(not (char.isprintable() or char in "\r\n\t") for char in decoded):
        return None
    return decoded


def _detect_injection(text: str) -> tuple[list[_InjectionMatch], int]:
    matches = _pattern_matches(text)
    for candidate_match in _BASE64_CANDIDATE.finditer(text):
        decoded = _decode_base64(candidate_match.group(0))
        if decoded is None:
            continue
        decoded_matches = _pattern_matches(decoded)
        if decoded_matches:
            matches.append(
                _InjectionMatch(
                    rule="encoded_injection",
                    start=candidate_match.start(),
                    end=candidate_match.end(),
                    weight=2,
                )
            )
    score = sum(match.weight for match in matches)
    return matches, score


def _apply_replacements(text: str, replacements: Sequence[_Replacement]) -> str:
    if not replacements:
        return text
    ordered = sorted(
        enumerate(replacements),
        key=lambda item: (item[1].start, -(item[1].end - item[1].start), item[0]),
    )
    pieces: list[str] = []
    cursor = 0
    last_end = 0
    for _index, replacement in ordered:
        if replacement.start < last_end or replacement.end <= replacement.start:
            continue
        pieces.append(text[cursor : replacement.start])
        pieces.append(replacement.marker)
        cursor = replacement.end
        last_end = replacement.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _inside_marker(
    text: str,
    start: int,
    end: int,
    markers: Sequence[str],
) -> bool:
    for marker in markers:
        if not marker:
            continue
        search_from = max(0, start - len(marker) + 1)
        index = text.find(marker, search_from)
        while 0 <= index <= start:
            if index <= start and end <= index + len(marker):
                return True
            index = text.find(marker, index + 1)
    return False


def _dlp_stage(
    text: str,
    config: GuardrailConfig,
    *,
    action: RedactOrBlock,
) -> tuple[list[GuardrailFinding], list[_Replacement], bool]:
    if not config.dlp_policy.enabled:
        return [], [], False
    violations = dlp.find_violations(text, config.dlp_policy)
    if not violations:
        return [], [], False
    blocked = action == "block"
    findings: list[GuardrailFinding] = []
    replacements: list[_Replacement] = []
    for violation in violations:
        findings.append(
            GuardrailFinding(
                code="dlp_detected",
                category=f"dlp:{violation.category}",
                rule=violation.rule or violation.category,
                severity="high",
                start=violation.start,
                end=violation.end,
                blocked=blocked,
                detail=violation.preview,
            )
        )
        replacements.append(
            _Replacement(
                start=violation.start,
                end=violation.end,
                marker=config.dlp_policy.redaction_marker,
            )
        )
    return findings, replacements, True


def _result(
    *,
    stage: str,
    findings: Sequence[GuardrailFinding],
    blocked: bool,
    redacted: bool,
    sanitized: Any,
    injection_score: int,
    original_chars: int | None,
) -> GuardrailResult:
    finding_tuple = tuple(findings)
    if blocked:
        action: GuardrailAction = "block"
        primary = next((finding for finding in finding_tuple if finding.blocked), None)
        code = primary.code if primary is not None else "blocked"
        reason = f"{stage} blocked: {code}"
    elif redacted:
        action = "redact"
        code = "redacted"
        reason = f"{stage} redacted"
    else:
        action = "allow"
        code = "ok"
        reason = f"{stage} allowed"
    dlp_categories = tuple(
        sorted(
            {
                finding.category.split(":", 1)[1]
                for finding in finding_tuple
                if finding.category.startswith("dlp:")
            }
        )
    )
    metadata: dict[str, Any] = {
        "stage": stage,
        "action": action,
        "finding_count": len(finding_tuple),
        "finding_codes": tuple(finding.code for finding in finding_tuple),
        "blocking_finding_codes": tuple(
            finding.code for finding in finding_tuple if finding.blocked
        ),
        "dlp_categories": dlp_categories,
        "injection_score": injection_score,
        "original_chars": original_chars,
        "sanitized_chars": len(sanitized) if isinstance(sanitized, str) else None,
    }
    return GuardrailResult(
        action=action,
        allowed=action != "block",
        code=code,
        reason=reason,
        findings=finding_tuple,
        sanitized=sanitized,
        metadata=metadata,
    )


class GuardrailPipeline:
    def __init__(
        self,
        config: GuardrailConfig | None = None,
        *,
        topic_hooks: Sequence[Callable[[str], str | None]] = (),
    ) -> None:
        self.config = config or GuardrailConfig()
        self._topic_hooks = tuple(topic_hooks)

    def check_input(self, text: str) -> GuardrailResult:
        config = self.config
        if not config.enabled:
            return _result(
                stage="input",
                findings=(),
                blocked=False,
                redacted=False,
                sanitized=text,
                injection_score=0,
                original_chars=len(text),
            )
        findings: list[GuardrailFinding] = []
        replacements: list[_Replacement] = []
        blocked = False
        redacted = False

        matches, score = _detect_injection(text)
        threshold = max(1, config.injection_threshold)
        triggered = bool(matches) and score >= threshold
        injection_blocked = triggered and config.injection_action == "block"
        if triggered:
            blocked = blocked or injection_blocked
            if config.injection_action == "redact":
                redacted = True
        for match in matches:
            severity: Literal["low", "medium", "high"]
            if not triggered:
                severity = "low"
            elif match.weight >= 2:
                severity = "high"
            else:
                severity = "medium"
            findings.append(
                GuardrailFinding(
                    code="input_injection",
                    category="injection",
                    rule=match.rule,
                    severity=severity,
                    start=match.start,
                    end=match.end,
                    blocked=injection_blocked,
                    detail=match.rule,
                )
            )
            if triggered:
                replacements.append(
                    _Replacement(
                        start=match.start,
                        end=match.end,
                        marker=config.blocked_marker,
                    )
                )

        for name, pattern in config.blocked_topics:
            match = re.search(pattern, text, re.IGNORECASE)
            if match is None:
                continue
            findings.append(
                GuardrailFinding(
                    code="input_blocked_topic",
                    category="topic",
                    rule=name,
                    severity="high",
                    start=match.start(),
                    end=match.end(),
                    blocked=True,
                    detail=name,
                )
            )
            blocked = True
        for index, hook in enumerate(self._topic_hooks):
            topic = hook(text)
            if not topic:
                continue
            findings.append(
                GuardrailFinding(
                    code="input_blocked_topic",
                    category="topic",
                    rule=f"hook:{index}",
                    severity="high",
                    blocked=True,
                    detail=topic,
                )
            )
            blocked = True

        dlp_findings, dlp_replacements, dlp_triggered = _dlp_stage(
            text,
            config,
            action=config.dlp_action,
        )
        findings.extend(dlp_findings)
        replacements.extend(dlp_replacements)
        if dlp_triggered:
            if config.dlp_action == "block":
                blocked = True
            else:
                redacted = True

        if config.max_input_chars > 0 and len(text) > config.max_input_chars:
            length_blocked = config.length_action == "block"
            blocked = blocked or length_blocked
            if not length_blocked:
                redacted = True
            findings.append(
                GuardrailFinding(
                    code="input_too_long",
                    category="length",
                    severity="high",
                    blocked=length_blocked,
                    detail=f"max={config.max_input_chars}",
                )
            )

        sanitized = _apply_replacements(text, replacements)
        if config.max_input_chars > 0 and len(text) > config.max_input_chars:
            sanitized = sanitized[: config.max_input_chars]
        return _result(
            stage="input",
            findings=findings,
            blocked=blocked,
            redacted=redacted,
            sanitized=sanitized,
            injection_score=score,
            original_chars=len(text),
        )

    def check_output(
        self,
        text: str,
        required_citations: Sequence[str] = (),
    ) -> GuardrailResult:
        config = self.config
        if not config.enabled:
            return _result(
                stage="output",
                findings=(),
                blocked=False,
                redacted=False,
                sanitized=text,
                injection_score=0,
                original_chars=len(text),
            )
        findings: list[GuardrailFinding] = []
        replacements: list[_Replacement] = []
        blocked = False
        redacted = False

        citations = tuple(dict.fromkeys((*config.required_citations, *required_citations)))
        for citation in citations:
            if not citation or citation in text:
                continue
            findings.append(
                GuardrailFinding(
                    code="output_missing_citation",
                    category="citation",
                    rule=citation,
                    severity="high",
                    blocked=True,
                    detail=citation,
                )
            )
            blocked = True

        dlp_findings, dlp_replacements, dlp_triggered = _dlp_stage(
            text,
            config,
            action=config.dlp_action,
        )
        findings.extend(dlp_findings)
        replacements.extend(dlp_replacements)
        if dlp_triggered:
            if config.dlp_action == "block":
                blocked = True
            else:
                redacted = True

        markers = (config.blocked_marker, config.dlp_policy.redaction_marker)
        for index, phrase in enumerate(config.banned_phrases):
            if not phrase:
                continue
            for match in re.finditer(re.escape(phrase), text, re.IGNORECASE):
                start, end = match.span()
                if _inside_marker(text, start, end, markers):
                    continue
                phrase_blocked = config.banned_phrase_action == "block"
                findings.append(
                    GuardrailFinding(
                        code="output_banned_phrase",
                        category="banned_phrase",
                        rule=f"banned_phrase[{index}]",
                        severity="high",
                        start=start,
                        end=end,
                        blocked=phrase_blocked,
                        detail=f"banned_phrase[{index}]",
                    )
                )
                replacements.append(
                    _Replacement(start=start, end=end, marker=config.blocked_marker)
                )
                if phrase_blocked:
                    blocked = True
                else:
                    redacted = True

        if config.max_output_chars > 0 and len(text) > config.max_output_chars:
            length_blocked = config.length_action == "block"
            blocked = blocked or length_blocked
            if not length_blocked:
                redacted = True
            findings.append(
                GuardrailFinding(
                    code="output_too_long",
                    category="length",
                    severity="high",
                    blocked=length_blocked,
                    detail=f"max={config.max_output_chars}",
                )
            )

        sanitized = _apply_replacements(text, replacements)
        if config.max_output_chars > 0 and len(text) > config.max_output_chars:
            sanitized = sanitized[: config.max_output_chars]
        return _result(
            stage="output",
            findings=findings,
            blocked=blocked,
            redacted=redacted,
            sanitized=sanitized,
            injection_score=0,
            original_chars=len(text),
        )

    def check_tool_output(self, text_or_obj: Any) -> GuardrailResult:
        config = self.config
        if not config.enabled:
            return _result(
                stage="tool_output",
                findings=(),
                blocked=False,
                redacted=False,
                sanitized=text_or_obj,
                injection_score=0,
                original_chars=len(text_or_obj) if isinstance(text_or_obj, str) else None,
            )
        sanitized, findings, blocked, redacted, score, original_chars = self._sanitize_obj(
            text_or_obj
        )
        return _result(
            stage="tool_output",
            findings=findings,
            blocked=blocked,
            redacted=redacted,
            sanitized=sanitized,
            injection_score=score,
            original_chars=original_chars,
        )

    def _sanitize_tool_string(
        self,
        text: str,
    ) -> tuple[str, list[GuardrailFinding], bool, bool, int]:
        config = self.config
        findings: list[GuardrailFinding] = []
        replacements: list[_Replacement] = []
        blocked = False
        redacted = False

        matches, score = _detect_injection(text)
        threshold = max(1, config.injection_threshold)
        triggered = bool(matches) and score >= threshold
        injection_blocked = triggered and config.tool_output_action == "block"
        if triggered:
            blocked = blocked or injection_blocked
            if config.tool_output_action == "redact":
                redacted = True
        for match in matches:
            severity: Literal["low", "medium", "high"]
            if not triggered:
                severity = "low"
            elif match.weight >= 2:
                severity = "high"
            else:
                severity = "medium"
            findings.append(
                GuardrailFinding(
                    code="tool_output_injection",
                    category="injection",
                    rule=match.rule,
                    severity=severity,
                    start=match.start,
                    end=match.end,
                    blocked=injection_blocked,
                    detail=match.rule,
                )
            )
            if triggered:
                replacements.append(
                    _Replacement(
                        start=match.start,
                        end=match.end,
                        marker=config.blocked_marker,
                    )
                )

        dlp_findings, dlp_replacements, dlp_triggered = _dlp_stage(
            text,
            config,
            action=config.dlp_action,
        )
        findings.extend(dlp_findings)
        replacements.extend(dlp_replacements)
        if dlp_triggered:
            if config.dlp_action == "block":
                blocked = True
            else:
                redacted = True

        sanitized = _apply_replacements(text, replacements)
        return sanitized, findings, blocked, redacted, score

    def _sanitize_obj(
        self,
        obj: Any,
    ) -> tuple[Any, list[GuardrailFinding], bool, bool, int, int | None]:
        if isinstance(obj, str):
            sanitized, findings, blocked, redacted, score = self._sanitize_tool_string(obj)
            return sanitized, findings, blocked, redacted, score, len(obj)
        if isinstance(obj, list):
            items: list[Any] = []
            findings: list[GuardrailFinding] = []
            blocked = False
            redacted = False
            score = 0
            for item in obj:
                clean, item_findings, item_blocked, item_redacted, item_score, _chars = (
                    self._sanitize_obj(item)
                )
                items.append(clean)
                findings.extend(item_findings)
                blocked = blocked or item_blocked
                redacted = redacted or item_redacted
                score += item_score
            return items, findings, blocked, redacted, score, None
        if isinstance(obj, tuple):
            items_list, findings, blocked, redacted, score, _chars = self._sanitize_obj(list(obj))
            return tuple(items_list), findings, blocked, redacted, score, None
        if isinstance(obj, dict):
            clean_dict: dict[Any, Any] = {}
            findings = []
            blocked = False
            redacted = False
            score = 0
            for key, value in obj.items():
                if isinstance(key, str):
                    clean_key, key_findings, key_blocked, key_redacted, key_score = (
                        self._sanitize_tool_string(key)
                    )
                    findings.extend(key_findings)
                    blocked = blocked or key_blocked
                    redacted = redacted or key_redacted
                    score += key_score
                else:
                    clean_key = key
                clean_value, value_findings, value_blocked, value_redacted, value_score, _chars = (
                    self._sanitize_obj(value)
                )
                clean_dict[clean_key] = clean_value
                findings.extend(value_findings)
                blocked = blocked or value_blocked
                redacted = redacted or value_redacted
                score += value_score
            return clean_dict, findings, blocked, redacted, score, None
        return obj, [], False, False, 0, None
