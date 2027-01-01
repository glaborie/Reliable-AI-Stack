from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from ras_contracts import Message, ModelClient, ModelRequest, Route, RouteBranch, TaskType

from .config import Settings
from .events import EventSink
from .semantic import SemanticRouter

CONFIDENCE_THRESHOLD = 0.6

CLASSIFY_PROMPT = (
    "Classify the customer request. Reply with JSON only: "
    '{"branch": "agent|direct_answer|fixed_workflow|human", '
    '"task_type": '
    '"refund_dispute|order_status|receipt_resend|cancel_before_ship|'
    'policy_question|legal_or_abuse|unspecified", '
    '"confidence": 0.0}'
)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    pattern: re.Pattern[str]
    branch: RouteBranch
    task_type: TaskType


@dataclass(frozen=True)
class Routed:
    route: Route
    latency_ms: float


RULES: tuple[Rule, ...] = (
    Rule(
        "legal_or_abuse",
        re.compile(
            r"lawsuit|attorney|lawyer|legal action|chargeback|fraud|police|regulator",
            re.IGNORECASE,
        ),
        RouteBranch.human,
        TaskType.legal_or_abuse,
    ),
    Rule(
        "receipt_resend",
        re.compile(r"(resend|send again).*(receipt|invoice)", re.IGNORECASE),
        RouteBranch.fixed_workflow,
        TaskType.receipt_resend,
    ),
    Rule(
        "cancel_before_ship",
        re.compile(r"cancel (my )?order|cancel.*ord_\d+", re.IGNORECASE),
        RouteBranch.fixed_workflow,
        TaskType.cancel_before_ship,
    ),
    Rule(
        "order_status",
        re.compile(r"(where is|status of|track)\b.*(order|ord_\d+)", re.IGNORECASE),
        RouteBranch.fixed_workflow,
        TaskType.order_status,
    ),
    Rule(
        "policy_question",
        re.compile(r"(refund|return) policy|how long.*refund", re.IGNORECASE),
        RouteBranch.direct_answer,
        TaskType.policy_question,
    ),
    Rule(
        "refund_dispute",
        re.compile(
            r"(charged twice|double[- ]?charge|duplicate charge|refund)"
            r".*\b(ord_\d+|order\s*#?\d+)",
            re.IGNORECASE,
        ),
        RouteBranch.agent,
        TaskType.refund_dispute,
    ),
)

_ORD_ID = re.compile(r"\bord_\d+\b", re.IGNORECASE)


def match_rule(goal: str) -> Rule | None:
    for rule in RULES:
        if rule.rule_id == "policy_question" and _ORD_ID.search(goal):
            continue
        if rule.pattern.search(goal):
            return rule
    return None


class Router:
    def __init__(
        self,
        model_client: ModelClient,
        settings: Settings,
        sink: EventSink | None = None,
        *,
        semantic_router: SemanticRouter | None = None,
    ) -> None:
        self._model_client = model_client
        self._settings = settings
        self._sink = sink
        if settings.semantic_routing:
            self._semantic: SemanticRouter | None = semantic_router or SemanticRouter()
        else:
            self._semantic = None

    async def route(self, goal: str) -> Routed:
        started = time.perf_counter()
        matched = match_rule(goal)
        if matched is not None:
            route = Route(
                branch=matched.branch,
                task_type=matched.task_type,
                method="rule",
                confidence=1.0,
                rule_id=matched.rule_id,
            )
        else:
            decision = self._semantic.match(goal) if self._semantic is not None else None
            if decision is not None:
                route = Route(
                    branch=decision.branch,
                    task_type=decision.task_type,
                    method="semantic",
                    confidence=decision.confidence,
                    rule_id=f"prototype:{decision.prototype_id}",
                )
            else:
                route = await self._classify(goal)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if self._sink is not None:
            self._sink.emit(
                {
                    "event": "route_decided",
                    "branch": route.branch.value,
                    "task_type": route.task_type.value,
                    "method": route.method,
                    "rule_id": route.rule_id,
                    "confidence": route.confidence,
                    "latency_ms": latency_ms,
                }
            )
        return Routed(route=route, latency_ms=latency_ms)

    async def _classify(self, goal: str) -> Route:
        request = ModelRequest(
            model=self._settings.model_router or "scripted",
            prefix_messages=[Message(role="system", content=CLASSIFY_PROMPT)],
            dynamic_messages=[Message(role="user", content=goal)],
            tools=[],
            max_proposals=0,
            allow_tools=[],
        )
        try:
            response = await self._model_client.complete(request)
            payload = json.loads(response.batch.text or "")
            if not isinstance(payload, dict):
                raise ValueError("classify output is not an object")
            branch = RouteBranch(payload["branch"])
            task_type = TaskType(payload["task_type"])
            confidence = float(payload["confidence"])
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence out of range")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return Route(
                branch=RouteBranch.agent,
                task_type=TaskType.unspecified,
                method="fallback",
                confidence=0.0,
                rule_id=None,
            )
        if confidence < CONFIDENCE_THRESHOLD:
            return Route(
                branch=RouteBranch.agent,
                task_type=TaskType.unspecified,
                method="fallback",
                confidence=confidence,
                rule_id=None,
            )
        return Route(
            branch=branch,
            task_type=task_type,
            method="model",
            confidence=confidence,
            rule_id=None,
        )
