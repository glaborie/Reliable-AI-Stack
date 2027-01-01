from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path

import pytest
from ras_contracts import RouteBranch, TaskType
from ras_runtime.semantic import (
    DEFAULT_POLICY_VERSION,
    DEFAULT_ROUTE_THRESHOLD,
    SAFE_CACHE_METHODS,
    HashEmbedder,
    SemanticCache,
    SemanticRoutePrototype,
    SemanticRouter,
    SQLiteSemanticCache,
    cosine_similarity,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class KeywordEmbedder:
    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "refund" in lowered:
            return [1.0, 0.0, 0.0]
        if "cancel" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def test_hash_embedder_is_deterministic_and_normalized() -> None:
    first = HashEmbedder().embed("Please resend my receipt")
    second = HashEmbedder().embed("Please resend my receipt")
    other = HashEmbedder().embed("Cancel my order ord_4471")

    assert first == second
    assert first != other
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0)
    assert any(value < 0.0 for value in HashEmbedder(dim=4).embed("receipt receipt"))


def test_hash_embedder_empty_text_is_zero_vector() -> None:
    embedder = HashEmbedder(dim=16)
    vector = embedder.embed("   !!!   ")
    assert vector == [0.0] * 16


def test_hash_embedder_rejects_invalid_dimension() -> None:
    with pytest.raises(ValueError):
        HashEmbedder(dim=0)


def test_cosine_similarity_handles_edges() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([], []) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 0.0])


@pytest.mark.parametrize(
    ("goal", "branch", "task_type"),
    [
        ("What is your refund policy?", RouteBranch.direct_answer, TaskType.policy_question),
        ("Track order ord_9999", RouteBranch.fixed_workflow, TaskType.order_status),
        ("Resend receipt for ord_4471", RouteBranch.fixed_workflow, TaskType.receipt_resend),
        ("Cancel order ord_4471", RouteBranch.fixed_workflow, TaskType.cancel_before_ship),
        (
            "I have a duplicate charge on order 4471",
            RouteBranch.agent,
            TaskType.refund_dispute,
        ),
        ("I will contact the police", RouteBranch.human, TaskType.legal_or_abuse),
    ],
)
def test_router_matches_representative_goals(
    goal: str,
    branch: RouteBranch,
    task_type: TaskType,
) -> None:
    decision = SemanticRouter().match(goal)

    assert decision is not None
    assert decision.branch == branch
    assert decision.task_type == task_type
    assert decision.confidence >= DEFAULT_ROUTE_THRESHOLD
    assert decision.margin > 0.0
    assert decision.prototype_id


@pytest.mark.parametrize(
    ("goal", "branch", "task_type"),
    [
        (
            "My receipt never arrived, please send it again",
            RouteBranch.fixed_workflow,
            TaskType.receipt_resend,
        ),
        (
            "I want to cancel the order I just placed",
            RouteBranch.fixed_workflow,
            TaskType.cancel_before_ship,
        ),
        (
            "You charged my card two times for my order",
            RouteBranch.agent,
            TaskType.refund_dispute,
        ),
        (
            "I am going to sue you and call my lawyer",
            RouteBranch.human,
            TaskType.legal_or_abuse,
        ),
        (
            "Can you tell me where my package is?",
            RouteBranch.fixed_workflow,
            TaskType.order_status,
        ),
        (
            "How long do refunds usually take?",
            RouteBranch.direct_answer,
            TaskType.policy_question,
        ),
    ],
)
def test_router_matches_paraphrases(
    goal: str,
    branch: RouteBranch,
    task_type: TaskType,
) -> None:
    decision = SemanticRouter().match(goal)

    assert decision is not None
    assert decision.branch == branch
    assert decision.task_type == task_type


@pytest.mark.parametrize(
    "goal",
    [
        "Tell me a joke",
        "What is the weather in Paris tomorrow?",
        "How do I reset my password?",
        "Hello",
        "",
        "   ???   ",
    ],
)
def test_router_rejects_unrelated_goals(goal: str) -> None:
    assert SemanticRouter().match(goal) is None


def test_router_threshold_override() -> None:
    router = SemanticRouter()
    assert router.match("What is your refund policy?", threshold=0.99) is None
    decision = router.match("What is your refund policy?", threshold=0.1)
    assert decision is not None
    assert decision.task_type == TaskType.policy_question

    with pytest.raises(ValueError):
        router.match("anything", threshold=1.5)
    with pytest.raises(ValueError):
        router.match("anything", min_margin=-0.1)


def test_router_rejects_ambiguous_prototypes_via_margin() -> None:
    prototypes = (
        SemanticRoutePrototype(
            "policy",
            RouteBranch.direct_answer,
            TaskType.policy_question,
            ("cancel my order",),
        ),
        SemanticRoutePrototype(
            "cancel",
            RouteBranch.fixed_workflow,
            TaskType.cancel_before_ship,
            ("cancel my order",),
        ),
    )
    router = SemanticRouter(prototypes)
    assert router.match("cancel my order") is None
    decision = router.match("cancel my order", min_margin=0.0)
    assert decision is not None
    assert decision.confidence == pytest.approx(1.0)
    assert decision.margin == pytest.approx(0.0)


def test_router_accepts_pluggable_sync_embedder() -> None:
    prototypes = (
        SemanticRoutePrototype(
            "policy",
            RouteBranch.direct_answer,
            TaskType.policy_question,
            ("refund rules",),
        ),
        SemanticRoutePrototype(
            "cancel",
            RouteBranch.fixed_workflow,
            TaskType.cancel_before_ship,
            ("cancel request",),
        ),
    )
    router = SemanticRouter(prototypes, KeywordEmbedder(), threshold=0.9)
    decision = router.match("refund please")

    assert decision is not None
    assert decision.task_type == TaskType.policy_question
    assert decision.confidence == pytest.approx(1.0)
    assert router.match("unknown topic") is None


def test_router_validates_configuration() -> None:
    with pytest.raises(ValueError):
        SemanticRouter(())
    with pytest.raises(ValueError):
        SemanticRouter(
            (
                SemanticRoutePrototype(
                    "empty",
                    RouteBranch.agent,
                    TaskType.unspecified,
                    (),
                ),
            )
        )
    with pytest.raises(ValueError):
        SemanticRouter(threshold=1.5)
    with pytest.raises(ValueError):
        SemanticRouter(min_margin=-0.1)


def test_route_decision_is_frozen() -> None:
    decision = SemanticRouter().match("I will call the police")
    assert decision is not None
    with pytest.raises(AttributeError):
        decision.confidence = 0.0  # type: ignore[misc]


def test_safe_cache_methods_only_read_only() -> None:
    assert SAFE_CACHE_METHODS == frozenset({"direct_answer", "fixed_workflow"})


def test_cache_hit_requires_similarity_and_scope() -> None:
    cache = SemanticCache(similarity_threshold=0.85, clock=FakeClock())
    scope = ("actor-1", "tenant-a")
    cache.put("what is your refund policy", scope, "30 days")

    assert cache.get("what is your refund policy", scope) == "30 days"
    assert cache.get("cancel my order ord_4471", scope) is None
    assert cache.get("what is your refund policy", ("actor-2", "tenant-a")) is None
    assert cache.get("what is your refund policy", ("actor-1", "tenant-b")) is None

    stats = cache.stats()
    assert stats.hits == 1
    assert stats.misses == 3
    assert stats.size == 1


def test_cache_semantic_paraphrase_hit() -> None:
    cache = SemanticCache(similarity_threshold=0.4, clock=FakeClock())
    cache.put("resend my receipt", "actor-1", "receipt-code")

    assert cache.get("can you send me the receipt again", "actor-1") == "receipt-code"
    assert cache.get("unrelated request about weather", "actor-1") is None


def test_cache_scope_string_and_tuple_are_equivalent() -> None:
    cache = SemanticCache(similarity_threshold=0.85, clock=FakeClock())
    cache.put("what is your refund policy", "actor-1", "30 days")

    assert cache.get("what is your refund policy", ("actor-1",)) == "30 days"
    assert cache.invalidate(scope="actor-1") == 1
    assert cache.get("what is your refund policy", "actor-1") is None


def test_cache_scope_validation() -> None:
    cache = SemanticCache(similarity_threshold=0.85, clock=FakeClock())
    with pytest.raises(ValueError):
        cache.put("goal", (), "value")
    with pytest.raises(ValueError):
        cache.get("goal", "")
    with pytest.raises(ValueError):
        cache.invalidate(scope=("", "actor"))


def test_cache_ttl_expiry() -> None:
    clock = FakeClock()
    cache = SemanticCache(ttl_seconds=60.0, similarity_threshold=0.85, clock=clock)
    cache.put("what is your refund policy", "actor-1", "30 days")

    clock.advance(60.0)
    assert cache.get("what is your refund policy", "actor-1") == "30 days"
    clock.advance(0.1)
    assert cache.get("what is your refund policy", "actor-1") is None
    assert cache.stats().size == 0


def test_cache_eviction_bound_and_lru_order() -> None:
    clock = FakeClock()
    cache = SemanticCache(
        max_entries=2,
        similarity_threshold=0.85,
        clock=clock,
    )
    cache.put("resend my receipt", "actor-1", "a")
    clock.advance(1.0)
    cache.put("cancel my order", "actor-1", "b")
    clock.advance(1.0)
    assert cache.get("resend my receipt", "actor-1") == "a"
    clock.advance(1.0)
    cache.put("what is your refund policy", "actor-1", "c")

    stats = cache.stats()
    assert stats.size == 2
    assert stats.evictions == 1
    assert cache.get("resend my receipt", "actor-1") == "a"
    assert cache.get("cancel my order", "actor-1") is None
    assert cache.get("what is your refund policy", "actor-1") == "c"


def test_cache_put_refreshes_similar_entry() -> None:
    clock = FakeClock()
    cache = SemanticCache(similarity_threshold=0.85, clock=clock)
    cache.put("what is your refund policy", "actor-1", "old")
    clock.advance(10.0)
    cache.put("what is your refund policy", "actor-1", "new")

    assert cache.stats().size == 1
    assert cache.get("what is your refund policy", "actor-1") == "new"


def test_cache_policy_version_invalidation() -> None:
    cache = SemanticCache(similarity_threshold=0.85, clock=FakeClock())
    cache.put("what is your refund policy", "actor-1", "v1", policy_version="v1")
    cache.put("cancel my order", "actor-1", "v2", policy_version="v2")
    cache.put("where is my order", "actor-2", "v1", policy_version="v1")

    assert cache.get("what is your refund policy", "actor-1", policy_version="v1") == "v1"
    assert cache.get("what is your refund policy", "actor-1", policy_version="v2") is None
    assert cache.invalidate(scope="actor-1", policy_version="v1") == 1
    assert cache.stats().size == 2
    assert cache.invalidate(policy_version="v1") == 1
    assert cache.stats().size == 1
    assert cache.invalidate() == 1
    assert cache.stats().size == 0


def test_cache_stats_counters() -> None:
    cache = SemanticCache(max_entries=1, similarity_threshold=0.85, clock=FakeClock())
    cache.put("resend my receipt", "actor-1", "a")
    assert cache.get("resend my receipt", "actor-1") == "a"
    assert cache.get("cancel my order", "actor-1") is None
    cache.put("cancel my order", "actor-1", "b")

    stats = cache.stats()
    assert stats == type(stats)(
        hits=1,
        misses=1,
        evictions=1,
        size=1,
    )


def test_cache_validates_constructor() -> None:
    with pytest.raises(ValueError):
        SemanticCache(max_entries=0)
    with pytest.raises(ValueError):
        SemanticCache(ttl_seconds=0.0)
    with pytest.raises(ValueError):
        SemanticCache(similarity_threshold=0.0)
    with pytest.raises(ValueError):
        SemanticCache(similarity_threshold=1.1)


def test_sqlite_cache_persists_across_reopen(tmp_path: Path) -> None:
    db = tmp_path / "semantic.db"
    clock = FakeClock()
    scope = ("actor-1", "tenant-a")
    with SQLiteSemanticCache(db, similarity_threshold=0.85, clock=clock) as cache:
        cache.put("what is your refund policy", scope, {"answer": "30 days"})
        assert cache.stats().size == 1

    with SQLiteSemanticCache(db, similarity_threshold=0.85, clock=clock) as reopened:
        assert reopened.get("what is your refund policy", scope) == {"answer": "30 days"}
        assert reopened.get("what is your refund policy", ("actor-2", "tenant-a")) is None
        assert reopened.get("what is your refund policy", scope, policy_version="v2") is None
        assert reopened.get("cancel my order ord_4471", scope) is None
        stats = reopened.stats()
        assert stats.hits == 1
        assert stats.misses == 3
        assert stats.size == 1


def test_sqlite_cache_ttl_and_invalidation(tmp_path: Path) -> None:
    db = tmp_path / "semantic.db"
    clock = FakeClock()
    with SQLiteSemanticCache(db, ttl_seconds=60.0, clock=clock) as cache:
        cache.put("resend my receipt", "actor-1", "a", policy_version="v1")
        cache.put("cancel my order", "actor-1", "b", policy_version="v1")
        clock.advance(30.0)
        cache.put("where is my order", "actor-2", "c", policy_version="v2")

        clock.advance(30.0)
        assert cache.get("resend my receipt", "actor-1", policy_version="v1") == "a"
        clock.advance(0.1)
        assert cache.get("resend my receipt", "actor-1", policy_version="v1") is None
        assert cache.get("cancel my order", "actor-1", policy_version="v1") is None
        assert cache.stats().size == 1

        cache.put("resend my receipt", "actor-1", "a2")
        assert cache.invalidate(scope="actor-1", policy_version="v1") == 1
        assert cache.invalidate(policy_version="v2") == 1
        assert cache.stats().size == 0


def test_sqlite_cache_eviction_bound_and_lru(tmp_path: Path) -> None:
    db = tmp_path / "semantic.db"
    clock = FakeClock()
    with SQLiteSemanticCache(db, max_entries=2, similarity_threshold=0.85, clock=clock) as cache:
        cache.put("resend my receipt", "actor-1", "a")
        clock.advance(1.0)
        cache.put("cancel my order", "actor-1", "b")
        clock.advance(1.0)
        assert cache.get("resend my receipt", "actor-1") == "a"
        clock.advance(1.0)
        cache.put("what is your refund policy", "actor-1", "c")

        stats = cache.stats()
        assert stats.size == 2
        assert stats.evictions == 1
        assert cache.get("resend my receipt", "actor-1") == "a"
        assert cache.get("cancel my order", "actor-1") is None
        assert cache.get("what is your refund policy", "actor-1") == "c"


def test_sqlite_cache_scope_and_constructor_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SQLiteSemanticCache(tmp_path / "semantic.db", max_entries=0)
    with SQLiteSemanticCache(tmp_path / "semantic.db") as cache:
        with pytest.raises(ValueError):
            cache.put("goal", (), "value")
        with pytest.raises(ValueError):
            cache.get("goal", "")


def test_default_policy_version_is_stable() -> None:
    cache = SemanticCache(similarity_threshold=0.85, clock=FakeClock())
    cache.put("what is your refund policy", "actor-1", "answer")
    assert cache.get("what is your refund policy", "actor-1", policy_version=DEFAULT_POLICY_VERSION)

def test_sqlite_cache_default_clock_uses_wall_time(tmp_path: Path) -> None:
    db = tmp_path / "semantic.db"
    scope = ("actor-1", "tenant-a")
    with SQLiteSemanticCache(db, ttl_seconds=60.0) as cache:
        cache.put("what is your refund policy", scope, "30 days")

    with sqlite3.connect(db) as connection:
        created_at = connection.execute(
            "SELECT created_at FROM semantic_cache_entries"
        ).fetchone()[0]
        assert abs(created_at - time.time()) < 60.0
        connection.execute(
            "UPDATE semantic_cache_entries SET created_at = ?",
            (time.time() - 61.0,),
        )

    with SQLiteSemanticCache(db, ttl_seconds=60.0) as reopened:
        assert reopened.get("what is your refund policy", scope) is None
        assert reopened.stats().size == 0

