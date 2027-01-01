from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ras_contracts import RouteBranch, TaskType

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

DEFAULT_ROUTE_THRESHOLD = 0.32
DEFAULT_ROUTE_MIN_MARGIN = 0.02
DEFAULT_POLICY_VERSION = "v1"

# Only cache the outputs of read-only, side-effect-free request methods.
SAFE_CACHE_METHODS = frozenset({"direct_answer", "fixed_workflow"})


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic feature-hashing embedder using words and char n-grams."""

    def __init__(self, dim: int = 256, ngram_sizes: tuple[int, ...] = (3, 4, 5)) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._ngram_sizes = ngram_sizes

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN_RE.findall(text.lower()):
            self._add(vector, f"w:{token}", 1.0)
            padded = f"<{token}>"
            for n in self._ngram_sizes:
                for i in range(len(padded) - n + 1):
                    self._add(vector, f"c{n}:{padded[i : i + n]}", 0.5)
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * weight


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embedding dimensions differ")
    if not a:
        return 0.0
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass(frozen=True)
class SemanticRoutePrototype:
    prototype_id: str
    branch: RouteBranch
    task_type: TaskType
    examples: tuple[str, ...]


DEFAULT_PROTOTYPES: tuple[SemanticRoutePrototype, ...] = (
    SemanticRoutePrototype(
        "policy_question",
        RouteBranch.direct_answer,
        TaskType.policy_question,
        (
            "What is your refund policy?",
            "How long does a refund take?",
            "What are the rules for returning an item?",
        ),
    ),
    SemanticRoutePrototype(
        "order_status",
        RouteBranch.fixed_workflow,
        TaskType.order_status,
        (
            "Where is my order ord_4471?",
            "What is the status of my order?",
            "Can you track my order ord_1234?",
            "Where is my package?",
        ),
    ),
    SemanticRoutePrototype(
        "receipt_resend",
        RouteBranch.fixed_workflow,
        TaskType.receipt_resend,
        (
            "Please resend my receipt",
            "Can you send me the receipt again?",
            "I need another copy of my invoice",
            "Please send my receipt again",
        ),
    ),
    SemanticRoutePrototype(
        "cancel_before_ship",
        RouteBranch.fixed_workflow,
        TaskType.cancel_before_ship,
        (
            "Cancel my order ord_4471",
            "Please cancel my order before it ships",
            "I want to cancel my purchase",
        ),
    ),
    SemanticRoutePrototype(
        "refund_dispute",
        RouteBranch.agent,
        TaskType.refund_dispute,
        (
            "I was charged twice for order ord_4471",
            "I see a duplicate charge on my order ord_4471",
            "I want a refund for order ord_4471",
            "You charged my card twice for one order",
            "There is a duplicate charge on my order",
            "My card was billed twice for my purchase",
        ),
    ),
    SemanticRoutePrototype(
        "legal_or_abuse",
        RouteBranch.human,
        TaskType.legal_or_abuse,
        (
            "I am getting a lawyer about this double charge",
            "I will call the police",
            "I am contacting my attorney and the regulator",
        ),
    ),
)


@dataclass(frozen=True)
class SemanticRouteDecision:
    branch: RouteBranch
    task_type: TaskType
    confidence: float
    prototype_id: str
    margin: float


class SemanticRouter:
    def __init__(
        self,
        prototypes: Sequence[SemanticRoutePrototype] = DEFAULT_PROTOTYPES,
        embedder: Embedder | None = None,
        *,
        threshold: float = DEFAULT_ROUTE_THRESHOLD,
        min_margin: float = DEFAULT_ROUTE_MIN_MARGIN,
    ) -> None:
        if not prototypes:
            raise ValueError("at least one prototype is required")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if min_margin < 0.0:
            raise ValueError("min_margin must be non-negative")
        self._embedder = embedder or HashEmbedder()
        self.threshold = threshold
        self.min_margin = min_margin
        self._prototypes: list[tuple[SemanticRoutePrototype, tuple[float, ...]]] = []
        for prototype in prototypes:
            if not prototype.examples:
                raise ValueError(f"prototype {prototype.prototype_id} has no examples")
            self._prototypes.append((prototype, self._centroid(prototype.examples)))

    def match(
        self,
        goal: str,
        *,
        threshold: float | None = None,
        min_margin: float | None = None,
    ) -> SemanticRouteDecision | None:
        cutoff = self.threshold if threshold is None else threshold
        margin_cutoff = self.min_margin if min_margin is None else min_margin
        if not 0.0 <= cutoff <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if margin_cutoff < 0.0:
            raise ValueError("min_margin must be non-negative")
        goal_vector = self._embedder.embed(goal)
        if not any(goal_vector):
            return None
        scored = [
            (cosine_similarity(goal_vector, vector), prototype)
            for prototype, vector in self._prototypes
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - second_score
        if best_score < cutoff or margin < margin_cutoff:
            return None
        return SemanticRouteDecision(
            branch=best.branch,
            task_type=best.task_type,
            confidence=best_score,
            prototype_id=best.prototype_id,
            margin=margin,
        )

    def _centroid(self, examples: Sequence[str]) -> tuple[float, ...]:
        vectors = [self._embedder.embed(example) for example in examples]
        dim = len(vectors[0])
        if any(len(vector) != dim for vector in vectors):
            raise ValueError("embedder returned inconsistent dimensions")
        if dim == 0:
            raise ValueError("embedder returned an empty vector")
        centroid = [sum(vector[i] for vector in vectors) / len(vectors) for i in range(dim)]
        norm = math.sqrt(sum(value * value for value in centroid))
        if norm == 0.0:
            return tuple(centroid)
        return tuple(value / norm for value in centroid)


Scope = str | tuple[str | int, ...]


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    size: int


def _normalize_scope(scope: Scope) -> tuple[str, ...]:
    if isinstance(scope, str):
        parts: tuple[str, ...] = (scope,)
    else:
        parts = tuple(str(part) for part in scope)
    if not parts or any(part == "" for part in parts):
        raise ValueError("scope must contain at least one non-empty part")
    return parts


def _normalize_embedding(vector: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(value) for value in vector)


@dataclass
class _CacheEntry:
    goal: str
    embedding: tuple[float, ...]
    value: Any
    scope: tuple[str, ...]
    policy_version: str
    created_at: float


class SemanticCache:
    """Bounded LRU semantic cache. Cache only safe read-only outputs."""

    def __init__(
        self,
        *,
        max_entries: int = 128,
        ttl_seconds: float = 300.0,
        similarity_threshold: float = 0.85,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._embedder = embedder or HashEmbedder()
        self._clock = clock
        self._entries: OrderedDict[int, _CacheEntry] = OrderedDict()
        self._next_id = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(
        self,
        goal: str,
        scope: Scope,
        *,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Any | None:
        scope_key = _normalize_scope(scope)
        embedding = _normalize_embedding(self._embedder.embed(goal))
        now = self._clock()
        expired = [
            entry_id for entry_id, entry in self._entries.items() if self._expired(entry, now)
        ]
        for entry_id in expired:
            del self._entries[entry_id]
        best_id: int | None = None
        best_similarity = self.similarity_threshold
        for entry_id, entry in self._entries.items():
            if entry.scope != scope_key or entry.policy_version != policy_version:
                continue
            similarity = cosine_similarity(embedding, entry.embedding)
            if similarity >= best_similarity:
                best_similarity = similarity
                best_id = entry_id
        if best_id is None:
            self._misses += 1
            return None
        self._entries.move_to_end(best_id)
        self._hits += 1
        return self._entries[best_id].value

    def put(
        self,
        goal: str,
        scope: Scope,
        value: Any,
        *,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> None:
        scope_key = _normalize_scope(scope)
        embedding = _normalize_embedding(self._embedder.embed(goal))
        now = self._clock()
        for entry_id, entry in list(self._entries.items()):
            if self._expired(entry, now):
                del self._entries[entry_id]
        for entry_id, entry in self._entries.items():
            if entry.scope != scope_key or entry.policy_version != policy_version:
                continue
            if cosine_similarity(embedding, entry.embedding) >= self.similarity_threshold:
                entry.goal = goal
                entry.embedding = embedding
                entry.value = value
                entry.created_at = now
                self._entries.move_to_end(entry_id)
                return
        entry_id = self._next_id
        self._next_id += 1
        self._entries[entry_id] = _CacheEntry(
            goal=goal,
            embedding=embedding,
            value=value,
            scope=scope_key,
            policy_version=policy_version,
            created_at=now,
        )
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1

    def invalidate(
        self,
        *,
        scope: Scope | None = None,
        policy_version: str | None = None,
    ) -> int:
        scope_key = None if scope is None else _normalize_scope(scope)
        removed = 0
        for entry_id, entry in list(self._entries.items()):
            if scope_key is not None and entry.scope != scope_key:
                continue
            if policy_version is not None and entry.policy_version != policy_version:
                continue
            del self._entries[entry_id]
            removed += 1
        return removed

    def stats(self) -> CacheStats:
        now = self._clock()
        for entry_id, entry in list(self._entries.items()):
            if self._expired(entry, now):
                del self._entries[entry_id]
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            size=len(self._entries),
        )

    def _expired(self, entry: _CacheEntry, now: float) -> bool:
        return now - entry.created_at > self.ttl_seconds


class SQLiteSemanticCache:
    """SQLite-backed equivalent of SemanticCache for persistence across restarts."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_entries: int = 128,
        ttl_seconds: float = 300.0,
        similarity_threshold: float = 0.85,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._embedder = embedder or HashEmbedder()
        self._clock = clock
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._conn = sqlite3.connect(str(db_path))
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS semantic_cache_entries ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "goal TEXT NOT NULL, "
                "embedding TEXT NOT NULL, "
                "scope TEXT NOT NULL, "
                "policy_version TEXT NOT NULL, "
                "value_json TEXT NOT NULL, "
                "created_at REAL NOT NULL, "
                "last_access REAL NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_semantic_cache_scope "
                "ON semantic_cache_entries (scope, policy_version)"
            )

    def get(
        self,
        goal: str,
        scope: Scope,
        *,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> Any | None:
        scope_json = json.dumps(list(_normalize_scope(scope)))
        embedding = _normalize_embedding(self._embedder.embed(goal))
        now = self._clock()
        with self._conn:
            self._conn.execute(
                "DELETE FROM semantic_cache_entries WHERE created_at < ?",
                (now - self.ttl_seconds,),
            )
        rows = self._conn.execute(
            "SELECT id, embedding, value_json FROM semantic_cache_entries "
            "WHERE scope = ? AND policy_version = ?",
            (scope_json, policy_version),
        ).fetchall()
        best_id: int | None = None
        best_json: str | None = None
        best_similarity = self.similarity_threshold
        for row_id, embedding_json, value_json in rows:
            stored = _normalize_embedding(json.loads(embedding_json))
            similarity = cosine_similarity(embedding, stored)
            if similarity >= best_similarity:
                best_similarity = similarity
                best_id = row_id
                best_json = value_json
        if best_id is None or best_json is None:
            self._misses += 1
            return None
        with self._conn:
            self._conn.execute(
                "UPDATE semantic_cache_entries SET last_access = ? WHERE id = ?",
                (now, best_id),
            )
        self._hits += 1
        return json.loads(best_json)

    def put(
        self,
        goal: str,
        scope: Scope,
        value: Any,
        *,
        policy_version: str = DEFAULT_POLICY_VERSION,
    ) -> None:
        scope_json = json.dumps(list(_normalize_scope(scope)))
        embedding = _normalize_embedding(self._embedder.embed(goal))
        embedding_json = json.dumps(list(embedding))
        value_json = json.dumps(value)
        now = self._clock()
        with self._conn:
            self._conn.execute(
                "DELETE FROM semantic_cache_entries WHERE created_at < ?",
                (now - self.ttl_seconds,),
            )
            rows = self._conn.execute(
                "SELECT id, embedding FROM semantic_cache_entries "
                "WHERE scope = ? AND policy_version = ?",
                (scope_json, policy_version),
            ).fetchall()
            for row_id, stored_json in rows:
                stored = _normalize_embedding(json.loads(stored_json))
                if cosine_similarity(embedding, stored) >= self.similarity_threshold:
                    self._conn.execute(
                        "UPDATE semantic_cache_entries SET goal = ?, embedding = ?, "
                        "value_json = ?, created_at = ?, last_access = ? WHERE id = ?",
                        (goal, embedding_json, value_json, now, now, row_id),
                    )
                    return
            self._conn.execute(
                "INSERT INTO semantic_cache_entries "
                "(goal, embedding, scope, policy_version, value_json, created_at, last_access) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (goal, embedding_json, scope_json, policy_version, value_json, now, now),
            )
            count = self._conn.execute("SELECT COUNT(*) FROM semantic_cache_entries").fetchone()[0]
            overflow = int(count) - self.max_entries
            if overflow > 0:
                stale = self._conn.execute(
                    "SELECT id FROM semantic_cache_entries "
                    "ORDER BY last_access ASC, id ASC LIMIT ?",
                    (overflow,),
                ).fetchall()
                self._conn.executemany(
                    "DELETE FROM semantic_cache_entries WHERE id = ?",
                    stale,
                )
                self._evictions += overflow

    def invalidate(
        self,
        *,
        scope: Scope | None = None,
        policy_version: str | None = None,
    ) -> int:
        clauses: list[str] = []
        params: list[object] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(json.dumps(list(_normalize_scope(scope))))
        if policy_version is not None:
            clauses.append("policy_version = ?")
            params.append(policy_version)
        sql = "DELETE FROM semantic_cache_entries"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._conn:
            cursor = self._conn.execute(sql, params)
        return cursor.rowcount

    def stats(self) -> CacheStats:
        now = self._clock()
        with self._conn:
            self._conn.execute(
                "DELETE FROM semantic_cache_entries WHERE created_at < ?",
                (now - self.ttl_seconds,),
            )
        size = int(self._conn.execute("SELECT COUNT(*) FROM semantic_cache_entries").fetchone()[0])
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            size=size,
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteSemanticCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
