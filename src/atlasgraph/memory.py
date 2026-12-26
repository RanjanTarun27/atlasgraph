"""SQLite hybrid episodic & semantic memory store with lightweight hashing embeddings and TTL."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

_WORD_RE = re.compile(r"[a-z0-9_]+")
_DIM = 128


def embed_text(text: str, dim: int = _DIM) -> list[float]:
    """Deterministic feature-hashing embedding vector (zero external dependencies)."""
    vec = [0.0] * dim
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


class SemanticMemoryStore:
    """Persistent long-term agent memory with provenance tracking and TTL expiration."""

    def __init__(self, db_path: str | Path = "atlasgraph_memory.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_thread_id TEXT,
                    embedding_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_ns ON memories(namespace);"
            )

    def store(
        self,
        content: str,
        *,
        namespace: str = "research",
        source_thread_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = 86_400 * 30,
    ) -> str:
        memory_id = f"mem_{uuid4().hex[:12]}"
        now = time.time()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        vec = embed_text(content)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO memories
                    (memory_id, namespace, content, source_thread_id, embedding_json, metadata_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    namespace,
                    content,
                    source_thread_id,
                    json.dumps(vec),
                    json.dumps(metadata or {}),
                    now,
                    expires_at,
                ),
            )
        return memory_id

    def search(
        self,
        query: str,
        *,
        namespace: str = "research",
        top_k: int = 3,
        min_score: float = 0.15,
    ) -> list[dict[str, Any]]:
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE namespace = ? AND (expires_at IS NULL OR expires_at > ?)
            """,
            (namespace, now),
        ).fetchall()
        q_vec = embed_text(query)
        scored: list[dict[str, Any]] = []
        for r in rows:
            vec = json.loads(r["embedding_json"])
            score = cosine_similarity(q_vec, vec)
            if score >= min_score:
                scored.append(
                    {
                        "memory_id": r["memory_id"],
                        "content": r["content"],
                        "source_thread_id": r["source_thread_id"],
                        "score": round(score, 4),
                        "metadata": json.loads(r["metadata_json"]),
                    }
                )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def purge_expired(self) -> int:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (time.time(),),
            )
        return cur.rowcount

    def count(self, namespace: str | None = None) -> int:
        if namespace:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE namespace = ?", (namespace,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()
        return int(row["c"])

    def close(self) -> None:
        self._conn.close()
