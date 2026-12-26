"""Durable SQLite checkpointer supporting thread history, state diffs, and time-travel replay."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from atlasgraph.models import CheckpointRecord, ResearchState, utc_now_iso


class SQLiteCheckpointer:
    """WAL-backed SQLite checkpoint store for stateful agent execution."""

    def __init__(self, db_path: str | Path = "atlasgraph_checkpoints.db") -> None:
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
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    step INTEGER NOT NULL,
                    node TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_thread_step ON checkpoints(thread_id, step);"
            )

    def save(
        self,
        state: ResearchState,
        *,
        node: str,
        parent_checkpoint_id: str | None = None,
    ) -> CheckpointRecord:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(step), 0) AS max_step FROM checkpoints WHERE thread_id = ?",
            (state.thread_id,),
        ).fetchone()
        next_step = int(row["max_step"]) + 1
        cp_id = f"cp_{uuid4().hex[:12]}"
        created_at = utc_now_iso()
        state.updated_at = created_at
        state_json = state.model_dump_json()

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO checkpoints
                    (checkpoint_id, thread_id, parent_checkpoint_id, step, node, status, state_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cp_id,
                    state.thread_id,
                    parent_checkpoint_id,
                    next_step,
                    node,
                    state.status.value,
                    state_json,
                    created_at,
                ),
            )

        return CheckpointRecord(
            checkpoint_id=cp_id,
            thread_id=state.thread_id,
            parent_checkpoint_id=parent_checkpoint_id,
            step=next_step,
            node=node,
            status=state.status.value,
            state_json=state_json,
            created_at=created_at,
        )

    def load(self, checkpoint_id: str) -> tuple[CheckpointRecord, ResearchState]:
        row = self._conn.execute(
            "SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found.")
        record = CheckpointRecord(**dict(row))
        state = ResearchState.model_validate_json(record.state_json)
        return record, state

    def load_latest(self, thread_id: str) -> tuple[CheckpointRecord, ResearchState]:
        row = self._conn.execute(
            """
            SELECT * FROM checkpoints
            WHERE thread_id = ?
            ORDER BY step DESC
            LIMIT 1
            """,
            (thread_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No checkpoints found for thread '{thread_id}'.")
        record = CheckpointRecord(**dict(row))
        state = ResearchState.model_validate_json(record.state_json)
        return record, state

    def list_history(self, thread_id: str) -> list[CheckpointRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM checkpoints
            WHERE thread_id = ?
            ORDER BY step ASC
            """,
            (thread_id,),
        ).fetchall()
        return [CheckpointRecord(**dict(r)) for r in rows]

    def list_threads(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT thread_id, COUNT(*) AS steps, MAX(created_at) AS last_updated
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY last_updated DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def diff(self, checkpoint_id_a: str, checkpoint_id_b: str) -> dict[str, Any]:
        rec_a, _ = self.load(checkpoint_id_a)
        rec_b, _ = self.load(checkpoint_id_b)
        dict_a = json.loads(rec_a.state_json)
        dict_b = json.loads(rec_b.state_json)
        changes: dict[str, dict[str, Any]] = {}
        all_keys = sorted(set(dict_a.keys()) | set(dict_b.keys()))
        for key in all_keys:
            if dict_a.get(key) != dict_b.get(key):
                if key in ("evidence", "events", "citations"):
                    changes[key] = {
                        "before_count": len(dict_a.get(key) or []),
                        "after_count": len(dict_b.get(key) or []),
                    }
                else:
                    changes[key] = {"before": dict_a.get(key), "after": dict_b.get(key)}
        return {
            "from_checkpoint": checkpoint_id_a,
            "to_checkpoint": checkpoint_id_b,
            "from_step": rec_a.step,
            "to_step": rec_b.step,
            "changed_fields": changes,
        }

    def close(self) -> None:
        self._conn.close()
