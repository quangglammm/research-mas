"""SQLite + FTS5 cross-run knowledge store with Windows-safe connection lifecycle."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from pathlib import Path

from research_mas.schemas import KnowledgeEntry

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _sanitize_fts_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 OR-joined quoted token query."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


def _row_to_entry(row: sqlite3.Row) -> KnowledgeEntry:
    """Convert a SQLite row into a KnowledgeEntry model."""
    return KnowledgeEntry(
        entry_id=str(row["entry_id"]),
        run_id=str(row["run_id"]),
        query=str(row["query"]),
        claim=str(row["claim"]),
        evidence=str(row["evidence"]),
        source_url=str(row["source_url"]),
        source_title=str(row["source_title"]),
        confidence=float(row["confidence"]),
        created_at=str(row["created_at"]),
    )


class KnowledgeStore:
    """Async SQLite + FTS5 store for verified cross-run research findings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = asyncio.Lock()

    def _open_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            return conn
        except Exception:
            conn.close()
            raise

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_entries (
                entry_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                query TEXT NOT NULL,
                claim TEXT NOT NULL,
                evidence TEXT NOT NULL,
                source_url TEXT NOT NULL,
                source_title TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_claim_url
            ON knowledge_entries (claim, source_url)
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                entry_id UNINDEXED,
                query,
                claim,
                evidence,
                source_title
            )
            """
        )

    def _initialize_sync(self) -> None:
        conn = self._open_connection()
        try:
            with conn:
                self._ensure_schema(conn)
        finally:
            conn.close()

    def _add_entries_sync(self, entries: list[KnowledgeEntry]) -> int:
        conn = self._open_connection()
        try:
            with conn:
                self._ensure_schema(conn)
                inserted = 0
                seen_pairs: set[tuple[str, str]] = set()
                seen_ids: set[str] = set()

                for entry in entries:
                    dedup_key = (entry.claim, entry.source_url)
                    if dedup_key in seen_pairs or entry.entry_id in seen_ids:
                        continue

                    existing_pair = conn.execute(
                        "SELECT 1 FROM knowledge_entries WHERE claim = ? AND source_url = ? LIMIT 1",
                        dedup_key,
                    ).fetchone()
                    if existing_pair is not None:
                        seen_pairs.add(dedup_key)
                        continue

                    existing_id = conn.execute(
                        "SELECT 1 FROM knowledge_entries WHERE entry_id = ? LIMIT 1",
                        (entry.entry_id,),
                    ).fetchone()
                    if existing_id is not None:
                        seen_ids.add(entry.entry_id)
                        continue

                    conn.execute(
                        """
                        INSERT INTO knowledge_entries (
                            entry_id,
                            run_id,
                            query,
                            claim,
                            evidence,
                            source_url,
                            source_title,
                            confidence,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry.entry_id,
                            entry.run_id,
                            entry.query,
                            entry.claim,
                            entry.evidence,
                            entry.source_url,
                            entry.source_title,
                            entry.confidence,
                            entry.created_at,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO knowledge_fts (
                            entry_id,
                            query,
                            claim,
                            evidence,
                            source_title
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            entry.entry_id,
                            entry.query,
                            entry.claim,
                            entry.evidence,
                            entry.source_title,
                        ),
                    )
                    seen_pairs.add(dedup_key)
                    seen_ids.add(entry.entry_id)
                    inserted += 1

                return inserted
        finally:
            conn.close()

    def _search_sync(self, fts_query: str, limit: int) -> list[KnowledgeEntry]:
        conn = self._open_connection()
        try:
            with conn:
                self._ensure_schema(conn)
                candidate_limit = max(limit * 4, 20)
                rows = conn.execute(
                    """
                    SELECT
                        knowledge_entries.entry_id,
                        knowledge_entries.run_id,
                        knowledge_entries.query,
                        knowledge_entries.claim,
                        knowledge_entries.evidence,
                        knowledge_entries.source_url,
                        knowledge_entries.source_title,
                        knowledge_entries.confidence,
                        knowledge_entries.created_at,
                        bm25(knowledge_fts) AS bm25_score
                    FROM knowledge_fts
                    JOIN knowledge_entries
                        ON knowledge_entries.entry_id = knowledge_fts.entry_id
                    WHERE knowledge_fts MATCH ?
                    ORDER BY bm25(knowledge_fts) ASC
                    LIMIT ?
                    """,
                    (fts_query, candidate_limit),
                ).fetchall()
        finally:
            conn.close()

        ranked = sorted(
            rows,
            key=lambda row: (
                -float(row["bm25_score"]) + 0.5 * float(row["confidence"]),
                str(row["created_at"]),
            ),
            reverse=True,
        )
        return [_row_to_entry(row) for row in ranked[:limit]]

    def _count_sync(self) -> int:
        conn = self._open_connection()
        try:
            with conn:
                self._ensure_schema(conn)
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_entries"
                ).fetchone()
                return int(row["cnt"]) if row is not None else 0
        finally:
            conn.close()

    def _list_recent_sync(self, limit: int) -> list[KnowledgeEntry]:
        conn = self._open_connection()
        try:
            with conn:
                self._ensure_schema(conn)
                rows = conn.execute(
                    """
                    SELECT
                        entry_id,
                        run_id,
                        query,
                        claim,
                        evidence,
                        source_url,
                        source_title,
                        confidence,
                        created_at
                    FROM knowledge_entries
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        finally:
            conn.close()
        return [_row_to_entry(row) for row in rows]

    async def initialize(self) -> None:
        """Create knowledge_entries and knowledge_fts tables if absent."""
        async with self._lock:
            await asyncio.to_thread(self._initialize_sync)

    async def add_entries(self, entries: list[KnowledgeEntry]) -> int:
        """Insert deduplicated KnowledgeEntry rows and return count inserted."""
        if not entries:
            return 0
        async with self._lock:
            return await asyncio.to_thread(self._add_entries_sync, entries)

    async def search(self, query: str, limit: int = 5) -> list[KnowledgeEntry]:
        """Search entries with safe FTS5 tokenization ranked by BM25 and confidence."""
        if limit <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []
        async with self._lock:
            return await asyncio.to_thread(self._search_sync, fts_query, limit)

    async def count(self) -> int:
        """Return total number of stored knowledge entries."""
        async with self._lock:
            return await asyncio.to_thread(self._count_sync)

    async def list_recent(self, limit: int = 20) -> list[KnowledgeEntry]:
        """Return the most recently created knowledge entries."""
        if limit <= 0:
            return []
        async with self._lock:
            return await asyncio.to_thread(self._list_recent_sync, limit)
