"""SQLite-backed asynchronous disk cache with TTL and Windows-safe connection lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import time
from pathlib import Path


class DiskCache:
    """Persistent SQLite cache keyed by SHA-256 of namespace and normalized key."""

    def __init__(self, db_path: Path, default_ttl_s: int = 86_400) -> None:
        self.db_path = Path(db_path)
        self.default_ttl_s = default_ttl_s
        self._lock = asyncio.Lock()
        self._init_db_sync()

    @staticmethod
    def _derive_key(namespace: str, key: str) -> str:
        """Return deterministic SHA-256 cache key from namespace and normalized key."""
        normalized_key = key.strip()
        raw = f"{namespace}:{normalized_key}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _connect(self) -> sqlite3.Connection:
        """Open a short-lived SQLite connection configured with WAL mode."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db_sync(self) -> None:
        """Create cache schema if missing and close the connection immediately."""
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _get_sync(self, namespace: str, key: str) -> str | None:
        cache_key = self._derive_key(namespace, key)
        now = time.time()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            payload_json, expires_at = row
            if float(expires_at) <= now:
                conn.execute(
                    "DELETE FROM cache_entries WHERE cache_key = ?", (cache_key,)
                )
                conn.commit()
                return None
            conn.execute(
                "UPDATE cache_entries SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (cache_key,),
            )
            conn.commit()
            return str(payload_json)
        finally:
            conn.close()

    async def get(self, namespace: str, key: str) -> str | None:
        """Fetch cached JSON payload or return None if missing/expired."""
        async with self._lock:
            return await asyncio.to_thread(self._get_sync, namespace, key)

    def _set_sync(
        self, namespace: str, key: str, payload_json: str, ttl_s: int | None
    ) -> None:
        cache_key = self._derive_key(namespace, key)
        ttl = self.default_ttl_s if ttl_s is None else ttl_s
        now = time.time()
        expires_at = now + ttl
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO cache_entries (
                    cache_key, namespace, payload_json, created_at, expires_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    namespace = excluded.namespace,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at,
                    hit_count = 0
                """,
                (cache_key, namespace, payload_json, now, expires_at),
            )
            conn.commit()
        finally:
            conn.close()

    async def set(
        self, namespace: str, key: str, payload_json: str, ttl_s: int | None = None
    ) -> None:
        """Upsert a JSON payload into the disk cache."""
        async with self._lock:
            await asyncio.to_thread(self._set_sync, namespace, key, payload_json, ttl_s)

    def _stats_sync(self) -> dict[str, int]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hit_count), 0) FROM cache_entries"
            ).fetchone()
            entries = int(row[0]) if row else 0
            total_hits = int(row[1]) if row else 0
            return {"entries": entries, "total_hits": total_hits}
        finally:
            conn.close()

    async def stats(self) -> dict[str, int]:
        """Return entry count and cumulative hit count."""
        async with self._lock:
            return await asyncio.to_thread(self._stats_sync)

    def _clear_sync(self) -> None:
        conn = self._connect()
        try:
            conn.execute("DELETE FROM cache_entries")
            conn.commit()
        finally:
            conn.close()

    async def clear(self) -> None:
        """Delete all entries from the cache."""
        async with self._lock:
            await asyncio.to_thread(self._clear_sync)
