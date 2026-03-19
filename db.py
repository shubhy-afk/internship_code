"""
Database Persistence Layer — SQLite-backed storage for cache entries.

Stores query-response pairs with their embedding vectors so the cache
survives across process restarts.  Uses Python's built-in sqlite3 module
(no extra dependencies).

The database file defaults to ``cache.db`` in the project directory.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

_DEFAULT_DB_PATH = Path(__file__).parent / "cache.db"


class CacheDB:
    """Simple SQLite wrapper for persisting cache entries."""

    def __init__(self, db_path: Optional[str | Path] = None):
        self.db_path = str(db_path or _DEFAULT_DB_PATH)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")  # faster writes
        self._create_table()

    # ── Schema ────────────────────────────────────────────────────────

    def _create_table(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS cache_entries (
                domain        TEXT    NOT NULL,
                query         TEXT    NOT NULL,
                response      TEXT    NOT NULL,
                vector        BLOB    NOT NULL,
                timestamp     REAL    NOT NULL,
                access_count  INTEGER DEFAULT 0,
                PRIMARY KEY (domain, query)
            )
        """)
        self._conn.commit()

    # ── Write ─────────────────────────────────────────────────────────

    def save_entry(
        self,
        domain: str,
        query: str,
        response: str,
        vector: np.ndarray,
        timestamp: float,
        access_count: int = 0,
    ):
        """Insert or update a single cache entry."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO cache_entries
                (domain, query, response, vector, timestamp, access_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (domain, query, response, vector.tobytes(), timestamp, access_count),
        )
        self._conn.commit()

    def save_many(
        self,
        domain: str,
        entries: list[dict],
    ):
        """Bulk-insert a list of entry dicts (keys: query, response, vector, timestamp, access_count)."""
        rows = [
            (
                domain,
                e["query"],
                e["response"],
                e["vector"].tobytes(),
                e["timestamp"],
                e.get("access_count", 0),
            )
            for e in entries
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO cache_entries
                (domain, query, response, vector, timestamp, access_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    # ── Read ──────────────────────────────────────────────────────────

    def load_all(self, domain: str) -> list[dict]:
        """Load every cached entry for *domain*.

        Returns a list of dicts with keys:
            query, response, vector (np.ndarray float32), timestamp, access_count
        """
        cursor = self._conn.execute(
            "SELECT query, response, vector, timestamp, access_count "
            "FROM cache_entries WHERE domain = ? ORDER BY timestamp",
            (domain,),
        )
        results = []
        for query, response, vec_blob, timestamp, access_count in cursor:
            vector = np.frombuffer(vec_blob, dtype=np.float32).copy()
            results.append({
                "query": query,
                "response": response,
                "vector": vector,
                "timestamp": timestamp,
                "access_count": access_count,
            })
        return results

    def entry_count(self, domain: Optional[str] = None) -> int:
        """Return the number of stored entries (optionally filtered by domain)."""
        if domain:
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM cache_entries WHERE domain = ?", (domain,),
            )
        else:
            cur = self._conn.execute("SELECT COUNT(*) FROM cache_entries")
        return cur.fetchone()[0]

    # ── Delete ────────────────────────────────────────────────────────

    def delete_entry(self, domain: str, query: str):
        """Remove a single entry."""
        self._conn.execute(
            "DELETE FROM cache_entries WHERE domain = ? AND query = ?",
            (domain, query),
        )
        self._conn.commit()

    def clear(self, domain: str):
        """Remove all entries for a domain."""
        self._conn.execute(
            "DELETE FROM cache_entries WHERE domain = ?", (domain,),
        )
        self._conn.commit()

    def clear_all(self):
        """Remove every entry in the database."""
        self._conn.execute("DELETE FROM cache_entries")
        self._conn.commit()

    # ── Lifecycle ─────────────────────────────────────────────────────

    def close(self):
        self._conn.close()
