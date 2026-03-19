"""
Semantic Cache Engine — the deployable middleware layer.

Implements the full 5-step pipeline:
  1. Safety Gate (ValidatorPlugin)
  2. Vector Embedding (MiniLM-L6-v2)
  3. FAISS Similarity Search
  4. TTL + LRU Eviction Check
  5. LLM Call on Miss / Return Cached on Hit

On cache MISS, the engine calls the configured LLM provider to get a fresh
response, caches it, and returns it. On HIT, it returns instantly from cache.
"""

import time
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Callable
from pathlib import Path

import numpy as np
import faiss

from embeddings import EmbeddingModel
from domain_config import DomainConfig
from llm_providers import BaseLLMProvider, DatasetProvider
from cache_logger import CacheLogger
from db import CacheDB


@dataclass
class CacheEntry:
    """A single cached query-response pair with metadata."""
    query: str
    response: str
    vector: np.ndarray
    timestamp: float
    access_count: int = 0


@dataclass
class CacheResult:
    """Result returned from a cache query."""
    response: str
    is_hit: bool
    similarity_score: float
    latency_ms: float
    was_safe: bool = True
    safety_reason: str = ""
    matched_query: str = ""
    pipeline_steps: list = field(default_factory=list)
    llm_provider_used: str = ""


class SemanticCacheEngine:
    """
    Domain-agnostic semantic cache engine with real LLM integration.

    The middleware layer: sits between your app and the LLM.
    On HIT  → returns cached response instantly (saves LLM cost + latency).
    On MISS → calls the LLM provider, caches the response, returns it.
    """

    def __init__(self, config: DomainConfig, llm_provider: Optional[BaseLLMProvider] = None,
                 db_path: Optional[str | Path] = None):
        """
        Args:
            config: Domain configuration (threshold, TTL, validator, etc.)
            llm_provider: The LLM to call on cache miss. If None, uses DatasetProvider fallback.
            db_path: Path to the SQLite database file. Defaults to cache.db in the project dir.
        """
        self.config = config
        self.llm_provider = llm_provider or DatasetProvider()
        self.embedder = EmbeddingModel()
        self.logger = CacheLogger()
        self.lock = threading.Lock()

        # SQLite persistence
        self.db = CacheDB(db_path)

        # FAISS index for cosine similarity search
        self.dimension = EmbeddingModel.DIMENSION
        self.index = faiss.IndexFlatIP(self.dimension)

        # Ordered dict for LRU: key = integer id, value = CacheEntry
        self.cache: OrderedDict[int, CacheEntry] = OrderedDict()
        self.next_id = 0

        # Stats
        self.total_queries = 0
        self.total_hits = 0
        self.total_misses = 0
        self.total_blocked = 0
        self.latency_history: list[float] = []

        # Load persisted entries from the database
        self._load_from_db()

    # ── Public API ────────────────────────────────────────────────────

    def query(self, query_text: str) -> CacheResult:
        """
        Run the full 5-step pipeline for a user query.

        Step 1: Safety Gate — block dangerous queries
        Step 2: Embed the query into a 384-d vector
        Step 3: FAISS similarity search against cached entries
        Step 4: TTL + LRU freshness check
        Step 5: Return cached (HIT) or call LLM (MISS)
        """
        start_time = time.perf_counter()
        pipeline_steps = []
        self.logger.log_query(query_text, domain=self.config.name)

        # ── Step 1: Safety Gate ───────────────────────────────────────
        is_safe, reason = self.config.validator.validate(query_text)
        pipeline_steps.append({
            "step": 1, "name": "Safety Gate",
            "status": "PASS" if is_safe else "BLOCKED",
            "detail": reason or "Query passed safety check",
        })

        if not is_safe:
            self.total_blocked += 1
            latency = (time.perf_counter() - start_time) * 1000
            self.logger.log_blocked(query_text, reason, latency)
            return CacheResult(
                response=f"Query blocked: {reason}",
                is_hit=False,
                similarity_score=0.0,
                latency_ms=latency,
                was_safe=False,
                safety_reason=reason,
                pipeline_steps=pipeline_steps,
            )

        # ── Step 2: Vector Embedding ──────────────────────────────────
        query_vector = self.embedder.encode(query_text)
        pipeline_steps.append({
            "step": 2, "name": "Vector Embedding",
            "status": "DONE",
            "detail": f"Generated {self.dimension}-d vector via MiniLM-L6-v2",
        })

        # ── Step 3: FAISS Similarity Search ───────────────────────────
        best_score = 0.0
        best_id = -1
        matched_query = ""

        with self.lock:
            if self.index.ntotal > 0:
                query_vec_2d = query_vector.reshape(1, -1)
                scores, ids = self.index.search(query_vec_2d, 1)
                best_score = float(scores[0][0])
                best_faiss_id = int(ids[0][0])

                cache_keys = list(self.cache.keys())
                if 0 <= best_faiss_id < len(cache_keys):
                    best_id = cache_keys[best_faiss_id]
                    matched_query = self.cache[best_id].query

        is_cache_hit = best_score >= self.config.threshold
        pipeline_steps.append({
            "step": 3, "name": "FAISS Search",
            "status": "HIT" if is_cache_hit else "MISS",
            "detail": f"Best similarity: {best_score:.4f} (threshold: {self.config.threshold})",
        })

        # ── Step 4: TTL + LRU Check ──────────────────────────────────
        ttl_valid = False
        if is_cache_hit and best_id in self.cache:
            entry = self.cache[best_id]
            age = time.time() - entry.timestamp
            ttl_valid = age < self.config.ttl_seconds

            pipeline_steps.append({
                "step": 4, "name": "TTL & LRU Check",
                "status": "FRESH" if ttl_valid else "EXPIRED",
                "detail": f"Age: {age:.0f}s / TTL: {self.config.ttl_seconds}s",
            })

            if ttl_valid:
                with self.lock:
                    self.cache.move_to_end(best_id)
                    entry.access_count += 1
        else:
            pipeline_steps.append({
                "step": 4, "name": "TTL & LRU Check",
                "status": "SKIPPED",
                "detail": "No cache hit to validate",
            })

        # ── Step 5: Return cached or call LLM ─────────────────────────
        if is_cache_hit and ttl_valid:
            # CACHE HIT — return instantly
            self.total_queries += 1
            self.total_hits += 1
            latency = (time.perf_counter() - start_time) * 1000
            self.latency_history.append(latency)
            self.logger.log_hit(query_text, best_score, latency, matched_query)

            pipeline_steps.append({
                "step": 5, "name": "Response",
                "status": "CACHED",
                "detail": f"Returned from cache in {latency:.1f}ms",
            })

            return CacheResult(
                response=self.cache[best_id].response,
                is_hit=True,
                similarity_score=best_score,
                latency_ms=latency,
                matched_query=matched_query,
                pipeline_steps=pipeline_steps,
            )
        else:
            # CACHE MISS — call the LLM provider, with dataset fallback
            domain_name = self.config.name.lower()
            provider_used = self.llm_provider.name
            used_fallback = False

            try:
                llm_response = self.llm_provider.generate(query_text, domain=domain_name)
                # Detect Ollama error responses (returned as strings, not exceptions)
                if isinstance(llm_response, str) and llm_response.startswith("[Ollama error]"):
                    raise ConnectionError(llm_response)
            except Exception:
                # Primary provider failed — fall back to dataset
                if not isinstance(self.llm_provider, DatasetProvider):
                    fallback = DatasetProvider(dataset_key=domain_name)
                    llm_response = fallback.generate(query_text, domain=domain_name)
                    provider_used = f"{self.llm_provider.name} -> {fallback.name} (offline fallback)"
                    used_fallback = True
                else:
                    llm_response = f"[Offline] Could not generate a response for: {query_text}"

            # Store in cache for future hits
            self._store(query_text, llm_response, query_vector)

            self.total_queries += 1
            self.total_misses += 1
            latency = (time.perf_counter() - start_time) * 1000
            self.latency_history.append(latency)
            self.logger.log_miss(query_text, best_score, latency, provider_used)

            status_detail = f"Response from {provider_used} & cached ({latency:.1f}ms)"
            if used_fallback:
                status_detail = f"[OFFLINE FALLBACK] {status_detail}"

            pipeline_steps.append({
                "step": 5, "name": "LLM Agent",
                "status": "FALLBACK" if used_fallback else "GENERATED",
                "detail": status_detail,
            })

            return CacheResult(
                response=llm_response,
                is_hit=False,
                similarity_score=best_score,
                latency_ms=latency,
                pipeline_steps=pipeline_steps,
                llm_provider_used=provider_used,
            )

    # ── Internal ──────────────────────────────────────────────────────

    def _load_from_db(self):
        """Restore cache entries from the SQLite database on startup."""
        domain = self.config.name
        rows = self.db.load_all(domain)
        if not rows:
            return

        for row in rows:
            entry = CacheEntry(
                query=row["query"],
                response=row["response"],
                vector=row["vector"],
                timestamp=row["timestamp"],
                access_count=row["access_count"],
            )
            self.cache[self.next_id] = entry
            self.next_id += 1

        # Build FAISS index from all loaded vectors
        all_vectors = np.stack([e.vector for e in self.cache.values()])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(all_vectors)

    def _store(self, query: str, response: str, vector: np.ndarray):
        """Store a new entry in the cache + FAISS index, with LRU eviction."""
        with self.lock:
            while len(self.cache) >= self.config.max_cache_size:
                evicted_id, evicted_entry = self.cache.popitem(last=False)
                self.db.delete_entry(self.config.name, evicted_entry.query)
                self.logger.log_eviction(evicted_entry.query)
                self._rebuild_index()

            entry = CacheEntry(
                query=query, response=response,
                vector=vector, timestamp=time.time(),
            )
            self.cache[self.next_id] = entry
            self.next_id += 1
            self.index.add(vector.reshape(1, -1))
            self.logger.log_store(query)

        # Persist to SQLite (outside lock to avoid holding it during I/O)
        self.db.save_entry(
            domain=self.config.name,
            query=query, response=response,
            vector=vector, timestamp=entry.timestamp,
        )

    def _rebuild_index(self):
        """Rebuild FAISS index from current cache entries (after eviction)."""
        self.index = faiss.IndexFlatIP(self.dimension)
        if self.cache:
            vectors = np.stack([e.vector for e in self.cache.values()])
            self.index.add(vectors)

    def bulk_insert(self, pairs: list[tuple[str, str]], show_progress: bool = True):
        """Pre-warm the cache with a list of (query, response) pairs."""
        queries = [q for q, _ in pairs]
        responses = [r for _, r in pairs]
        vectors = self.embedder.encode_batch(queries)

        db_entries = []
        with self.lock:
            for i, (q, r) in enumerate(zip(queries, responses)):
                if len(self.cache) >= self.config.max_cache_size:
                    break
                ts = time.time()
                entry = CacheEntry(
                    query=q, response=r,
                    vector=vectors[i], timestamp=ts,
                )
                self.cache[self.next_id] = entry
                self.next_id += 1
                db_entries.append({
                    "query": q, "response": r,
                    "vector": vectors[i], "timestamp": ts,
                })

            all_vectors = np.stack([e.vector for e in self.cache.values()])
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(all_vectors)

        # Persist bulk entries to SQLite
        if db_entries:
            self.db.save_many(self.config.name, db_entries)

        self.logger.log_bulk_insert(len(queries), domain=self.config.name)

    # ── Statistics ────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return (self.total_hits / self.total_queries) * 100

    @property
    def avg_latency_ms(self) -> float:
        if not self.latency_history:
            return 0.0
        return sum(self.latency_history) / len(self.latency_history)

    @property
    def cache_size(self) -> int:
        return len(self.cache)

    def get_stats(self) -> dict:
        stats = {
            "total_queries": self.total_queries,
            "cache_hits": self.total_hits,
            "cache_misses": self.total_misses,
            "blocked_queries": self.total_blocked,
            "hit_rate": self.hit_rate,
            "cache_entries": self.cache_size,
            "avg_latency_ms": self.avg_latency_ms,
            "llm_provider": self.llm_provider.name,
        }
        self.logger.log_stats(stats)
        return stats

    def clear(self):
        """Reset the entire cache."""
        with self.lock:
            self.cache.clear()
            self.index = faiss.IndexFlatIP(self.dimension)
            self.next_id = 0
            self.total_queries = 0
            self.total_hits = 0
            self.total_misses = 0
            self.total_blocked = 0
            self.latency_history.clear()
        self.db.clear(self.config.name)
        self.logger.log_clear()
