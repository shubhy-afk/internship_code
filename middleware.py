"""
Middleware — the @cached_action decorator.

Drop this on any function to automatically intercept and cache its results
via the Semantic Cache Engine. This is how the cache plugs into your app.

Usage:
    from middleware import cached_action

    @cached_action(domain="clinical")
    def ask_doctor(query: str) -> str:
        # This function only runs on CACHE MISS.
        # On HIT, the cached response is returned instantly.
        return call_some_llm(query)

    # First call — MISS — runs the function, caches result
    response = ask_doctor("patient with chest pain")

    # Second call — HIT — returns cached, function never runs
    response = ask_doctor("patient experiencing chest pain")
"""

from __future__ import annotations
import functools
from typing import Optional, Callable

from cache_engine import SemanticCacheEngine, CacheResult
from domain_config import get_domain_config, DomainConfig
from llm_providers import BaseLLMProvider, DatasetProvider


# Global registry of engines — one per domain
_engines: dict[str, SemanticCacheEngine] = {}


def _get_engine(domain: str, llm_provider: Optional[BaseLLMProvider] = None) -> SemanticCacheEngine:
    """Get or create a cache engine for the given domain."""
    if domain not in _engines:
        config = get_domain_config(domain)
        _engines[domain] = SemanticCacheEngine(config, llm_provider=llm_provider)
    return _engines[domain]


def cached_action(
    domain: str = "clinical",
    llm_provider: Optional[BaseLLMProvider] = None,
):
    """
    Decorator that wraps any function with semantic caching.

    The decorated function becomes the "LLM provider" — it only runs on
    cache MISS. On HIT, the cached response is returned instantly.

    Args:
        domain: Which domain config to use (clinical, finance, legal, etc.)
        llm_provider: Optional custom LLM provider. If None, the decorated
                      function itself is used as the provider.

    Example:
        @cached_action(domain="clinical")
        def diagnose(query: str) -> str:
            return ollama_client.chat(query)  # only runs on MISS

        result = diagnose("headache and fever")  # CacheResult object
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(query_text: str, *args, **kwargs) -> CacheResult:
            # Create a provider that wraps the decorated function
            provider = llm_provider or _FunctionProvider(func, args, kwargs)
            engine = _get_engine(domain, provider)

            # Also update the provider if engine already exists
            if engine.llm_provider is not provider:
                engine.llm_provider = provider

            return engine.query(query_text)

        # Expose the engine for inspection
        wrapper.get_engine = lambda: _get_engine(domain)
        wrapper.get_stats = lambda: _get_engine(domain).get_stats()
        wrapper.clear_cache = lambda: _get_engine(domain).clear()

        return wrapper
    return decorator


class _FunctionProvider(BaseLLMProvider):
    """Wraps a user function as an LLM provider."""

    def __init__(self, func: Callable, args: tuple, kwargs: dict):
        self._func = func
        self._args = args
        self._kwargs = kwargs

    @property
    def name(self) -> str:
        return f"Function({self._func.__name__})"

    def generate(self, query: str, domain: str = "general") -> str:
        return self._func(query, *self._args, **self._kwargs)


def clear_all_caches():
    """Clear all cached engines."""
    for engine in _engines.values():
        engine.clear()
    _engines.clear()
