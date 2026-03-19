"""
LLM Providers — pluggable backends for cache miss resolution.

On a cache miss, the engine calls the configured LLM provider to generate
a fresh response, then caches it for future hits.

Providers:
  - OllamaProvider     : calls local Ollama server (FREE, offline, no API key)
  - DatasetProvider    : searches the CSV dataset (testing fallback)
  - get_provider()     : factory that auto-selects the best available provider
"""

from __future__ import annotations
import os
import json
from abc import ABC, abstractmethod
from typing import Optional
from urllib import request, error


class BaseLLMProvider(ABC):
    """Abstract base — all providers must implement `generate()`."""

    @abstractmethod
    def generate(self, query: str, domain: str = "general") -> str:
        """Generate a response for the given query. Called on cache miss."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        ...


# ═══════════════════════════════════════════════════════════════════════
#  Ollama Provider (FREE, runs locally)
# ═══════════════════════════════════════════════════════════════════════

SYSTEM_PROMPTS = {
    "clinical": (
        "You are a medical assistant. Given clinical notes or patient symptoms, "
        "provide a likely diagnosis and recommended medications. "
        "Be concise and professional."
    ),
    "finance": (
        "You are a financial analyst assistant. Provide clear, compliant "
        "financial analysis and recommendations."
    ),
    "legal": (
        "You are a legal research assistant. Provide relevant legal "
        "analysis based on the query."
    ),
    "support": (
        "You are a customer support assistant. Provide helpful, "
        "empathetic responses to customer queries."
    ),
    "codegen": (
        "You are a code generation assistant. Write clean, well-documented "
        "code based on the requirements."
    ),
    "cybersecurity": (
        "You are a cybersecurity analyst. Analyze security alerts "
        "and provide recommended actions."
    ),
}

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Answer the query concisely."


class OllamaProvider(BaseLLMProvider):
    """
    Calls a local Ollama server (http://localhost:11434).
    100% free, 100% offline — no API key needed.

    Prerequisites:
      1. Install Ollama: https://ollama.com/download
      2. Pull a model:   ollama pull llama3.2
      3. Ollama runs automatically in the background
    """

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        # Verify Ollama is running
        try:
            req = request.Request(f"{self.base_url}/api/tags", method="GET")
            with request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                available = [m["name"] for m in data.get("models", [])]
                if not available:
                    raise ConnectionError(
                        "Ollama is running but no models are downloaded. "
                        f"Run: ollama pull {self.model}"
                    )
                # Check if requested model is available
                model_names = [m.split(":")[0] for m in available]
                if self.model not in model_names and self.model not in available:
                    # Use the first available model
                    self.model = available[0]
        except error.URLError:
            raise ConnectionError(
                "Ollama is not running. Start it with: ollama serve\n"
                "Install from: https://ollama.com/download"
            )

    @property
    def name(self) -> str:
        return f"Ollama ({self.model})"

    def generate(self, query: str, domain: str = "general") -> str:
        """Call local Ollama and return the response text."""
        system_prompt = SYSTEM_PROMPTS.get(domain, DEFAULT_SYSTEM_PROMPT)

        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            "stream": False,
        }).encode("utf-8")

        req = request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                return data["message"]["content"].strip()
        except Exception as e:
            return f"[Ollama error] {e}"



# ═══════════════════════════════════════════════════════════════════════
#  Dataset Fallback Provider (no API key, no Ollama needed)
# ═══════════════════════════════════════════════════════════════════════

class DatasetProvider(BaseLLMProvider):
    """
    Fallback provider that searches the CSV dataset for a relevant response.
    Uses simple keyword matching — no API key or Ollama required.
    Good for testing and demos.
    """

    def __init__(self, dataset_key: str = "clinical"):
        self.dataset_key = dataset_key
        self._pairs: list[tuple[str, str]] = []
        self._loaded = False

    def _ensure_loaded(self):
        if not self._loaded:
            try:
                from data_loader import load_dataset, build_query_response_pairs
                df = load_dataset(self.dataset_key)
                self._pairs = build_query_response_pairs(df, self.dataset_key)
            except Exception:
                self._pairs = []
            self._loaded = True

    @property
    def name(self) -> str:
        return f"Dataset ({self.dataset_key})"

    def generate(self, query: str, domain: str = "general") -> str:
        """Search dataset for best keyword match."""
        self._ensure_loaded()

        if not self._pairs:
            return f"[No dataset available] Could not find a response for: {query}"

        query_words = set(query.lower().split())
        best_match = ""
        best_score = 0

        for cached_query, response in self._pairs:
            cached_words = set(cached_query.lower().split())
            overlap = len(query_words & cached_words)
            if overlap > best_score:
                best_score = overlap
                best_match = response

        if best_match and best_score >= 2:
            return best_match
        else:
            return (
                f"[Dataset lookup] No close match found for: '{query}'. "
                f"Best keyword overlap: {best_score} words."
            )


# ═══════════════════════════════════════════════════════════════════════
#  Factory — auto-selects: Ollama → Dataset
# ═══════════════════════════════════════════════════════════════════════

def get_provider(preferred: str = "auto", dataset_key: str = "clinical") -> BaseLLMProvider:
    """
    Get the best available LLM provider.

    Args:
        preferred: "ollama", "dataset", or "auto"
        dataset_key: which dataset to use if falling back

    Auto priority: Ollama (free local) → Dataset (fallback)
    """
    if preferred == "ollama":
        return OllamaProvider()

    if preferred == "dataset":
        return DatasetProvider(dataset_key)

    # Auto: try Ollama first (free), then dataset
    if preferred == "auto":
        try:
            return OllamaProvider()
        except (ConnectionError, Exception):
            pass

        return DatasetProvider(dataset_key)

    raise ValueError(f"Unknown provider: '{preferred}'. Use 'ollama', 'dataset', or 'auto'.")
