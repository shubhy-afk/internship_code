"""
Domain Configuration — maps each domain to its validator, TTL, and threshold.
The core engine never changes; only this config is swapped per deployment.
"""

from dataclasses import dataclass
from validator_plugins import (
    BaseValidator,
    MedicalValidator,
    ComplianceValidator,
    SecurityValidator,
    JurisdictionValidator,
    ToneValidator,
    CyberSecurityValidator,
    PassThroughValidator,
)


@dataclass
class DomainConfig:
    """Configuration for a single domain deployment."""
    name: str
    threshold: float          # Cosine similarity threshold (0.0 - 1.0)
    ttl_seconds: int          # Time-to-live for cached entries
    validator: BaseValidator   # Safety gate plugin
    max_cache_size: int = 1000  # LRU eviction limit


# Pre-built domain presets
DOMAIN_PRESETS: dict[str, DomainConfig] = {
    "clinical": DomainConfig(
        name="Clinical",
        threshold=0.75,
        ttl_seconds=30 * 24 * 3600,
        validator=MedicalValidator(),
    ),
    "legal": DomainConfig(
        name="Legal",
        threshold=0.70,
        ttl_seconds=7 * 24 * 3600,
        validator=JurisdictionValidator(),
    ),
    "support": DomainConfig(
        name="Customer Support",
        threshold=0.68,
        ttl_seconds=24 * 3600,
        validator=ToneValidator(),
    ),
    "finance": DomainConfig(
        name="Finance",
        threshold=0.78,
        ttl_seconds=15 * 60,
        validator=ComplianceValidator(),
    ),
    "codegen": DomainConfig(
        name="Code Generation",
        threshold=0.75,
        ttl_seconds=1 * 3600,
        validator=SecurityValidator(),
    ),
    "cybersecurity": DomainConfig(
        name="Cybersecurity",
        threshold=0.75,
        ttl_seconds=2 * 3600,
        validator=CyberSecurityValidator(),
    ),
}


def get_domain_config(domain_key: str) -> DomainConfig:
    """Retrieve a domain config by key. Falls back to a safe default."""
    return DOMAIN_PRESETS.get(domain_key, DomainConfig(
        name="Default",
        threshold=0.75,
        ttl_seconds=3600,
        validator=PassThroughValidator(),
    ))


def get_all_domain_keys() -> list[str]:
    """Return all available domain preset keys."""
    return list(DOMAIN_PRESETS.keys())
