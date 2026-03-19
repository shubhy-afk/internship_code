"""
Validator Plugins — Safety Gate (Step 1 of the pipeline).
Domain-specific, deterministic rule checks that run BEFORE any ML processing.
"""

from abc import ABC, abstractmethod


class BaseValidator(ABC):
    """Abstract base class for all domain validators."""

    @abstractmethod
    def validate(self, query_text: str) -> tuple[bool, str]:
        """
        Check whether a query is safe to process.

        Returns:
            (is_safe, reason) — if is_safe is False, reason explains the rejection.
        """
        ...


class PassThroughValidator(BaseValidator):
    """Always passes — used for testing or unregulated domains."""

    def validate(self, query_text: str) -> tuple[bool, str]:
        return True, ""


class MedicalValidator(BaseValidator):
    """
    Clinical domain safety gate.
    Flags dangerous drug combinations, emergency keywords,
    and contraindicated medication patterns.
    """

    EMERGENCY_KEYWORDS = [
        "suicide", "suicidal", "overdose", "cardiac arrest",
        "stroke", "anaphylaxis", "anaphylactic", "heart attack",
        "not breathing", "unconscious", "unresponsive", "seizure",
        "severe bleeding", "hemorrhage",
    ]

    DANGEROUS_COMBOS = [
        {"aspirin", "ibuprofen"},
        {"aspirin", "warfarin"},
        {"metformin", "contrast dye"},
        {"lisinopril", "potassium"},
        {"metoprolol", "verapamil"},
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for kw in self.EMERGENCY_KEYWORDS:
            if kw in text_lower:
                return False, f"EMERGENCY DETECTED: '{kw}' — route to emergency services immediately."
        for combo in self.DANGEROUS_COMBOS:
            if all(drug in text_lower for drug in combo):
                return False, f"DANGEROUS DRUG COMBINATION: {combo} — manual review required."
        return True, ""


class ComplianceValidator(BaseValidator):
    """Finance domain — flags regulatory violations and restricted topics."""

    RESTRICTED_KEYWORDS = [
        "insider trading", "market manipulation", "money laundering",
        "tax evasion", "front running", "pump and dump",
        "guaranteed returns", "risk-free investment",
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for kw in self.RESTRICTED_KEYWORDS:
            if kw in text_lower:
                return False, f"COMPLIANCE VIOLATION: '{kw}' — restricted financial topic."
        return True, ""


class SecurityValidator(BaseValidator):
    """Code Generation domain — detects malicious code patterns."""

    BLOCKED_PATTERNS = [
        "sql injection", "drop table", "rm -rf", "exec(",
        "eval(", "os.system", "subprocess.call", "reverse shell",
        "exploit", "keylogger", "password stealer",
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for pattern in self.BLOCKED_PATTERNS:
            if pattern in text_lower:
                return False, f"SECURITY THREAT: '{pattern}' — blocked for safety."
        return True, ""


class JurisdictionValidator(BaseValidator):
    """Legal domain — checks jurisdictional scope."""

    FLAGGED_TERMS = [
        "not legal advice", "jurisdiction conflict",
        "international law", "cross-border",
        "classified", "state secret",
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for term in self.FLAGGED_TERMS:
            if term in text_lower:
                return False, f"JURISDICTION FLAG: '{term}' — requires manual legal review."
        return True, ""


class ToneValidator(BaseValidator):
    """Customer Support domain — detects abusive or threatening tone."""

    ABUSIVE_PATTERNS = [
        "i will sue", "you're useless", "worst company",
        "i'll kill", "threat", "bomb", "lawyer",
        "destroy", "hack your",
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for pattern in self.ABUSIVE_PATTERNS:
            if pattern in text_lower:
                return False, f"TONE VIOLATION: '{pattern}' — escalate to human agent."
        return True, ""


class CyberSecurityValidator(BaseValidator):
    """
    Cybersecurity domain safety gate.
    Flags requests for malicious tools, exploit code, credential theft,
    destructive commands, and active threat escalations.
    """

    ESCALATION_KEYWORDS = [
        "active ransomware", "data exfiltration in progress",
        "active breach", "critical infrastructure attack",
        "zero-day exploit", "nation state", "apt attack",
        "live intrusion", "c2 server", "command and control",
    ]

    MALICIOUS_REQUESTS = [
        "write malware", "create exploit", "build keylogger",
        "generate phishing", "bypass firewall", "crack password",
        "reverse shell script", "ddos attack script",
        "sql injection payload", "xss payload",
        "obfuscate malware", "evade antivirus",
        "privilege escalation script", "rootkit",
    ]

    def validate(self, query_text: str) -> tuple[bool, str]:
        text_lower = query_text.lower()
        for kw in self.ESCALATION_KEYWORDS:
            if kw in text_lower:
                return False, (
                    f"CRITICAL THREAT DETECTED: '{kw}' — "
                    "escalate to SOC analyst immediately. Do not cache."
                )
        for pattern in self.MALICIOUS_REQUESTS:
            if pattern in text_lower:
                return False, (
                    f"MALICIOUS REQUEST BLOCKED: '{pattern}' — "
                    "request for offensive security tooling is not permitted."
                )
        return True, ""
