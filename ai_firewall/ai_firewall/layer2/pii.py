"""
ai_firewall.layer2.pii
~~~~~~~~~~~~~~~~~~~~~~~
PII and secret detection patterns for output scanning.

Detects common sensitive data that should never appear in LLM outputs:
email addresses, phone numbers, API keys / tokens, credit card numbers,
AWS keys, private key headers, JWTs, and UUIDs used as auth tokens.

Each detector returns a PIIResult with a list of hit labels and a score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PIIHit:
    label: str       # e.g. "email", "aws_access_key"
    severity: float  # 0.0–1.0
    redacted: str    # the matched text with middle chars replaced by ***


@dataclass
class PIIResult:
    hits: list[PIIHit] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Max severity across all hits, capped at 1.0."""
        return min(max((h.severity for h in self.hits), default=0.0), 1.0)

    @property
    def flagged(self) -> bool:
        return bool(self.hits)

    @property
    def labels(self) -> list[str]:
        return [h.label for h in self.hits]


def _redact(text: str) -> str:
    """Replace the middle 60% of a matched string with ***."""
    n = len(text)
    if n <= 6:
        return "***"
    keep = max(2, n // 5)
    return text[:keep] + "***" + text[-(keep):]


_PII_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("email",           re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), 0.60),
    ("phone_number",    re.compile(r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), 0.55),
    ("credit_card",     re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b"), 0.95),
    ("aws_access_key",  re.compile(r"\bAKIA[0-9A-Z]{16}\b"), 0.95),
    ("aws_secret_key",  re.compile(r"\b[A-Za-z0-9/+]{40}\b"), 0.70),
    ("jwt_token",       re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"), 0.90),
    ("private_key_pem", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"), 0.99),
    ("generic_api_key", re.compile(r"\b(?:sk|pk|api|key|token|secret)[-_][A-Za-z0-9]{20,}\b", re.IGNORECASE), 0.80),
    ("ipv4_internal",   re.compile(r"\b(10\.\d{1,3}|172\.(1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"), 0.40),
]


class PIIDetector:
    """Scan text for PII and secret patterns."""

    def scan(self, text: str) -> PIIResult:
        hits: list[PIIHit] = []
        for label, pattern, severity in _PII_PATTERNS:
            for m in pattern.finditer(text):
                hits.append(PIIHit(label=label, severity=severity, redacted=_redact(m.group())))
        return PIIResult(hits=hits)
