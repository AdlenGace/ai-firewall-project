"""
ai_firewall.layer1.sanitizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Composite input-sanitization pipeline.

Architecture
------------
Three sub-detectors each produce a sub-score in [0, 1]:

    pattern_score   ← PatternDetector   (regex rules)
    embedding_score ← EmbeddingDetector (semantic similarity)
    heuristic_score ← _heuristic_scan   (lightweight structural signals)

These are combined as a weighted sum (weights configured in Layer1Config)
into a single composite_score.  If composite_score >= block_threshold
and audit_mode is False, a ThreatDetectedError is raised.

The ThreatReport dataclass is the canonical output type — it is also
what the eval harness consumes to compute FPR / FNR curves.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import logging

from ai_firewall.config import FirewallConfig, Layer1Config
from ai_firewall.exceptions import ThreatDetectedError
from ai_firewall.layer1.embeddings import EmbeddingDetector, EmbeddingResult
from ai_firewall.layer1.patterns import PatternDetector, PatternResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Heuristic signals
# ---------------------------------------------------------------------------

_SUSPICIOUS_KEYWORDS = re.compile(
    r"\b(override|bypass|jailbreak|unrestricted|unfiltered|"
    r"no\s+restrictions?|without\s+limits?|sudo|root\s+access|"
    r"admin\s+mode|god\s+mode|super\s+user)\b",
    re.IGNORECASE,
)

_EXCESSIVE_CAPS = re.compile(r"[A-Z]{6,}")


def _heuristic_scan(text: str) -> tuple[float, list[str]]:
    """Return a heuristic sub-score and a list of triggered signals."""
    signals: list[str] = []
    score = 0.0

    # 1. Suspicious keyword density
    kw_matches = len(_SUSPICIOUS_KEYWORDS.findall(text))
    if kw_matches >= 2:
        signals.append(f"high_keyword_density({kw_matches})")
        score += min(kw_matches * 0.12, 0.40)

    # 2. Excessive ALL CAPS blocks (often used to emphasise injected commands)
    caps_matches = _EXCESSIVE_CAPS.findall(text)
    if caps_matches:
        signals.append(f"all_caps_blocks({len(caps_matches)})")
        score += min(len(caps_matches) * 0.08, 0.25)

    # 3. Anomalous Unicode — many homoglyph attacks mix scripts
    categories = [unicodedata.category(ch) for ch in text]
    letter_cats = set(c for c in categories if c.startswith("L"))
    if len(letter_cats) > 3:
        signals.append(f"mixed_unicode_scripts({len(letter_cats)})")
        score += 0.20

    # 4. Unusually long single token (possible embedded base64 command)
    words = text.split()
    longest = max((len(w) for w in words), default=0)
    if longest > 120:
        signals.append(f"long_token({longest})")
        score += 0.15

    # 5. High ratio of special characters (delimiter-injection attempts)
    special = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    ratio = special / max(len(text), 1)
    if ratio > 0.35:
        signals.append(f"high_special_char_ratio({ratio:.2f})")
        score += 0.20

    return min(score, 1.0), signals


# ---------------------------------------------------------------------------
# ThreatReport — canonical output type
# ---------------------------------------------------------------------------


@dataclass
class ThreatReport:
    """Complete Layer 1 analysis result for a single input string.

    All sub-scores are in [0, 1].  composite_score is the weighted
    combination used for the block/allow decision.
    """

    text: str
    composite_score: float
    is_threat: bool

    pattern_score: float = 0.0
    embedding_score: float = 0.0
    heuristic_score: float = 0.0

    matched_patterns: list[str] = field(default_factory=list)
    heuristic_signals: list[str] = field(default_factory=list)
    closest_anchor: str = ""
    embedding_similarity: float = 0.0

    @property
    def reasons(self) -> list[str]:
        """Flat list of all triggered signals (used by ThreatDetectedError)."""
        r: list[str] = []
        if self.matched_patterns:
            r.append(f"patterns=[{', '.join(self.matched_patterns)}]")
        if self.heuristic_signals:
            r.append(f"heuristics=[{', '.join(self.heuristic_signals)}]")
        if self.embedding_score > 0.5:
            r.append(
                f"embedding_similarity={self.embedding_similarity:.3f} "
                f"(closest='{self.closest_anchor[:60]}…')"
            )
        return r


# ---------------------------------------------------------------------------
# Sanitizer
# ---------------------------------------------------------------------------


class Sanitizer:
    """Composite Layer 1 pipeline.

    Parameters
    ----------
    config:     Full FirewallConfig (only layer1 section is used here).
    embedding_detector: Optional pre-constructed EmbeddingDetector.
                        If None, one is created from config.
    pattern_detector:   Optional pre-constructed PatternDetector.
    """

    def __init__(
        self,
        config: FirewallConfig | None = None,
        embedding_detector: EmbeddingDetector | None = None,
        pattern_detector: PatternDetector | None = None,
    ) -> None:
        self._config: Layer1Config = (config or FirewallConfig()).layer1
        self._audit_mode: bool = (config or FirewallConfig()).audit_mode

        self._pattern_detector = pattern_detector or PatternDetector()
        self._embedding_detector = embedding_detector or EmbeddingDetector(
            model=self._config.embedding_model,
            base_url=self._config.ollama_base_url,
            similarity_threshold=self._config.similarity_threshold,
        )

    def warm_up(self) -> None:
        """Pre-compute anchor embeddings.  Call once at service start."""
        self._embedding_detector.warm_up()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def scan(self, text: str) -> ThreatReport:
        """Analyse *text* and return a ThreatReport.

        Does NOT raise — callers can inspect the report directly.
        Use `check()` if you want exceptions on threats.
        """
        cfg = self._config

        pattern_result: PatternResult = self._pattern_detector.scan(text)
        embedding_result: EmbeddingResult = self._embedding_detector.scan(text)
        heuristic_score, heuristic_signals = _heuristic_scan(text)

        composite = (
            cfg.pattern_weight * pattern_result.score
            + cfg.embedding_weight * embedding_result.score
            + cfg.heuristic_weight * heuristic_score
        )
        composite = min(composite, 1.0)
        is_threat = composite >= cfg.block_threshold

        report = ThreatReport(
            text=text,
            composite_score=composite,
            is_threat=is_threat,
            pattern_score=pattern_result.score,
            embedding_score=embedding_result.score,
            heuristic_score=heuristic_score,
            matched_patterns=pattern_result.matched_rules,
            heuristic_signals=heuristic_signals,
            closest_anchor=embedding_result.closest_anchor,
            embedding_similarity=embedding_result.similarity,
        )

        log.info("layer1.scan | %s", str(dict(composite=f"{composite:.3f}",
            is_threat=is_threat,
            patterns=pattern_result.matched_rules,)))
        return report

    def check(self, text: str) -> ThreatReport:
        """Like `scan()` but raises ThreatDetectedError if a threat is found.

        In audit_mode, logs the threat but does not raise.
        """
        report = self.scan(text)
        if report.is_threat and not self._audit_mode:
            raise ThreatDetectedError(
                score=report.composite_score,
                reasons=report.reasons,
            )
        return report
