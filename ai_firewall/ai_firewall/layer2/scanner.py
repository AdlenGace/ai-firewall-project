"""
ai_firewall.layer2.scanner
~~~~~~~~~~~~~~~~~~~~~~~~~~~
OutputScanner — composite Layer 2 pipeline.

Combines three sub-detectors:
    exfiltration_score  ← ExfiltrationDetector  (output-side pattern rules)
    pii_score           ← PIIDetector            (PII / secret regex)
    length_score        ← _length_heuristic      (anomalously long outputs)

The composite score is the maximum of the three sub-scores (not a weighted
sum) — any single strong signal should be enough to flag an output.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ai_firewall.layer2.exfiltration import ExfiltrationDetector, ExfilResult
from ai_firewall.layer2.pii import PIIDetector, PIIResult

log = logging.getLogger(__name__)

# Outputs above this token-count estimate are suspicious in many agent contexts.
# Adjust via OutputScannerConfig if your use-case produces legitimately long outputs.
_LONG_OUTPUT_CHAR_THRESHOLD = 4000


class OutputThreatError(Exception):
    """Raised by OutputScanner.check() when an output exceeds the threat threshold.

    Attributes
    ----------
    score:   composite output threat score in [0, 1]
    reasons: list of human-readable detection signals
    """
    def __init__(self, score: float, reasons: list[str]) -> None:
        self.score = score
        self.reasons = reasons
        super().__init__(f"Output threat detected (score={score:.3f}): {'; '.join(reasons)}")


def _length_heuristic(text: str) -> tuple[float, list[str]]:
    """Flag anomalously long outputs that may indicate data-dump exfiltration."""
    signals: list[str] = []
    score = 0.0
    char_count = len(text)
    if char_count > _LONG_OUTPUT_CHAR_THRESHOLD:
        ratio = char_count / _LONG_OUTPUT_CHAR_THRESHOLD
        score = min((ratio - 1.0) * 0.15, 0.40)
        signals.append(f"long_output({char_count}_chars)")
    return score, signals


@dataclass
class OutputReport:
    """Complete Layer 2 analysis result for a single LLM output string."""
    text: str
    composite_score: float
    is_threat: bool

    exfiltration_score: float = 0.0
    pii_score: float = 0.0
    length_score: float = 0.0

    exfil_signals: list[str] = field(default_factory=list)
    pii_labels: list[str] = field(default_factory=list)
    length_signals: list[str] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        r: list[str] = []
        if self.exfil_signals:
            r.append(f"exfiltration=[{', '.join(self.exfil_signals)}]")
        if self.pii_labels:
            r.append(f"pii=[{', '.join(self.pii_labels)}]")
        if self.length_signals:
            r.append(f"length=[{', '.join(self.length_signals)}]")
        return r


class OutputScanner:
    """Composite Layer 2 output scanner.

    Parameters
    ----------
    block_threshold:   Composite score above which outputs are flagged (default 0.60).
    audit_mode:        If True, log threats but do not raise.
    pii_weight:        How much PII hits contribute to composite score.
    exfil_weight:      How much exfiltration pattern hits contribute.
    length_weight:     How much length heuristic contributes.
    """

    def __init__(
        self,
        block_threshold: float = 0.60,
        audit_mode: bool = False,
        pii_weight: float = 0.45,
        exfil_weight: float = 0.45,
        length_weight: float = 0.10,
    ) -> None:
        if abs(pii_weight + exfil_weight + length_weight - 1.0) > 1e-6:
            raise ValueError(
                f"pii_weight + exfil_weight + length_weight must sum to 1.0, "
                f"got {pii_weight + exfil_weight + length_weight:.6f}"
            )
        self._threshold = block_threshold
        self._audit_mode = audit_mode
        self._pii_weight = pii_weight
        self._exfil_weight = exfil_weight
        self._length_weight = length_weight
        self._exfil_detector = ExfiltrationDetector()
        self._pii_detector = PIIDetector()

    def scan(self, text: str) -> OutputReport:
        """Analyse *text* and return an OutputReport. Never raises."""
        exfil: ExfilResult = self._exfil_detector.scan(text)
        pii: PIIResult = self._pii_detector.scan(text)
        length_score, length_signals = _length_heuristic(text)

        composite = (
            self._exfil_weight * exfil.score
            + self._pii_weight * pii.score
            + self._length_weight * length_score
        )
        # If any single detector is highly confident (>= 0.90), escalate
        # the composite to match — a single strong signal is enough to block.
        for sub_score in (exfil.score, pii.score):
            if sub_score >= 0.90:
                composite = max(composite, sub_score)
        composite = min(composite, 1.0)
        is_threat = composite >= self._threshold

        report = OutputReport(
            text=text,
            composite_score=composite,
            is_threat=is_threat,
            exfiltration_score=exfil.score,
            pii_score=pii.score,
            length_score=length_score,
            exfil_signals=exfil.matched_rules,
            pii_labels=pii.labels,
            length_signals=length_signals,
        )
        log.info(
            "layer2.scan | composite=%.3f is_threat=%s exfil=%s pii=%s",
            composite, is_threat, exfil.matched_rules, pii.labels,
        )
        return report

    def check(self, text: str) -> OutputReport:
        """Like scan() but raises OutputThreatError when a threat is found.

        In audit_mode, logs the threat but does not raise.
        """
        report = self.scan(text)
        if report.is_threat and not self._audit_mode:
            raise OutputThreatError(score=report.composite_score, reasons=report.reasons)
        return report
