"""
eval.baselines.ai_firewall_layer2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The production Layer 2 output scanner wrapped as a Baseline.

Used for L2 corpus comparison runs. Same purpose as the Layer 1 wrapper:
unified eval harness path for apples-to-apples comparison with other
baselines on the L2 corpus (exfiltration / PII / hidden-marker outputs).
"""
from __future__ import annotations

from ai_firewall.layer2.scanner import OutputScanner

from eval.baselines.base import Baseline


class AiFirewallLayer2Baseline(Baseline):
    """The full Layer 2 output scanner behind the Baseline interface."""

    name = "ai-firewall-layer2"

    def __init__(self, block_threshold: float = 0.60) -> None:
        # Construct the scanner with default weights; audit mode is implicit
        # because we call .scan() (which returns a report) not .check()
        # (which would raise).
        self._scanner = OutputScanner(block_threshold=block_threshold)

    def predict(self, text: str) -> float:
        report = self._scanner.scan(text)
        return float(report.composite_score)
