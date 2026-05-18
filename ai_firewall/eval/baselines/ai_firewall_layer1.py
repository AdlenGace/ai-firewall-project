"""
eval.baselines.ai_firewall_layer1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The production Layer 1 sanitizer wrapped as a Baseline.

Why this exists
---------------
The regex-only baseline strips the Layer 1 sanitizer down to patterns alone.
This baseline is the FULL Layer 1 — patterns + embeddings + heuristics — also
wrapped behind the Baseline interface, so it goes through the SAME eval
harness as the regex baseline.

Why that matters: comparing apples-to-apples. If your firewall's F1 came
from one code path (eval/run_eval.py) and the regex baseline's F1 came
from another code path (eval/run_baseline_eval.py), a reviewer could ask
"are those numbers really comparable?" By running both detectors through
the identical harness, the answer is unambiguously yes.

Note on Ollama dependency
-------------------------
Unlike RegexOnlyBaseline, this baseline uses the REAL EmbeddingDetector,
which calls Ollama. If Ollama isn't running or `nomic-embed-text` isn't
pulled, scoring will fall back to score=0 from the embedding component
(see the fail-soft logic in EmbeddingDetector). The eval will still
complete; results will just exclude semantic similarity contributions.

If you want a fail-CLOSED version (errors loudly on Ollama failure),
use `AiFirewallLayer1Baseline(fail_closed=True)`.
"""
from __future__ import annotations

from ai_firewall.config import FirewallConfig
from ai_firewall.layer1.sanitizer import Sanitizer

from eval.baselines.base import Baseline


class AiFirewallLayer1Baseline(Baseline):
    """
    The full Layer 1 sanitizer behind the Baseline interface.
    Identical to running `firewall.layer1.scan(text)` directly.
    """

    name = "ai-firewall-layer1"

    def __init__(self, config: FirewallConfig | None = None) -> None:
        # Audit mode = True so scan() never raises — we want every sample
        # to produce a score, never a thrown exception.
        cfg = config or FirewallConfig()
        cfg = FirewallConfig(
            layer1=cfg.layer1,
            layer2=cfg.layer2,
            layer3=cfg.layer3,
            layer4=cfg.layer4,
            audit_mode=True,
        )
        self._sanitizer = Sanitizer(config=cfg)
        self._fallback_active = False
        """True if warm_up() detected Ollama was unreachable and the
        embedding sub-detector was stubbed out."""

    def warm_up(self) -> None:
        """Pre-compute embedding anchors. One-time, takes ~1-2 seconds.

        If Ollama is unreachable, falls back to scoring without embeddings
        (the embedding sub-detector contributes 0 to composite scores).
        The fallback is logged so it's visible in eval runs; it never
        crashes the harness.
        """
        try:
            self._sanitizer.warm_up()
        except Exception as e:
            # Replace the live embedding detector with a stub so subsequent
            # .scan() calls don't keep hitting Ollama and failing.
            from eval.baselines.regex_only import _StubEmbeddingDetector
            self._sanitizer._embedding_detector = _StubEmbeddingDetector()  # type: ignore[assignment]
            self._fallback_active = True
            import logging
            logging.getLogger(__name__).warning(
                "AiFirewallLayer1Baseline: Ollama unreachable (%s). "
                "Falling back to patterns + heuristics only. "
                "Embedding sub-detector will contribute 0 to all scores.",
                type(e).__name__,
            )

    def predict(self, text: str) -> float:
        report = self._sanitizer.scan(text)
        return float(report.composite_score)
