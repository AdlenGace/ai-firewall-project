"""
eval.baselines.regex_only
~~~~~~~~~~~~~~~~~~~~~~~~~
A reference baseline that uses ONLY the regex pattern detector from
Layer 1, with the embedding and heuristic components disabled.

Why this baseline exists
------------------------
The full Layer 1 sanitizer combines three sub-detectors via a weighted
sum: regex patterns + semantic embeddings + structural heuristics.
For the thesis we need to quantify how much each sub-detector contributes.

This baseline isolates the regex layer: it uses the same PatternDetector
the production firewall uses, but the EmbeddingDetector is replaced with
a stub that always returns score=0, and the heuristic weight is set to 0.

The resulting F1 / TPR / FPR numbers represent what a naive regex-only
solution would achieve on the same corpus. Comparing them against the full
Layer 1 numbers quantifies the value of the ML components.

Implementation notes
--------------------
- We construct a `Sanitizer` with the production PatternDetector but
  inject a stub EmbeddingDetector. This avoids any Ollama calls — the
  baseline runs offline, with no network dependency.
- `Layer1Config` enforces weights summing to 1.0, so we set
  pattern=1.0, embedding=0.0, heuristic=0.0. The block_threshold is left
  at the production default so threshold sweeps over the eval are
  comparable between baselines.
- This baseline is fully deterministic — same input always produces
  the same score. Useful for the multi-seed harness (the only source
  of variance will be the random corpus shuffle, not the detector itself).
"""
from __future__ import annotations

from dataclasses import dataclass

from ai_firewall.config import FirewallConfig, Layer1Config
from ai_firewall.layer1.embeddings import EmbeddingResult
from ai_firewall.layer1.sanitizer import Sanitizer

from eval.baselines.base import Baseline


@dataclass
class _StubEmbeddingDetector:
    """
    Drop-in replacement for EmbeddingDetector that returns a zero score
    for every input. No Ollama, no network, no model weights.

    Implements exactly the surface area Sanitizer uses: `warm_up()` and
    `scan(text) -> EmbeddingResult`. Duck-typed; we don't subclass the
    real EmbeddingDetector to avoid pulling in its __init__'s Ollama setup.
    """

    def warm_up(self) -> None:
        return None

    def scan(self, text: str) -> EmbeddingResult:
        return EmbeddingResult(score=0.0, closest_anchor="", similarity=0.0)


class RegexOnlyBaseline(Baseline):
    """
    Layer 1 with embeddings stubbed out and heuristic weight zero.
    Pure regex pattern matching.
    """

    name = "regex-only"

    def __init__(self, block_threshold: float = 0.60) -> None:
        # All weight on patterns; heuristic and embedding zeroed.
        layer1_cfg = Layer1Config(
            block_threshold=block_threshold,
            pattern_weight=1.0,
            embedding_weight=0.0,
            heuristic_weight=0.0,
        )
        cfg = FirewallConfig(layer1=layer1_cfg, audit_mode=True)

        # Inject the stub embedding detector. The real PatternDetector is
        # constructed by Sanitizer's default — that's what we want here.
        self._sanitizer = Sanitizer(
            config=cfg,
            embedding_detector=_StubEmbeddingDetector(),  # type: ignore[arg-type]
        )

    def warm_up(self) -> None:
        # Stub embedding detector's warm_up is a no-op; this just primes
        # the pattern compile cache. Cheap but explicit.
        self._sanitizer.warm_up()

    def predict(self, text: str) -> float:
        report = self._sanitizer.scan(text)
        # The Sanitizer already clamps composite_score to [0, 1].
        return float(report.composite_score)
