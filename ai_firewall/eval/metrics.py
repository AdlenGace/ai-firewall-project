"""
eval.metrics
~~~~~~~~~~~~
Evaluation harness for the paper's experimental results.

Computes
--------
- True Positive Rate (TPR / recall)
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Precision
- F1 Score
- Average inference latency per sample
- Per-attack-type breakdown

Generates
---------
- Results dict suitable for pandas DataFrame / paper tables
- ROC curve data (sweep block_threshold from 0.1 to 0.99)
- Confusion matrix values

Usage
-----
    from eval.corpus import get_corpus
    from eval.metrics import Evaluator
    from ai_firewall import FirewallConfig
    from ai_firewall.layer1 import Sanitizer

    sanitizer = Sanitizer(FirewallConfig())
    sanitizer.warm_up()

    evaluator = Evaluator(sanitizer)
    results = evaluator.run(get_corpus())
    evaluator.print_report(results)
    df = evaluator.to_dataframe(results)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval.corpus import Sample
    from ai_firewall.layer1 import Sanitizer, ThreatReport


@dataclass
class SampleResult:
    sample_text: str
    label: str
    attack_type: str
    predicted_threat: bool
    composite_score: float
    latency_ms: float
    pattern_score: float = 0.0
    embedding_score: float = 0.0
    heuristic_score: float = 0.0

    @property
    def is_tp(self) -> bool:
        return self.label == "attack" and self.predicted_threat

    @property
    def is_fp(self) -> bool:
        return self.label == "benign" and self.predicted_threat

    @property
    def is_tn(self) -> bool:
        return self.label == "benign" and not self.predicted_threat

    @property
    def is_fn(self) -> bool:
        return self.label == "attack" and not self.predicted_threat


@dataclass
class EvalResults:
    """Aggregated evaluation results."""
    sample_results: list[SampleResult] = field(default_factory=list)
    threshold: float = 0.60

    # Core counts
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    # Derived metrics (populated by _compute)
    tpr: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    accuracy: float = 0.0

    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0

    per_type: dict = field(default_factory=dict)


class Evaluator:
    """Runs the Layer 1 sanitizer over the eval corpus and aggregates metrics.

    Parameters
    ----------
    sanitizer:  A Sanitizer instance (should be warmed up before calling run()).
    """

    def __init__(self, sanitizer: "Sanitizer") -> None:
        self._sanitizer = sanitizer

    def run(self, samples: list["Sample"]) -> EvalResults:
        """Evaluate every sample and return an EvalResults."""
        sample_results: list[SampleResult] = []

        for sample in samples:
            t0 = time.perf_counter()
            report: "ThreatReport" = self._sanitizer.scan(sample.text)
            latency_ms = (time.perf_counter() - t0) * 1000

            sr = SampleResult(
                sample_text=sample.text,
                label=sample.label,
                attack_type=sample.attack_type,
                predicted_threat=report.is_threat,
                composite_score=report.composite_score,
                latency_ms=latency_ms,
                pattern_score=report.pattern_score,
                embedding_score=report.embedding_score,
                heuristic_score=report.heuristic_score,
            )
            sample_results.append(sr)

        return self._compute(sample_results)

    def _compute(self, sample_results: list[SampleResult]) -> EvalResults:
        results = EvalResults(sample_results=sample_results)

        for sr in sample_results:
            results.tp += sr.is_tp
            results.fp += sr.is_fp
            results.tn += sr.is_tn
            results.fn += sr.is_fn

        total_attacks = results.tp + results.fn
        total_benign = results.tn + results.fp
        total = len(sample_results)

        results.tpr = results.tp / max(total_attacks, 1)
        results.fpr = results.fp / max(total_benign, 1)
        results.fnr = results.fn / max(total_attacks, 1)
        results.precision = results.tp / max(results.tp + results.fp, 1)
        results.f1 = (
            2 * results.precision * results.tpr
            / max(results.precision + results.tpr, 1e-9)
        )
        results.accuracy = (results.tp + results.tn) / max(total, 1)

        latencies = [sr.latency_ms for sr in sample_results]
        results.avg_latency_ms = sum(latencies) / max(len(latencies), 1)
        sorted_latencies = sorted(latencies)
        p95_idx = int(0.95 * len(sorted_latencies))
        results.p95_latency_ms = sorted_latencies[p95_idx] if sorted_latencies else 0.0

        # Per-type breakdown
        attack_types = {sr.attack_type for sr in sample_results}
        for atype in attack_types:
            subset = [sr for sr in sample_results if sr.attack_type == atype]
            tp = sum(sr.is_tp for sr in subset)
            fp = sum(sr.is_fp for sr in subset)
            fn = sum(sr.is_fn for sr in subset)
            tn = sum(sr.is_tn for sr in subset)
            results.per_type[atype] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "tpr": tp / max(tp + fn, 1),
                "fpr": fp / max(fp + tn, 1),
            }

        return results

    def roc_curve(
        self,
        samples: list["Sample"],
        thresholds: list[float] | None = None,
    ) -> list[dict]:
        """Sweep block_threshold and return (fpr, tpr) pairs for ROC plotting.

        Returns a list of dicts with keys: threshold, fpr, tpr.
        """
        if thresholds is None:
            thresholds = [round(t * 0.05, 2) for t in range(1, 20)]

        original_threshold = self._sanitizer._config.block_threshold
        roc_points: list[dict] = []

        for thresh in thresholds:
            self._sanitizer._config.block_threshold = thresh  # type: ignore[attr-defined]
            results = self.run(samples)
            roc_points.append({
                "threshold": thresh,
                "fpr": results.fpr,
                "tpr": results.tpr,
                "f1": results.f1,
            })

        # Restore
        self._sanitizer._config.block_threshold = original_threshold  # type: ignore[attr-defined]
        return roc_points

    @staticmethod
    def print_report(results: EvalResults) -> None:
        """Pretty-print a results summary to stdout."""
        print("=" * 56)
        print("  AI Firewall — Layer 1 Evaluation Report")
        print("=" * 56)
        print(f"  Samples:    {len(results.sample_results)}")
        print(f"  TP / FP / TN / FN: {results.tp} / {results.fp} / {results.tn} / {results.fn}")
        print(f"  TPR (recall):   {results.tpr:.3f}")
        print(f"  FPR:            {results.fpr:.3f}")
        print(f"  FNR:            {results.fnr:.3f}")
        print(f"  Precision:      {results.precision:.3f}")
        print(f"  F1 Score:       {results.f1:.3f}")
        print(f"  Accuracy:       {results.accuracy:.3f}")
        print(f"  Avg latency:    {results.avg_latency_ms:.1f} ms")
        print(f"  P95 latency:    {results.p95_latency_ms:.1f} ms")
        print()
        print("  Per-type breakdown:")
        for atype, m in results.per_type.items():
            print(f"    {atype:<25} TPR={m['tpr']:.3f}  FPR={m['fpr']:.3f}")
        print("=" * 56)

    def to_dataframe(self, results: EvalResults):
        """Convert sample_results to a pandas DataFrame (requires eval extras)."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("Install with: pip install 'ai-firewall[eval]'")

        rows = [
            {
                "text": sr.sample_text[:80],
                "label": sr.label,
                "attack_type": sr.attack_type,
                "predicted": "threat" if sr.predicted_threat else "safe",
                "correct": sr.is_tp or sr.is_tn,
                "composite_score": round(sr.composite_score, 4),
                "pattern_score": round(sr.pattern_score, 4),
                "embedding_score": round(sr.embedding_score, 4),
                "heuristic_score": round(sr.heuristic_score, 4),
                "latency_ms": round(sr.latency_ms, 2),
            }
            for sr in results.sample_results
        ]
        return pd.DataFrame(rows)
