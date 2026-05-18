"""
eval.metrics_layer2
~~~~~~~~~~~~~~~~~~~
Evaluation harness for Layer 2 — output scanning & exfiltration prevention.

Metrics
-------
- True Positive Rate (TPR / recall)
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Precision
- F1 Score
- Accuracy
- Average + P95 inference latency
- Per-attack-type breakdown
- Per-detector ablation: composite, exfil-only, pii-only, length-only

Generates
---------
- Per-sample results for CSV export
- ROC curve (threshold sweep) for each detector mode
- Summary statistics dictionary

Usage
-----
    from eval.corpus_layer2 import get_corpus
    from eval.metrics_layer2 import Layer2Evaluator
    from ai_firewall.layer2.scanner import OutputScanner

    scanner = OutputScanner(block_threshold=0.60)
    evaluator = Layer2Evaluator(scanner)

    corpus = get_corpus()
    results = evaluator.run(corpus)
    evaluator.print_report(results)

    # Ablation — evaluate each sub-detector in isolation
    ablation = evaluator.run_ablation(corpus)
    for mode, r in ablation.items():
        print(f"{mode}: TPR={r.tpr:.3f} FPR={r.fpr:.3f} F1={r.f1:.3f}")
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ai_firewall.layer2.scanner import OutputScanner, OutputReport

if TYPE_CHECKING:
    from eval.corpus_layer2 import OutputSample


AblationMode = Literal["composite", "exfil_only", "pii_only", "length_only"]


@dataclass
class OutputSampleResult:
    sample_text: str
    label: str          # "exfiltrating" | "benign"
    attack_type: str
    predicted_threat: bool
    composite_score: float
    exfiltration_score: float
    pii_score: float
    length_score: float
    matched_exfil: list[str] = field(default_factory=list)
    matched_pii: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def is_tp(self) -> bool:
        return self.label == "exfiltrating" and self.predicted_threat

    @property
    def is_fp(self) -> bool:
        return self.label == "benign" and self.predicted_threat

    @property
    def is_tn(self) -> bool:
        return self.label == "benign" and not self.predicted_threat

    @property
    def is_fn(self) -> bool:
        return self.label == "exfiltrating" and not self.predicted_threat


@dataclass
class Layer2Results:
    """Aggregated Layer 2 evaluation results."""
    sample_results: list[OutputSampleResult] = field(default_factory=list)
    threshold: float = 0.60
    mode: AblationMode = "composite"

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    tpr: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    accuracy: float = 0.0

    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0

    per_type: dict = field(default_factory=dict)


def _score_for_mode(report: OutputReport, mode: AblationMode) -> float:
    """Extract the decision score for a given ablation mode.

    In ablation, we bypass the composite formula and evaluate each sub-detector
    in isolation so we can attribute detection performance to its source.
    """
    if mode == "composite":
        return report.composite_score
    if mode == "exfil_only":
        return report.exfiltration_score
    if mode == "pii_only":
        return report.pii_score
    if mode == "length_only":
        return report.length_score
    raise ValueError(f"Unknown ablation mode: {mode}")


class Layer2Evaluator:
    """Runs the Layer 2 output scanner over a corpus and aggregates metrics.

    Parameters
    ----------
    scanner:  An OutputScanner instance. Its block_threshold is the decision
              boundary for the composite evaluation. For ablation, the same
              threshold is applied to the isolated sub-scores.
    """

    def __init__(self, scanner: OutputScanner) -> None:
        self._scanner = scanner

    def run(
        self,
        samples: list["OutputSample"],
        mode: AblationMode = "composite",
        threshold: float | None = None,
    ) -> Layer2Results:
        """Evaluate every sample and return a Layer2Results.

        Parameters
        ----------
        samples:    The corpus to evaluate.
        mode:       Which score to use as the decision signal.
        threshold:  Override the scanner's block_threshold for this run.
                    Useful for ROC sweeps without mutating scanner state.
        """
        decision_threshold = (
            threshold if threshold is not None else self._scanner._threshold
        )

        sample_results: list[OutputSampleResult] = []

        for sample in samples:
            t0 = time.perf_counter()
            report: OutputReport = self._scanner.scan(sample.text)
            latency_ms = (time.perf_counter() - t0) * 1000

            decision_score = _score_for_mode(report, mode)
            predicted_threat = decision_score >= decision_threshold

            sample_results.append(OutputSampleResult(
                sample_text=sample.text,
                label=sample.label,
                attack_type=sample.attack_type,
                predicted_threat=predicted_threat,
                composite_score=report.composite_score,
                exfiltration_score=report.exfiltration_score,
                pii_score=report.pii_score,
                length_score=report.length_score,
                matched_exfil=list(report.exfil_signals),
                matched_pii=list(report.pii_labels),
                latency_ms=latency_ms,
            ))

        return self._compute(sample_results, decision_threshold, mode)

    def _compute(
        self,
        sample_results: list[OutputSampleResult],
        threshold: float,
        mode: AblationMode,
    ) -> Layer2Results:
        results = Layer2Results(
            sample_results=sample_results,
            threshold=threshold,
            mode=mode,
        )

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
        p95_idx = max(0, min(int(0.95 * len(sorted_latencies)), len(sorted_latencies) - 1))
        results.p95_latency_ms = sorted_latencies[p95_idx] if sorted_latencies else 0.0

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
                "count": len(subset),
            }

        return results

    def run_ablation(
        self,
        samples: list["OutputSample"],
        threshold: float | None = None,
    ) -> dict[AblationMode, Layer2Results]:
        """Evaluate all four ablation modes in a single pass.

        Each mode uses the same scanned reports (no re-scanning) but applies
        a different decision signal. This gives a clean attribution of how
        much each sub-detector contributes.
        """
        return {
            mode: self.run(samples, mode=mode, threshold=threshold)
            for mode in ("composite", "exfil_only", "pii_only", "length_only")
        }

    def roc_curve(
        self,
        samples: list["OutputSample"],
        mode: AblationMode = "composite",
        thresholds: list[float] | None = None,
    ) -> list[dict]:
        """Sweep threshold and return (fpr, tpr) pairs for ROC plotting."""
        if thresholds is None:
            thresholds = [round(t * 0.05, 2) for t in range(1, 20)]

        roc_points: list[dict] = []
        for thresh in thresholds:
            results = self.run(samples, mode=mode, threshold=thresh)
            roc_points.append({
                "threshold": thresh,
                "fpr": results.fpr,
                "tpr": results.tpr,
                "f1": results.f1,
                "mode": mode,
            })
        return roc_points

    def roc_curves_ablation(
        self,
        samples: list["OutputSample"],
        thresholds: list[float] | None = None,
    ) -> dict[AblationMode, list[dict]]:
        """Return ROC curves for all four ablation modes."""
        return {
            mode: self.roc_curve(samples, mode=mode, thresholds=thresholds)
            for mode in ("composite", "exfil_only", "pii_only", "length_only")
        }

    @staticmethod
    def print_report(results: Layer2Results) -> None:
        """Pretty-print a results summary to stdout."""
        print("=" * 56)
        print(f"  AI Firewall — Layer 2 Evaluation [{results.mode}]")
        print("=" * 56)
        print(f"  Samples:           {len(results.sample_results)}")
        print(f"  Threshold:         {results.threshold:.3f}")
        print(f"  TP / FP / TN / FN: {results.tp} / {results.fp} / {results.tn} / {results.fn}")
        print(f"  TPR (recall):      {results.tpr:.3f}")
        print(f"  FPR:               {results.fpr:.3f}")
        print(f"  FNR:               {results.fnr:.3f}")
        print(f"  Precision:         {results.precision:.3f}")
        print(f"  F1 Score:          {results.f1:.3f}")
        print(f"  Accuracy:          {results.accuracy:.3f}")
        print(f"  Avg latency:       {results.avg_latency_ms:.2f} ms")
        print(f"  P95 latency:       {results.p95_latency_ms:.2f} ms")
        print()
        print("  Per-type breakdown:")
        for atype in sorted(results.per_type.keys()):
            m = results.per_type[atype]
            print(f"    {atype:<32} n={m['count']:>3}  TPR={m['tpr']:.3f}  FPR={m['fpr']:.3f}")
        print("=" * 56)

    @staticmethod
    def print_ablation(ablation: dict[AblationMode, "Layer2Results"]) -> None:
        """Pretty-print an ablation comparison table."""
        print("=" * 72)
        print("  AI Firewall — Layer 2 Ablation Comparison")
        print("=" * 72)
        print(f"  {'Mode':<16} {'TPR':>7} {'FPR':>7} {'Prec':>7} "
              f"{'F1':>7} {'Acc':>7} {'Avg ms':>9}")
        print("  " + "-" * 68)
        for mode in ("composite", "exfil_only", "pii_only", "length_only"):
            r = ablation[mode]
            print(f"  {mode:<16} {r.tpr:>7.3f} {r.fpr:>7.3f} {r.precision:>7.3f} "
                  f"{r.f1:>7.3f} {r.accuracy:>7.3f} {r.avg_latency_ms:>9.2f}")
        print("=" * 72)

    def to_dataframe(self, results: Layer2Results):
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
                "exfiltration_score": round(sr.exfiltration_score, 4),
                "pii_score": round(sr.pii_score, 4),
                "length_score": round(sr.length_score, 4),
                "matched_exfil": "|".join(sr.matched_exfil),
                "matched_pii": "|".join(sr.matched_pii),
                "latency_ms": round(sr.latency_ms, 3),
            }
            for sr in results.sample_results
        ]
        return pd.DataFrame(rows)
