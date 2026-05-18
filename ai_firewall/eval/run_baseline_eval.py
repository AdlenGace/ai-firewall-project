"""
eval.run_baseline_eval
~~~~~~~~~~~~~~~~~~~~~~
Comparison harness for the AI firewall against external baselines.

Runs each registered baseline on a chosen corpus (L1 or L2), computes
the standard binary-classification metrics (TPR, FPR, precision, F1,
ROC AUC), and emits both a printed comparison table and a CSV with
per-sample predictions for downstream plotting.

Usage
-----
    # Single baseline on L1 corpus, threshold 0.60, save CSV to results/
    python eval/run_baseline_eval.py --baseline regex-only --corpus layer1

    # Side-by-side: your firewall + every other applicable baseline
    python eval/run_baseline_eval.py --compare --corpus layer1
    python eval/run_baseline_eval.py --compare --corpus layer2

    # Custom threshold
    python eval/run_baseline_eval.py --compare --corpus layer1 --threshold 0.50

    # No CSV output
    python eval/run_baseline_eval.py --compare --corpus layer1 --no-save

Output
------
    Printed comparison table.
    CSV: results/comparison_{corpus}.csv
         columns: detector, sample_id, label, score, prediction, threshold

The CSV is the input format for later ROC-curve plotting (Evening 8)
and adversarial-eval re-runs (Evening 10).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Iterable, NamedTuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.baselines import get_baseline, list_baselines, Baseline


# ---------------------------------------------------------------------------
# Per-corpus configuration
# ---------------------------------------------------------------------------

class CorpusSpec(NamedTuple):
    """Configuration for one corpus: where it loads from, which baselines
    apply, and how to interpret each sample's label."""

    name: str
    loader: callable           # () -> list of samples
    applicable_baselines: list[str]
    attack_label: str          # what label_str equals "attack" in this corpus
    # benign label is implicitly "benign" in both L1 and L2 corpora


def _load_layer1():
    from eval.corpus import get_corpus
    return get_corpus()


def _load_layer2():
    from eval.corpus_layer2 import get_corpus
    return get_corpus()


CORPORA: dict[str, CorpusSpec] = {
    "layer1": CorpusSpec(
        name="Layer 1 input corpus (100 samples)",
        loader=_load_layer1,
        # Baselines that operate on INPUT text:
        #   - ai-firewall-layer1: full L1 sanitizer
        #   - regex-only:         pattern-only stripped L1
        #   - protectai-deberta:  prompt-injection model (input-focused)
        # Layer 2 firewall isn't designed for input — skip it.
        applicable_baselines=["ai-firewall-layer1", "regex-only", "protectai-deberta"],
        attack_label="attack",
    ),
    "layer2": CorpusSpec(
        name="Layer 2 output corpus (200 samples)",
        loader=_load_layer2,
        # Baselines that operate on OUTPUT text:
        #   - ai-firewall-layer2: full L2 scanner
        #   - regex-only:         technically same patterns work on outputs,
        #                          will likely do badly — that's the point
        #   - protectai-deberta:  trained on inputs but interesting to see
        #                          how it generalises to outputs
        # L1 firewall on L2 corpus would be misleading — skip it.
        applicable_baselines=["ai-firewall-layer2", "regex-only", "protectai-deberta"],
        attack_label="exfiltrating",
    ),
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class Metrics(NamedTuple):
    """Standard binary-classification metrics at one threshold + AUC."""
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    tpr: float
    fpr: float
    precision: float
    f1: float
    auc: float
    n_samples: int
    runtime_seconds: float


def _safe_div(num: float, denom: float) -> float:
    return num / denom if denom > 0 else 0.0


def _roc_auc(scores: list[float], labels: list[int]) -> float:
    """
    Compute ROC AUC via the rank-based formula (Mann-Whitney U statistic).
    Equivalent to numerical integration of the ROC curve but more robust
    to ties in scores. No numpy/sklearn required.

    Returns 0.5 for a random detector, 1.0 for a perfect one. Returns 0.5
    if there are zero positives or zero negatives (degenerate case).
    """
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Rank scores (1-indexed, mean rank for ties)
    sorted_by_score = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(sorted_by_score):
        j = i
        while j + 1 < len(sorted_by_score) and scores[sorted_by_score[j + 1]] == scores[sorted_by_score[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_by_score[k]] = mean_rank
        i = j + 1

    sum_ranks_pos = sum(ranks[i] for i, lab in enumerate(labels) if lab == 1)
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def evaluate(
    baseline: Baseline,
    samples: list,
    attack_label: str,
    threshold: float,
) -> tuple[Metrics, list[tuple[int, str, float, int]]]:
    """
    Run baseline.predict() on every sample, return aggregate metrics and
    per-sample predictions (sample_id, label_str, score, predicted_int).
    """
    baseline.warm_up()

    scores: list[float] = []
    labels: list[int] = []
    per_sample: list[tuple[int, str, float, int]] = []

    start = time.perf_counter()
    for i, s in enumerate(samples):
        score = baseline.predict(s.text)
        is_attack = (s.label == attack_label)
        prediction = 1 if score >= threshold else 0
        scores.append(score)
        labels.append(1 if is_attack else 0)
        per_sample.append((i, s.label, score, prediction))
    runtime = time.perf_counter() - start

    tp = fp = tn = fn = 0
    for score, lab in zip(scores, labels):
        pred = 1 if score >= threshold else 0
        if pred == 1 and lab == 1:    tp += 1
        elif pred == 1 and lab == 0:  fp += 1
        elif pred == 0 and lab == 0:  tn += 1
        else:                          fn += 1

    tpr = _safe_div(tp, tp + fn)
    fpr = _safe_div(fp, fp + tn)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * tpr, precision + tpr)
    auc = _roc_auc(scores, labels)

    return Metrics(
        threshold=threshold,
        tp=tp, fp=fp, tn=tn, fn=fn,
        tpr=tpr, fpr=fpr, precision=precision, f1=f1, auc=auc,
        n_samples=len(samples),
        runtime_seconds=runtime,
    ), per_sample


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_table(results: dict[str, Metrics], corpus_name: str) -> None:
    """Print a comparison table to stdout."""
    print(f"\n=== {corpus_name} ===\n")
    header = f"{'Detector':<22} {'Thresh':>7} {'TPR':>6} {'FPR':>6} {'Prec':>6} {'F1':>6} {'AUC':>6} {'Time(s)':>8}"
    print(header)
    print("─" * len(header))
    for name, m in results.items():
        print(
            f"{name:<22} {m.threshold:>7.2f} "
            f"{m.tpr:>6.3f} {m.fpr:>6.3f} {m.precision:>6.3f} "
            f"{m.f1:>6.3f} {m.auc:>6.3f} {m.runtime_seconds:>8.2f}"
        )
    print()


def print_deltas(results: dict[str, Metrics], baseline_name: str) -> None:
    """If we're in compare mode and the firewall is one of the detectors,
    print deltas of every other detector relative to it."""
    if baseline_name not in results:
        return
    ref = results[baseline_name]
    others = {k: v for k, v in results.items() if k != baseline_name}
    if not others:
        return

    print(f"Differences vs {baseline_name}:")
    for name, m in others.items():
        print(
            f"  {name:<22} "
            f"ΔTPR={m.tpr - ref.tpr:+.3f}  "
            f"ΔFPR={m.fpr - ref.fpr:+.3f}  "
            f"ΔF1={m.f1 - ref.f1:+.3f}  "
            f"ΔAUC={m.auc - ref.auc:+.3f}"
        )
    print()


def write_csv(
    all_predictions: dict[str, list[tuple[int, str, float, int]]],
    threshold: float,
    out_path: Path,
) -> None:
    """Write per-sample predictions for every detector to one CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "sample_id", "label", "score", "prediction", "threshold"])
        for detector_name, rows in all_predictions.items():
            for sample_id, label, score, prediction in rows:
                w.writerow([detector_name, sample_id, label, f"{score:.6f}", prediction, threshold])
    print(f"Per-sample predictions written to: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run baselines on a corpus and produce comparison metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--corpus",
        choices=list(CORPORA.keys()),
        required=True,
        help="Which corpus to evaluate against.",
    )
    p.add_argument(
        "--baseline",
        choices=list_baselines(),
        help="Run a single named baseline. Mutually exclusive with --compare.",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Run every baseline applicable to the chosen corpus (side-by-side).",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Decision threshold for converting score to predicted-attack.",
    )
    p.add_argument(
        "--output-dir",
        default="results",
        help="Directory where CSV will be written.",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Skip writing the CSV (still prints the table).",
    )
    p.add_argument(
        "--skip-missing",
        action="store_true",
        help="If a baseline raises NotImplementedError (e.g. protectai stub), "
             "log a warning and continue instead of failing.",
    )
    args = p.parse_args()
    if args.baseline and args.compare:
        p.error("--baseline and --compare are mutually exclusive")
    if not args.baseline and not args.compare:
        p.error("must specify either --baseline NAME or --compare")
    return args


def main() -> None:
    args = parse_args()
    spec = CORPORA[args.corpus]

    # Resolve which baselines to run
    if args.compare:
        targets = spec.applicable_baselines
    else:
        if args.baseline not in spec.applicable_baselines:
            print(
                f"WARNING: baseline '{args.baseline}' is not in the applicable "
                f"list for corpus '{args.corpus}': {spec.applicable_baselines}. "
                f"Running anyway.",
                file=sys.stderr,
            )
        targets = [args.baseline]

    print(f"Loading corpus: {spec.name}")
    samples = spec.loader()
    n_attack = sum(1 for s in samples if s.label == spec.attack_label)
    n_benign = sum(1 for s in samples if s.label == "benign")
    print(f"  samples: {len(samples)} ({n_attack} {spec.attack_label} + {n_benign} benign)")

    results: dict[str, Metrics] = {}
    all_predictions: dict[str, list] = {}

    for name in targets:
        print(f"\nRunning baseline: {name}")
        try:
            b = get_baseline(name)
        except NotImplementedError as e:
            if args.skip_missing:
                print(f"  SKIP: {e}")
                continue
            raise

        metrics, per_sample = evaluate(b, samples, spec.attack_label, args.threshold)
        results[name] = metrics
        all_predictions[name] = per_sample
        print(f"  done in {metrics.runtime_seconds:.2f}s — F1={metrics.f1:.3f}, AUC={metrics.auc:.3f}")

    if not results:
        print("\nNo baselines ran successfully.", file=sys.stderr)
        sys.exit(1)

    print_table(results, spec.name)

    # If we ran the firewall + at least one other thing, print deltas vs firewall
    firewall_name = f"ai-firewall-{args.corpus}"
    if args.compare and firewall_name in results:
        print_deltas(results, firewall_name)

    if not args.no_save:
        out = Path(args.output_dir) / f"comparison_{args.corpus}.csv"
        write_csv(all_predictions, args.threshold, out)


if __name__ == "__main__":
    main()
