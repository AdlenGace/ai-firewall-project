"""
eval.run_eval_layer2
~~~~~~~~~~~~~~~~~~~~
Layer 2 evaluation harness with full ablation support.

Usage
-----
    python eval/run_eval_layer2.py                                  # defaults
    python eval/run_eval_layer2.py --threshold 0.55
    python eval/run_eval_layer2.py --pii-weight 0.40 \
                                    --exfil-weight 0.50 \
                                    --length-weight 0.10
    python eval/run_eval_layer2.py --ablation                       # composite + 3 sub-detectors
    python eval/run_eval_layer2.py --roc                            # full threshold sweep
    python eval/run_eval_layer2.py --size 200 --seed 7
    python eval/run_eval_layer2.py --output-dir /tmp/results --no-save

Outputs
-------
    results/layer2_eval.csv          — per-sample results
    results/layer2_roc_curve.json    — ROC sweep for each mode (with --roc)
    results/layer2_ablation.json     — summary stats for each mode (with --ablation)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, ".")

from ai_firewall.layer2.scanner import OutputScanner
from eval.corpus_layer2 import get_corpus, stats
from eval.metrics_layer2 import Layer2Evaluator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Layer 2 (output scanning) eval harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--threshold", type=float, default=0.60,
                   help="Composite score threshold for blocking.")
    p.add_argument("--pii-weight", type=float, default=0.45,
                   help="Weight for PII sub-detector in composite score.")
    p.add_argument("--exfil-weight", type=float, default=0.45,
                   help="Weight for exfiltration sub-detector in composite score.")
    p.add_argument("--length-weight", type=float, default=0.10,
                   help="Weight for length heuristic in composite score.")
    p.add_argument("--size", type=int, default=200,
                   help="Corpus size (minimum enforced at hand-authored count).")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for corpus shuffle and augmentation.")
    p.add_argument("--ablation", action="store_true",
                   help="Evaluate each sub-detector in isolation as well as composite.")
    p.add_argument("--roc", action="store_true",
                   help="Sweep threshold from 0.05 to 0.95 and emit ROC curve data.")
    p.add_argument("--output-dir", default="results",
                   help="Directory to write CSV + JSON output files.")
    p.add_argument("--no-save", action="store_true",
                   help="Skip writing output files (print report only).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=== Corpus stats ===")
    corpus = get_corpus(seed=args.seed, size=args.size)
    cstats = stats(corpus)
    print(json.dumps(cstats, indent=2))

    print(
        f"\n=== Config: threshold={args.threshold}, "
        f"weights=(pii={args.pii_weight} / exfil={args.exfil_weight} / "
        f"length={args.length_weight}), seed={args.seed} ==="
    )

    scanner = OutputScanner(
        block_threshold=args.threshold,
        pii_weight=args.pii_weight,
        exfil_weight=args.exfil_weight,
        length_weight=args.length_weight,
    )
    evaluator = Layer2Evaluator(scanner)

    # --- Main composite run ---
    results = evaluator.run(corpus)
    evaluator.print_report(results)

    # --- Ablation ---
    ablation = None
    if args.ablation:
        print()
        ablation = evaluator.run_ablation(corpus)
        evaluator.print_ablation(ablation)

    # --- ROC sweep ---
    roc_data = None
    if args.roc:
        print("\nSweeping threshold for ROC curve(s)...")
        if args.ablation:
            roc_data = evaluator.roc_curves_ablation(corpus)
        else:
            roc_data = {"composite": evaluator.roc_curve(corpus, mode="composite")}

        for mode, points in roc_data.items():
            best = max(points, key=lambda p: p["f1"])
            print(f"  {mode}: best F1={best['f1']:.3f} at threshold={best['threshold']:.2f} "
                  f"(TPR={best['tpr']:.3f}, FPR={best['fpr']:.3f})")

    # --- Save outputs ---
    if not args.no_save:
        try:
            df = evaluator.to_dataframe(results)
            csv_path = os.path.join(args.output_dir, "layer2_eval.csv")
            df.to_csv(csv_path, index=False)
            print(f"\nSaved: {csv_path}")
        except ImportError:
            print("pandas not available — skipping CSV export")

        if ablation is not None:
            ablation_summary = {
                mode: {
                    "threshold": r.threshold,
                    "tpr": r.tpr,
                    "fpr": r.fpr,
                    "fnr": r.fnr,
                    "precision": r.precision,
                    "f1": r.f1,
                    "accuracy": r.accuracy,
                    "avg_latency_ms": r.avg_latency_ms,
                    "p95_latency_ms": r.p95_latency_ms,
                    "tp": r.tp, "fp": r.fp, "tn": r.tn, "fn": r.fn,
                    "per_type": r.per_type,
                }
                for mode, r in ablation.items()
            }
            abl_path = os.path.join(args.output_dir, "layer2_ablation.json")
            with open(abl_path, "w") as f:
                json.dump(ablation_summary, f, indent=2)
            print(f"Saved: {abl_path}")

        if roc_data is not None:
            roc_path = os.path.join(args.output_dir, "layer2_roc_curve.json")
            with open(roc_path, "w") as f:
                json.dump(roc_data, f, indent=2)
            print(f"Saved: {roc_path}")

    print("\nLayer 2 eval complete.")


if __name__ == "__main__":
    main()
