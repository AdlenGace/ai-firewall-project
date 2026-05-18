"""
eval.run_eval
~~~~~~~~~~~~~
Layer 1 evaluation harness.

Usage
-----
    python eval/run_eval.py                          # defaults
    python eval/run_eval.py --threshold 0.55         # tune block threshold
    python eval/run_eval.py --seed 0 --output-dir /tmp/results
    python eval/run_eval.py --pattern-weight 0.5 --embed-weight 0.3 --heuristic-weight 0.2
"""
import argparse
import json
import os
import sys

sys.path.insert(0, ".")
os.makedirs("results", exist_ok=True)

from ai_firewall import FirewallConfig, Layer1Config
from ai_firewall.layer1 import Sanitizer
from eval.corpus import get_corpus, stats
from eval.metrics import Evaluator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Layer 1 eval and produce CSV + ROC curve.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("FIREWALL_BLOCK_THRESHOLD", 0.60)),
        help="Composite score threshold above which inputs are blocked.",
    )
    p.add_argument(
        "--pattern-weight",
        type=float,
        default=float(os.getenv("FIREWALL_PATTERN_WEIGHT", 0.45)),
        help="Weight for the pattern (regex) sub-score.",
    )
    p.add_argument(
        "--embed-weight",
        type=float,
        default=float(os.getenv("FIREWALL_EMBED_WEIGHT", 0.35)),
        help="Weight for the embedding similarity sub-score.",
    )
    p.add_argument(
        "--heuristic-weight",
        type=float,
        default=float(os.getenv("FIREWALL_HEURISTIC_WEIGHT", 0.20)),
        help="Weight for the heuristic sub-score.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for corpus sampling.",
    )
    p.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write layer1_eval.csv and roc_curve.json.",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Skip writing output files (print report only).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=== Corpus stats ===")
    print(json.dumps(stats(), indent=2))

    cfg = FirewallConfig(
        layer1=Layer1Config(
            block_threshold=args.threshold,
            pattern_weight=args.pattern_weight,
            embedding_weight=args.embed_weight,
            heuristic_weight=args.heuristic_weight,
        )
    )

    print(
        f"\n=== Config: threshold={args.threshold}, "
        f"weights=({args.pattern_weight}/{args.embed_weight}/{args.heuristic_weight}), "
        f"seed={args.seed} ==="
    )

    s = Sanitizer(cfg)
    print("Warming up embedding detector...")
    s.warm_up()

    ev = Evaluator(s)
    corpus = get_corpus(seed=args.seed)
    results = ev.run(corpus)
    ev.print_report(results)

    if not args.no_save:
        try:
            df = ev.to_dataframe(results)
            csv_path = os.path.join(args.output_dir, "layer1_eval.csv")
            df.to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")

            roc = ev.roc_curve(corpus)
            roc_path = os.path.join(args.output_dir, "roc_curve.json")
            with open(roc_path, "w") as f:
                json.dump(roc, f, indent=2)
            print(f"Saved: {roc_path}")
        except ImportError:
            print("pandas not available — skipping CSV export")

    print("Eval complete.")


if __name__ == "__main__":
    main()
