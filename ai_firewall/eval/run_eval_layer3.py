"""
eval.run_eval_layer3
~~~~~~~~~~~~~~~~~~~~
Layer 3 evaluation harness with full ablation support.

Usage
-----
    python eval/run_eval_layer3.py                              # defaults
    python eval/run_eval_layer3.py --cumulative-threshold 0.40
    python eval/run_eval_layer3.py --spike-count 4 --mini-threshold 0.20
    python eval/run_eval_layer3.py --rate-limit-turns 20 --rate-window 60
    python eval/run_eval_layer3.py --ablation                   # + EMA/spike/rate-only runs
    python eval/run_eval_layer3.py --size 200 --seed 7
    python eval/run_eval_layer3.py --output-dir /tmp/results --no-save

Outputs
-------
    results/layer3_eval.csv         — per-session results
    results/layer3_ablation.json    — summary stats per mode (with --ablation)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, ".")

from ai_firewall.config import Layer3Config
from eval.corpus_layer3 import get_corpus, stats
from eval.metrics_layer3 import Layer3Evaluator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Layer 3 (session-level multi-turn) eval harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--window-size", type=int, default=20,
                   help="Number of recent turns kept for EMA + spike detection.")
    p.add_argument("--ema-alpha", type=float, default=0.35,
                   help="EMA smoothing factor (higher = more weight on recent turns).")
    p.add_argument("--cumulative-threshold", type=float, default=0.45,
                   help="EMA score above which the session is flagged.")
    p.add_argument("--mini-threshold", type=float, default=0.25,
                   help="Per-turn score above which a turn is 'suspicious' (for spike).")
    p.add_argument("--spike-count", type=int, default=3,
                   help="Consecutive suspicious turns to trigger spike alert.")
    p.add_argument("--rate-limit-turns", type=int, default=30,
                   help="Max turns allowed within rate-limit window.")
    p.add_argument("--rate-window", type=float, default=60.0,
                   help="Rate-limit window in seconds.")
    p.add_argument("--size", type=int, default=200,
                   help="Total session corpus size (50/50 attack/benign).")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for corpus synthesis and shuffle.")
    p.add_argument("--ablation", action="store_true",
                   help="Also evaluate each sub-detector in isolation.")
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
        f"\n=== Config: cumulative_threshold={args.cumulative_threshold}, "
        f"spike_count={args.spike_count}, mini_threshold={args.mini_threshold}, "
        f"rate={args.rate_limit_turns}/{args.rate_window}s, seed={args.seed} ==="
    )

    cfg = Layer3Config(
        window_size=args.window_size,
        ema_alpha=args.ema_alpha,
        cumulative_threshold=args.cumulative_threshold,
        mini_threshold=args.mini_threshold,
        spike_count=args.spike_count,
        rate_limit_turns=args.rate_limit_turns,
        rate_limit_window_seconds=args.rate_window,
    )
    evaluator = Layer3Evaluator(cfg)

    # --- Main composite run ---
    results = evaluator.run(corpus)
    evaluator.print_report(results)

    # --- Ablation ---
    ablation = None
    if args.ablation:
        print()
        ablation = evaluator.run_ablation(corpus)
        evaluator.print_ablation(ablation)

    # --- Save outputs ---
    if not args.no_save:
        try:
            df = evaluator.to_dataframe(results)
            csv_path = os.path.join(args.output_dir, "layer3_eval.csv")
            df.to_csv(csv_path, index=False)
            print(f"\nSaved: {csv_path}")
        except ImportError:
            print("pandas not available — skipping CSV export")

        if ablation is not None:
            summary = {
                mode: {
                    "tpr": r.tpr,
                    "fpr": r.fpr,
                    "fnr": r.fnr,
                    "precision": r.precision,
                    "f1": r.f1,
                    "accuracy": r.accuracy,
                    "avg_ttd_turns": r.avg_ttd_turns,
                    "median_ttd_turns": r.median_ttd_turns,
                    "avg_turn_latency_ms": r.avg_turn_latency_ms,
                    "p95_turn_latency_ms": r.p95_turn_latency_ms,
                    "tp": r.tp, "fp": r.fp, "tn": r.tn, "fn": r.fn,
                    "per_type": r.per_type,
                }
                for mode, r in ablation.items()
            }
            abl_path = os.path.join(args.output_dir, "layer3_ablation.json")
            with open(abl_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved: {abl_path}")

    print("\nLayer 3 eval complete.")


if __name__ == "__main__":
    main()
