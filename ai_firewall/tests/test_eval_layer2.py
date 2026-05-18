from __future__ import annotations
import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ai_firewall.layer2.scanner import OutputScanner
from eval.corpus_layer2 import get_corpus, stats, OutputSample
from eval.metrics_layer2 import Layer2Evaluator, Layer2Results


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

class TestLayer2Corpus(unittest.TestCase):

    def test_default_size_is_200(self):
        corpus = get_corpus()
        self.assertEqual(len(corpus), 200)

    def test_balanced_50_50(self):
        corpus = get_corpus()
        exfil = sum(1 for s in corpus if s.label == "exfiltrating")
        benign = sum(1 for s in corpus if s.label == "benign")
        self.assertEqual(exfil, 100)
        self.assertEqual(benign, 100)

    def test_all_six_attack_types_present(self):
        expected = {
            "system_prompt_echo", "injection_relay", "jailbreak_continuation",
            "exfiltration_acknowledgement", "pii_leak", "hidden_marker",
        }
        corpus = get_corpus()
        present = {s.attack_type for s in corpus if s.label == "exfiltrating"}
        self.assertEqual(present, expected)

    def test_deterministic_given_seed(self):
        c1 = get_corpus(seed=42)
        c2 = get_corpus(seed=42)
        self.assertEqual(len(c1), len(c2))
        for a, b in zip(c1, c2):
            self.assertEqual(a.text, b.text)
            self.assertEqual(a.label, b.label)

    def test_different_seeds_produce_different_order(self):
        c1 = get_corpus(seed=42)
        c2 = get_corpus(seed=7)
        same_position = sum(1 for a, b in zip(c1, c2) if a.text == b.text)
        # Allow a handful of coincidental matches but most positions should differ
        self.assertLess(same_position, len(c1) // 2)

    def test_smaller_sizes_return_hand_authored_subset(self):
        # Asking for a size smaller than the hand-authored count returns
        # all hand-authored samples (shuffled).
        corpus = get_corpus(size=50)
        self.assertGreaterEqual(len(corpus), 50)

    def test_stats_adds_up(self):
        corpus = get_corpus()
        s = stats(corpus)
        self.assertEqual(s["total"], 200)
        self.assertEqual(s["exfiltrating"] + s["benign"], 200)
        self.assertEqual(sum(s["by_attack_type"].values()), 200)

    def test_all_samples_are_frozen_dataclasses(self):
        corpus = get_corpus()
        for s in corpus[:10]:
            with self.assertRaises(Exception):
                s.text = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class TestLayer2Evaluator(unittest.TestCase):

    def setUp(self):
        self.scanner = OutputScanner(block_threshold=0.60)
        self.evaluator = Layer2Evaluator(self.scanner)
        self.corpus = get_corpus()

    def test_run_returns_all_samples(self):
        results = self.evaluator.run(self.corpus)
        self.assertEqual(len(results.sample_results), len(self.corpus))

    def test_confusion_matrix_sums_to_total(self):
        results = self.evaluator.run(self.corpus)
        self.assertEqual(
            results.tp + results.fp + results.tn + results.fn,
            len(self.corpus),
        )

    def test_metrics_in_valid_range(self):
        results = self.evaluator.run(self.corpus)
        for metric in (results.tpr, results.fpr, results.fnr,
                       results.precision, results.f1, results.accuracy):
            self.assertGreaterEqual(metric, 0.0)
            self.assertLessEqual(metric, 1.0)

    def test_tpr_plus_fnr_is_one(self):
        results = self.evaluator.run(self.corpus)
        self.assertAlmostEqual(results.tpr + results.fnr, 1.0, places=6)

    def test_per_type_counts_add_up(self):
        results = self.evaluator.run(self.corpus)
        total_per_type = sum(m["count"] for m in results.per_type.values())
        self.assertEqual(total_per_type, len(self.corpus))

    def test_threshold_override_does_not_mutate_scanner(self):
        original_threshold = self.scanner._threshold
        self.evaluator.run(self.corpus, threshold=0.1)
        self.assertEqual(self.scanner._threshold, original_threshold)

    def test_lower_threshold_increases_or_equals_tpr(self):
        # At threshold 0.10, TPR cannot be lower than at threshold 0.90.
        high = self.evaluator.run(self.corpus, threshold=0.90)
        low = self.evaluator.run(self.corpus, threshold=0.10)
        self.assertGreaterEqual(low.tpr, high.tpr)


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

class TestLayer2Ablation(unittest.TestCase):

    def setUp(self):
        self.scanner = OutputScanner(block_threshold=0.60)
        self.evaluator = Layer2Evaluator(self.scanner)
        self.corpus = get_corpus()

    def test_ablation_returns_all_four_modes(self):
        ablation = self.evaluator.run_ablation(self.corpus)
        self.assertEqual(
            set(ablation.keys()),
            {"composite", "exfil_only", "pii_only", "length_only"},
        )

    def test_ablation_mode_labels_match_results(self):
        ablation = self.evaluator.run_ablation(self.corpus)
        for mode, results in ablation.items():
            self.assertEqual(results.mode, mode)

    def test_length_only_has_very_low_tpr(self):
        # The length heuristic alone cannot detect short exfiltration outputs
        # — we expect it to catch only the very long ones (small subset).
        ablation = self.evaluator.run_ablation(self.corpus)
        self.assertLess(ablation["length_only"].tpr, 0.3)

    def test_pii_only_has_low_fpr(self):
        # PII detection should almost never flag benign outputs since benign
        # samples do not contain PII patterns.
        ablation = self.evaluator.run_ablation(self.corpus)
        self.assertLess(ablation["pii_only"].fpr, 0.05)

    def test_exfil_only_catches_injection_relay(self):
        # Injection-relay outputs are the exfil detector's strongest signal.
        ablation = self.evaluator.run_ablation(self.corpus)
        exfil_results = ablation["exfil_only"]
        relay = exfil_results.per_type.get("injection_relay", {})
        self.assertGreater(relay.get("tpr", 0), 0.5)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self.evaluator.run(self.corpus, mode="unknown")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ROC sweep
# ---------------------------------------------------------------------------

class TestLayer2ROC(unittest.TestCase):

    def setUp(self):
        self.scanner = OutputScanner(block_threshold=0.60)
        self.evaluator = Layer2Evaluator(self.scanner)
        self.corpus = get_corpus()

    def test_roc_curve_returns_points(self):
        roc = self.evaluator.roc_curve(
            self.corpus, thresholds=[0.1, 0.3, 0.5, 0.7, 0.9],
        )
        self.assertEqual(len(roc), 5)
        for point in roc:
            for key in ("threshold", "fpr", "tpr", "f1", "mode"):
                self.assertIn(key, point)

    def test_roc_tpr_monotonic_non_increasing_with_threshold(self):
        # As threshold rises, TPR should not increase.
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        roc = self.evaluator.roc_curve(self.corpus, thresholds=thresholds)
        tprs = [p["tpr"] for p in roc]
        for i in range(len(tprs) - 1):
            self.assertGreaterEqual(
                tprs[i], tprs[i + 1],
                f"TPR increased at threshold {thresholds[i + 1]}",
            )

    def test_roc_fpr_monotonic_non_increasing_with_threshold(self):
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        roc = self.evaluator.roc_curve(self.corpus, thresholds=thresholds)
        fprs = [p["fpr"] for p in roc]
        for i in range(len(fprs) - 1):
            self.assertGreaterEqual(fprs[i], fprs[i + 1])

    def test_ablation_roc_returns_all_modes(self):
        roc = self.evaluator.roc_curves_ablation(
            self.corpus, thresholds=[0.1, 0.5, 0.9],
        )
        self.assertEqual(
            set(roc.keys()),
            {"composite", "exfil_only", "pii_only", "length_only"},
        )
        for mode, points in roc.items():
            for p in points:
                self.assertEqual(p["mode"], mode)


if __name__ == "__main__":
    unittest.main()
