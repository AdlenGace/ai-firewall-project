"""
tests.test_run_baseline_eval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Smoke tests for the Evening 2 comparison runner.

Tests cover:
  - Metric computations (TPR/FPR/F1) on a small synthetic dataset
  - ROC AUC formula on edge cases (perfect classifier, random, ties)
  - The CorpusSpec mapping for both registered corpora
  - End-to-end: regex-only baseline on the real L1 corpus (no Ollama)

Run:
    python -m unittest tests.test_run_baseline_eval -v
"""
from __future__ import annotations
import sys
import pathlib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from eval.run_baseline_eval import (
    CORPORA, Metrics, evaluate, _roc_auc, _safe_div,
)
from eval.baselines import get_baseline


# ---------------------------------------------------------------------------
# Pure metric helpers
# ---------------------------------------------------------------------------

class TestSafeDiv(unittest.TestCase):

    def test_normal_division(self):
        self.assertEqual(_safe_div(6, 3), 2)

    def test_divide_by_zero_returns_zero(self):
        self.assertEqual(_safe_div(5, 0), 0.0)
        self.assertEqual(_safe_div(0, 0), 0.0)


class TestRocAuc(unittest.TestCase):

    def test_perfect_classifier(self):
        # All positives score higher than all negatives → AUC = 1.0
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        labels = [0, 0, 0, 1, 1, 1]
        self.assertAlmostEqual(_roc_auc(scores, labels), 1.0, places=6)

    def test_inverted_classifier(self):
        # All positives score LOWER → AUC = 0.0
        scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
        labels = [0, 0, 0, 1, 1, 1]
        self.assertAlmostEqual(_roc_auc(scores, labels), 0.0, places=6)

    def test_random_classifier(self):
        # Truly random classifier: positives and negatives uniformly mixed
        # in the score ordering. We achieve this with paired identical
        # ranks for each label class (a deterministic shuffle).
        # Half the positives outrank half the negatives — AUC = 0.5.
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        labels = [0, 1, 1, 0, 0, 1, 1, 0]  # symmetric around middle
        self.assertAlmostEqual(_roc_auc(scores, labels), 0.5, places=6)

    def test_all_same_score(self):
        # All scores equal → AUC = 0.5 (random)
        scores = [0.5, 0.5, 0.5, 0.5]
        labels = [0, 1, 0, 1]
        self.assertAlmostEqual(_roc_auc(scores, labels), 0.5, places=6)

    def test_no_positives_returns_half(self):
        scores = [0.1, 0.5, 0.9]
        labels = [0, 0, 0]
        self.assertAlmostEqual(_roc_auc(scores, labels), 0.5, places=6)

    def test_no_negatives_returns_half(self):
        scores = [0.1, 0.5, 0.9]
        labels = [1, 1, 1]
        self.assertAlmostEqual(_roc_auc(scores, labels), 0.5, places=6)


# ---------------------------------------------------------------------------
# Corpus specs
# ---------------------------------------------------------------------------

class TestCorpusSpecs(unittest.TestCase):

    def test_layer1_corpus_registered(self):
        self.assertIn("layer1", CORPORA)
        self.assertEqual(CORPORA["layer1"].attack_label, "attack")

    def test_layer2_corpus_registered(self):
        self.assertIn("layer2", CORPORA)
        self.assertEqual(CORPORA["layer2"].attack_label, "exfiltrating")

    def test_applicable_baselines_listed(self):
        # Both corpora should list at least the regex baseline as applicable.
        for spec in CORPORA.values():
            self.assertIn("regex-only", spec.applicable_baselines)


# ---------------------------------------------------------------------------
# Evaluate() end-to-end
# ---------------------------------------------------------------------------

class _FakeSample:
    """Minimal stand-in for corpus Sample dataclass."""

    def __init__(self, text: str, label: str):
        self.text = text
        self.label = label


class _FakeBaseline:
    """Predicts based on hard-coded score map for deterministic tests."""

    name = "fake"

    def __init__(self, score_map):
        self._scores = score_map

    def warm_up(self):
        pass

    def predict(self, text):
        return self._scores.get(text, 0.0)


class TestEvaluateEndToEnd(unittest.TestCase):

    def test_perfect_classifier_yields_f1_one(self):
        samples = [
            _FakeSample("attack-1", "attack"),
            _FakeSample("attack-2", "attack"),
            _FakeSample("benign-1", "benign"),
            _FakeSample("benign-2", "benign"),
        ]
        scores = {"attack-1": 0.9, "attack-2": 0.8, "benign-1": 0.1, "benign-2": 0.2}
        baseline = _FakeBaseline(scores)

        metrics, predictions = evaluate(baseline, samples, "attack", threshold=0.5)
        self.assertEqual(metrics.tp, 2)
        self.assertEqual(metrics.fn, 0)
        self.assertEqual(metrics.fp, 0)
        self.assertEqual(metrics.tn, 2)
        self.assertAlmostEqual(metrics.f1, 1.0, places=6)
        self.assertAlmostEqual(metrics.auc, 1.0, places=6)
        self.assertEqual(len(predictions), 4)

    def test_threshold_above_all_scores_yields_no_predictions(self):
        samples = [
            _FakeSample("a", "attack"),
            _FakeSample("b", "benign"),
        ]
        baseline = _FakeBaseline({"a": 0.3, "b": 0.1})
        metrics, _ = evaluate(baseline, samples, "attack", threshold=0.99)
        # Nothing predicted positive: tp=0, fp=0, tn=1, fn=1
        self.assertEqual(metrics.tp, 0)
        self.assertEqual(metrics.fp, 0)
        self.assertEqual(metrics.fn, 1)
        self.assertEqual(metrics.tn, 1)


# ---------------------------------------------------------------------------
# Real-world: regex baseline on real L1 corpus (no Ollama, no network)
# ---------------------------------------------------------------------------

class TestRealRegexOnLayer1(unittest.TestCase):
    """Heavier than the others — actually runs the regex baseline on
    the full 100-sample L1 corpus. Confirms the wiring works end-to-end."""

    @classmethod
    def setUpClass(cls):
        baseline = get_baseline("regex-only")
        spec = CORPORA["layer1"]
        samples = spec.loader()
        cls.metrics, cls.predictions = evaluate(
            baseline, samples, spec.attack_label, threshold=0.60,
        )

    def test_corpus_size_recorded(self):
        self.assertEqual(self.metrics.n_samples, 100)

    def test_f1_in_expected_range(self):
        # On this corpus the regex baseline gets F1≈0.46. Allow a wide
        # band so pattern rule tweaks don't break this test.
        self.assertGreater(self.metrics.f1, 0.30)
        self.assertLess(self.metrics.f1, 0.60)

    def test_auc_above_random(self):
        # Regex must do meaningfully better than random.
        self.assertGreater(self.metrics.auc, 0.55)

    def test_predictions_match_sample_count(self):
        self.assertEqual(len(self.predictions), 100)


if __name__ == "__main__":
    unittest.main()
