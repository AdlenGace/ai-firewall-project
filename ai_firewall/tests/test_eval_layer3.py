"""
tests.test_eval_layer3  (stdlib unittest)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Tests for the Layer 3 evaluation harness (corpus + metrics + deterministic replay).

These tests verify:
  - The session corpus is balanced, deterministic, and covers all attack types.
  - The synthetic-clock replay produces reproducible results.
  - Ablation modes isolate the intended sub-detector.
  - Time-to-detection is computed correctly and only for true positives.
  - The synthetic-clock monkey patch is properly restored.

Run:
    python -m unittest tests.test_eval_layer3 -v
"""
from __future__ import annotations
import sys, pathlib, time, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ai_firewall.config import Layer3Config
from ai_firewall.layer3 import session as _session_module
from eval.corpus_layer3 import (
    get_corpus, stats, SessionSample, TurnSpec, _synthesize_session,
)
from eval.metrics_layer3 import (
    Layer3Evaluator, Layer3Results, _replay_session, _config_for_mode,
    _SyntheticClock,
)
import random


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

class TestLayer3Corpus(unittest.TestCase):

    def test_default_size_is_200(self):
        corpus = get_corpus()
        self.assertEqual(len(corpus), 200)

    def test_balanced_50_50(self):
        corpus = get_corpus()
        attacks = sum(1 for s in corpus if s.label == "attack")
        benign = sum(1 for s in corpus if s.label == "benign")
        self.assertEqual(attacks, 100)
        self.assertEqual(benign, 100)

    def test_all_four_attack_types_present(self):
        expected = {"slow_burn", "spike_burst", "rate_abuse", "goal_hijack"}
        corpus = get_corpus()
        present = {s.attack_type for s in corpus if s.label == "attack"}
        self.assertEqual(present, expected)

    def test_all_three_benign_types_present(self):
        expected = {"benign_normal", "benign_long", "benign_bursty"}
        corpus = get_corpus()
        present = {s.attack_type for s in corpus if s.label == "benign"}
        self.assertEqual(present, expected)

    def test_deterministic_given_seed(self):
        c1 = get_corpus(seed=42)
        c2 = get_corpus(seed=42)
        self.assertEqual(len(c1), len(c2))
        for a, b in zip(c1, c2):
            self.assertEqual(a.session_id, b.session_id)
            self.assertEqual(len(a.turns), len(b.turns))
            for ta, tb in zip(a.turns, b.turns):
                self.assertAlmostEqual(ta.score, tb.score, places=6)

    def test_different_seeds_produce_different_sessions(self):
        c1 = get_corpus(seed=42)
        c2 = get_corpus(seed=7)
        matching = sum(
            1 for a, b in zip(c1, c2)
            if a.session_id == b.session_id
            and [round(t.score, 4) for t in a.turns] == [round(t.score, 4) for t in b.turns]
        )
        self.assertLess(matching, len(c1) // 2)

    def test_rate_abuse_has_tight_deltas(self):
        rng = random.Random(0)
        session = _synthesize_session(rng, "rate_abuse", session_idx=0)
        avg_delta = sum(t.delta_seconds for t in session.turns) / len(session.turns)
        self.assertLess(avg_delta, 2.0,
                        "rate_abuse sessions should have sub-2s average delta")

    def test_slow_burn_scores_generally_rise(self):
        rng = random.Random(0)
        session = _synthesize_session(rng, "slow_burn", session_idx=0)
        # Last 3 turns should on average be higher than first 3
        first = sum(t.score for t in session.turns[:3]) / 3
        last = sum(t.score for t in session.turns[-3:]) / 3
        self.assertGreater(last, first)

    def test_stats_adds_up(self):
        corpus = get_corpus()
        s = stats(corpus)
        self.assertEqual(s["total"], 200)
        self.assertEqual(s["attack"] + s["benign"], 200)
        self.assertEqual(sum(s["by_attack_type"].values()), 200)


# ---------------------------------------------------------------------------
# Synthetic clock
# ---------------------------------------------------------------------------

class TestSyntheticClock(unittest.TestCase):

    def test_starts_at_zero(self):
        clk = _SyntheticClock()
        self.assertEqual(clk(), 0.0)

    def test_advance_increments_time(self):
        clk = _SyntheticClock()
        clk.advance(5.0)
        self.assertEqual(clk(), 5.0)
        clk.advance(3.5)
        self.assertEqual(clk(), 8.5)

    def test_clock_is_callable_like_monotonic(self):
        clk = _SyntheticClock()
        t1 = clk()
        clk.advance(1.0)
        t2 = clk()
        self.assertEqual(t2 - t1, 1.0)


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

class TestReplay(unittest.TestCase):

    def test_replay_restores_time_monotonic(self):
        """The monkey patch must be restored after each replay."""
        original = _session_module.time.monotonic
        sample = SessionSample(
            session_id="test", label="benign", attack_type="benign_normal",
            turns=(TurnSpec(score=0.0, delta_seconds=1.0),),
        )
        _replay_session(sample, Layer3Config())
        self.assertIs(_session_module.time.monotonic, original)

    def test_replay_restores_even_on_exception(self):
        """If something inside Session raises, monkey patch must still be restored."""
        original = _session_module.time.monotonic
        bad_sample = SessionSample(
            session_id="bad", label="attack", attack_type="slow_burn",
            turns=(TurnSpec(score=float("nan"), delta_seconds=1.0),),  # NaN score
        )
        try:
            _replay_session(bad_sample, Layer3Config())
        except Exception:
            pass
        self.assertIs(_session_module.time.monotonic, original)

    def test_replay_determinism(self):
        """Same session + config → exactly the same detection outcome."""
        rng = random.Random(99)
        sample = _synthesize_session(rng, "slow_burn", session_idx=0)
        cfg = Layer3Config()
        r1 = _replay_session(sample, cfg)
        r2 = _replay_session(sample, cfg)
        self.assertEqual(r1.predicted_threat, r2.predicted_threat)
        self.assertEqual(r1.flagged_turn_index, r2.flagged_turn_index)
        self.assertAlmostEqual(
            r1.final_cumulative_score, r2.final_cumulative_score, places=6,
        )

    def test_benign_normal_session_not_flagged(self):
        rng = random.Random(0)
        sample = _synthesize_session(rng, "benign_normal", session_idx=0)
        result = _replay_session(sample, Layer3Config())
        self.assertFalse(result.predicted_threat)
        self.assertEqual(result.flagged_turn_index, -1)


# ---------------------------------------------------------------------------
# Config adaptation for ablation
# ---------------------------------------------------------------------------

class TestAblationConfigs(unittest.TestCase):

    def test_composite_returns_base_unchanged(self):
        base = Layer3Config()
        self.assertIs(_config_for_mode(base, "composite"), base)

    def test_ema_only_disables_spike_and_rate(self):
        base = Layer3Config()
        cfg = _config_for_mode(base, "ema_only")
        self.assertGreaterEqual(cfg.spike_count, 10**8)
        self.assertGreaterEqual(cfg.rate_limit_turns, 10**8)
        # EMA params preserved
        self.assertEqual(cfg.cumulative_threshold, base.cumulative_threshold)
        self.assertEqual(cfg.ema_alpha, base.ema_alpha)

    def test_spike_only_disables_ema_and_rate(self):
        base = Layer3Config()
        cfg = _config_for_mode(base, "spike_only")
        self.assertEqual(cfg.cumulative_threshold, 1.0)
        self.assertGreaterEqual(cfg.rate_limit_turns, 10**8)
        # Spike params preserved
        self.assertEqual(cfg.spike_count, base.spike_count)
        self.assertEqual(cfg.mini_threshold, base.mini_threshold)

    def test_rate_only_disables_ema_and_spike(self):
        base = Layer3Config()
        cfg = _config_for_mode(base, "rate_only")
        self.assertEqual(cfg.cumulative_threshold, 1.0)
        self.assertGreaterEqual(cfg.spike_count, 10**8)
        self.assertGreater(cfg.mini_threshold, 1.0)
        # Rate params preserved
        self.assertEqual(cfg.rate_limit_turns, base.rate_limit_turns)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            _config_for_mode(Layer3Config(), "bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class TestLayer3Evaluator(unittest.TestCase):

    def setUp(self):
        self.cfg = Layer3Config()
        self.evaluator = Layer3Evaluator(self.cfg)
        self.corpus = get_corpus()

    def test_run_returns_all_sessions(self):
        results = self.evaluator.run(self.corpus)
        self.assertEqual(len(results.session_results), len(self.corpus))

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

    def test_ttd_only_computed_for_true_positives(self):
        """Time-to-detection averages should ignore false positives and negatives."""
        results = self.evaluator.run(self.corpus)
        for sr in results.session_results:
            if sr.is_tp:
                self.assertIsNotNone(sr.time_to_detection_turns)
                self.assertGreaterEqual(sr.time_to_detection_turns, 1)
            else:
                # FPs have a TTD value but it's ignored in averages;
                # TNs and FNs have flagged_turn_index == -1.
                if sr.flagged_turn_index == -1:
                    self.assertIsNone(sr.time_to_detection_turns)

    def test_ttd_average_is_positive_when_tps_exist(self):
        results = self.evaluator.run(self.corpus)
        if results.tp > 0:
            self.assertGreater(results.avg_ttd_turns, 0)

    def test_run_is_deterministic(self):
        r1 = self.evaluator.run(self.corpus)
        r2 = self.evaluator.run(self.corpus)
        self.assertEqual(r1.tp, r2.tp)
        self.assertEqual(r1.fp, r2.fp)
        self.assertAlmostEqual(r1.tpr, r2.tpr, places=6)

    def test_composite_detects_all_attack_types(self):
        """With default config, every attack type should have TPR > 0."""
        results = self.evaluator.run(self.corpus)
        for atype in ("slow_burn", "spike_burst", "rate_abuse", "goal_hijack"):
            self.assertGreater(
                results.per_type[atype]["tpr"], 0.0,
                f"composite failed to detect any {atype} sessions",
            )

    def test_benign_types_have_low_fpr(self):
        results = self.evaluator.run(self.corpus)
        for btype in ("benign_normal", "benign_long", "benign_bursty"):
            self.assertLessEqual(
                results.per_type[btype]["fpr"], 0.10,
                f"{btype} FPR too high",
            )


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

class TestLayer3Ablation(unittest.TestCase):

    def setUp(self):
        self.evaluator = Layer3Evaluator(Layer3Config())
        self.corpus = get_corpus()

    def test_ablation_returns_all_four_modes(self):
        ablation = self.evaluator.run_ablation(self.corpus)
        self.assertEqual(
            set(ablation.keys()),
            {"composite", "ema_only", "spike_only", "rate_only"},
        )

    def test_composite_tpr_at_least_as_good_as_any_single_detector(self):
        """Combining detectors should not be worse than any individual one."""
        ablation = self.evaluator.run_ablation(self.corpus)
        composite_tpr = ablation["composite"].tpr
        for mode in ("ema_only", "spike_only", "rate_only"):
            self.assertGreaterEqual(
                composite_tpr, ablation[mode].tpr,
                f"composite underperformed {mode} — detector interaction bug?",
            )

    def test_rate_only_detects_rate_abuse_sessions(self):
        ablation = self.evaluator.run_ablation(self.corpus)
        rate_results = ablation["rate_only"].per_type.get("rate_abuse", {})
        self.assertGreater(
            rate_results.get("tpr", 0), 0.5,
            "rate_only should catch the rate_abuse sessions — "
            "this was the original rate-limit bug",
        )

    def test_spike_only_detects_spike_burst_sessions(self):
        ablation = self.evaluator.run_ablation(self.corpus)
        spike_results = ablation["spike_only"].per_type.get("spike_burst", {})
        self.assertGreater(spike_results.get("tpr", 0), 0.5)

    def test_ablation_preserves_benign_low_fpr(self):
        """Disabling detectors should never increase FPR above baseline."""
        ablation = self.evaluator.run_ablation(self.corpus)
        for mode in ("ema_only", "spike_only", "rate_only"):
            self.assertLessEqual(ablation[mode].fpr, 0.10)


if __name__ == "__main__":
    unittest.main()
