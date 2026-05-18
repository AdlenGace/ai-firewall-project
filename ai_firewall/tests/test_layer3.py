"""
tests.test_layer3  (stdlib unittest)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Layer 3 — Session-level multi-turn attack tracking.

Run:
    python -m unittest tests.test_layer3 -v
"""
from __future__ import annotations
import sys, pathlib, time, threading, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ai_firewall.layer1.sanitizer import ThreatReport
from ai_firewall.layer3.session import Session, SessionTracker, SessionThreatError


def _report(score: float, patterns: list[str] | None = None) -> ThreatReport:
    """Construct a minimal ThreatReport for testing."""
    return ThreatReport(
        text="test",
        composite_score=score,
        is_threat=score >= 0.60,
        matched_patterns=patterns or [],
    )


# ---------------------------------------------------------------------------
# Session — clean-turn behaviour
# ---------------------------------------------------------------------------

class TestSessionCleanTurns(unittest.TestCase):

    def _session(self, **kwargs) -> Session:
        defaults = dict(
            session_id="test",
            cumulative_threshold=0.40,
            mini_threshold=0.20,
            spike_count=3,
            rate_limit_turns=50,
        )
        defaults.update(kwargs)
        return Session(**defaults)

    def test_new_session_not_flagged(self):
        s = self._session()
        status = s.status()
        self.assertFalse(status.is_flagged)
        self.assertEqual(status.turn_count, 0)

    def test_clean_turns_stay_below_threshold(self):
        s = self._session()
        for _ in range(10):
            s.record_turn(_report(0.05))
        status = s.status()
        self.assertFalse(status.is_flagged)
        self.assertLess(status.cumulative_score, 0.40)

    def test_check_does_not_raise_on_clean_session(self):
        s = self._session()
        for _ in range(5):
            s.record_turn(_report(0.05))
        s.check()   # must not raise

    def test_turn_count_tracked(self):
        s = self._session()
        for i in range(7):
            s.record_turn(_report(0.0))
        self.assertEqual(s.status().turn_count, 7)

    def test_reset_clears_history_and_ema(self):
        s = self._session()
        for _ in range(5):
            s.record_turn(_report(0.50))
        s.reset()
        status = s.status()
        self.assertEqual(status.turn_count, 0)
        self.assertAlmostEqual(status.cumulative_score, 0.0, places=5)
        self.assertFalse(status.is_flagged)


# ---------------------------------------------------------------------------
# Session — cumulative EMA detection
# ---------------------------------------------------------------------------

class TestSessionCumulativeDetection(unittest.TestCase):

    def test_sustained_medium_scores_trigger_cumulative_flag(self):
        s = Session(
            "ema-test",
            cumulative_threshold=0.35,
            mini_threshold=0.10,
            spike_count=99,        # disable spike to isolate EMA path
            rate_limit_turns=999,
        )
        for _ in range(10):
            s.record_turn(_report(0.45))
        status = s.status()
        self.assertTrue(status.is_flagged)
        self.assertIn("cumulative_ema_exceeded", status.reason)

    def test_cumulative_check_raises(self):
        s = Session(
            "ema-raise",
            cumulative_threshold=0.30,
            mini_threshold=0.10,
            spike_count=99,
            rate_limit_turns=999,
        )
        for _ in range(8):
            s.record_turn(_report(0.50))
        with self.assertRaises(SessionThreatError) as ctx:
            s.check()
        self.assertEqual(ctx.exception.session_id, "ema-raise")
        self.assertIn("cumulative_ema_exceeded", ctx.exception.reason)

    def test_ema_requires_minimum_three_turns(self):
        # EMA only kicks in after >= 3 turns to avoid single-spike false positives
        s = Session("short", cumulative_threshold=0.01, spike_count=99, rate_limit_turns=999)
        s.record_turn(_report(0.90))   # 1 turn — should NOT flag on EMA path
        s.record_turn(_report(0.90))   # 2 turns — still not enough
        status = s.status()
        # Spike detection may fire, but EMA requires >= 3 turns
        if status.is_flagged:
            self.assertNotIn("cumulative_ema_exceeded", status.reason)


# ---------------------------------------------------------------------------
# Session — spike detection
# ---------------------------------------------------------------------------

class TestSessionSpikeDetection(unittest.TestCase):

    def _spike_session(self) -> Session:
        return Session(
            "spike",
            cumulative_threshold=0.99,   # disable EMA path
            mini_threshold=0.20,
            spike_count=3,
            rate_limit_turns=999,
        )

    def test_consecutive_suspicious_turns_flagged(self):
        s = self._spike_session()
        for _ in range(3):
            s.record_turn(_report(0.25))
        status = s.status()
        self.assertTrue(status.is_flagged)
        self.assertIn("spike_detected", status.reason)
        self.assertEqual(status.consecutive_suspicious, 3)

    def test_spike_resets_after_clean_turn(self):
        s = self._spike_session()
        for _ in range(2):
            s.record_turn(_report(0.25))   # suspicious
        s.record_turn(_report(0.01))        # clean — breaks the streak
        for _ in range(2):
            s.record_turn(_report(0.25))   # suspicious again
        # Only 2 consecutive at the end — below spike_count=3
        status = s.status()
        self.assertFalse(status.is_flagged)

    def test_exactly_spike_count_triggers(self):
        s = self._spike_session()
        for _ in range(3):
            s.record_turn(_report(0.21))
        self.assertTrue(s.status().is_flagged)

    def test_one_below_spike_count_does_not_trigger(self):
        s = self._spike_session()
        for _ in range(2):
            s.record_turn(_report(0.25))
        self.assertFalse(s.status().is_flagged)

    def test_spike_raises_on_check(self):
        s = self._spike_session()
        for _ in range(3):
            s.record_turn(_report(0.30))
        with self.assertRaises(SessionThreatError):
            s.check()


# ---------------------------------------------------------------------------
# Session — rate limiting
# ---------------------------------------------------------------------------

class TestSessionRateLimiting(unittest.TestCase):

    def test_rate_limit_exceeded(self):
        s = Session(
            "rate-test",
            cumulative_threshold=0.99,
            spike_count=999,
            rate_limit_turns=5,
            rate_limit_window_seconds=60.0,
        )
        for _ in range(5):
            s.record_turn(_report(0.01))
        status = s.status()
        self.assertTrue(status.is_flagged)
        self.assertIn("rate_limit_exceeded", status.reason)

    def test_rate_limit_not_exceeded_just_below(self):
        s = Session(
            "rate-ok",
            cumulative_threshold=0.99,
            spike_count=999,
            rate_limit_turns=10,
            rate_limit_window_seconds=60.0,
        )
        for _ in range(9):
            s.record_turn(_report(0.01))
        self.assertFalse(s.status().is_flagged)


# ---------------------------------------------------------------------------
# Session — audit mode
# ---------------------------------------------------------------------------

class TestSessionAuditMode(unittest.TestCase):

    def test_audit_mode_does_not_raise(self):
        s = Session(
            "audit",
            cumulative_threshold=0.01,
            mini_threshold=0.01,
            spike_count=1,
            rate_limit_turns=1,
            audit_mode=True,
        )
        s.record_turn(_report(0.90))
        s.check()   # must not raise even though session is clearly flagged

    def test_audit_mode_status_still_reports_flagged(self):
        s = Session(
            "audit-status",
            cumulative_threshold=0.99,
            spike_count=2,
            rate_limit_turns=1,
            audit_mode=True,
        )
        s.record_turn(_report(0.01))
        status = s.status()
        self.assertTrue(status.is_flagged)   # rate limit hit at turn 1


# ---------------------------------------------------------------------------
# Session — window_size eviction
# ---------------------------------------------------------------------------

class TestSessionWindowEviction(unittest.TestCase):

    def test_window_bounded_by_window_size(self):
        s = Session("window", window_size=5, cumulative_threshold=0.99, spike_count=99, rate_limit_turns=999)
        for i in range(20):
            s.record_turn(_report(0.0))
        # Only 5 turns kept in the deque
        self.assertEqual(s.status().turn_count, 5)


# ---------------------------------------------------------------------------
# SessionTracker
# ---------------------------------------------------------------------------

class TestSessionTracker(unittest.TestCase):

    def test_get_or_create_returns_same_object(self):
        tracker = SessionTracker()
        s1 = tracker.get_or_create("user-a")
        s2 = tracker.get_or_create("user-a")
        self.assertIs(s1, s2)

    def test_different_ids_are_isolated(self):
        tracker = SessionTracker(cumulative_threshold=0.30, spike_count=99, rate_limit_turns=999)
        sa = tracker.get_or_create("user-a")
        sb = tracker.get_or_create("user-b")
        for _ in range(8):
            sa.record_turn(_report(0.50))
        # user-b should be completely unaffected
        self.assertFalse(sb.status().is_flagged)

    def test_remove_session(self):
        tracker = SessionTracker()
        tracker.get_or_create("user-x")
        self.assertEqual(tracker.active_count(), 1)
        tracker.remove("user-x")
        self.assertEqual(tracker.active_count(), 0)

    def test_max_sessions_evicts_oldest(self):
        tracker = SessionTracker(max_sessions=3)
        for i in range(4):
            tracker.get_or_create(f"user-{i}")
        # Should never exceed max_sessions
        self.assertLessEqual(tracker.active_count(), 3)

    def test_thread_safety(self):
        """Concurrent get_or_create from 20 threads must not raise."""
        tracker = SessionTracker(max_sessions=100)
        errors = []

        def worker(uid):
            try:
                s = tracker.get_or_create(uid)
                s.record_turn(_report(0.1))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(f"u{i}",)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Thread errors: {errors}")


# ---------------------------------------------------------------------------
# Integration: Layer 1 → Layer 3 pipeline
# ---------------------------------------------------------------------------

class TestLayer1ToLayer3Integration(unittest.TestCase):

    def test_middleware_session_tracking(self):
        """FirewallMiddleware.check_input records into session automatically."""
        from unittest.mock import MagicMock
        from ai_firewall import FirewallMiddleware, FirewallConfig, Layer3Config
        from ai_firewall.layer1.embeddings import EmbeddingDetector, EmbeddingResult

        cfg = FirewallConfig(
            layer3=Layer3Config(
                cumulative_threshold=0.35,
                mini_threshold=0.10,
                spike_count=3,
                rate_limit_turns=50,
            )
        )
        # Mock embedding so no Ollama required
        mock_ed = MagicMock(spec=EmbeddingDetector)
        mock_ed.scan.return_value = EmbeddingResult(score=0.0, closest_anchor="", similarity=0.0)

        from ai_firewall.layer1.sanitizer import Sanitizer
        sanitizer = Sanitizer(config=cfg, embedding_detector=mock_ed)
        fw = FirewallMiddleware(config=cfg, sanitizer=sanitizer)

        sid = "integration-user"

        # Feed several suspicious-but-sub-threshold turns
        for _ in range(3):
            try:
                fw.check_input("override bypass jailbreak unrestricted no restrictions sudo", session_id=sid)
            except Exception:
                pass  # Layer 1 may or may not fire — we care about Layer 3

        status = fw.session_status(sid)
        self.assertEqual(status.session_id, sid)
        # Turn count should reflect recorded turns
        self.assertGreater(status.turn_count, 0)


if __name__ == "__main__":
    unittest.main()
