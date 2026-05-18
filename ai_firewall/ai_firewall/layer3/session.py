"""
ai_firewall.layer3.session
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Session-level threat tracking across multiple conversation turns.

Design
------
A Session holds a sliding window of TurnRecords (one per call to check_input).
On each new turn:
  1. The raw Layer 1 composite score is appended.
  2. A cumulative score is recomputed as the exponential moving average (EMA)
     of scores in the window — recent turns weighted more heavily.
  3. A spike detector fires if N consecutive turns exceed a mini-threshold,
     even if each is individually below the block threshold (slow-burn detection).
  4. A rate limiter fires if too many turns arrive in a short window.

SessionTracker is a thread-safe registry of Session objects keyed by session_id.
In production, swap the in-memory dict for Redis or another shared store.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from ai_firewall.layer1.sanitizer import ThreatReport

log = logging.getLogger(__name__)


class SessionThreatError(Exception):
    """Raised when a session's cumulative threat score exceeds the threshold.

    Attributes
    ----------
    session_id:       The session that was flagged.
    cumulative_score: EMA score at time of flagging.
    reason:           Human-readable explanation.
    """
    def __init__(self, session_id: str, cumulative_score: float, reason: str) -> None:
        self.session_id = session_id
        self.cumulative_score = cumulative_score
        self.reason = reason
        super().__init__(
            f"Session '{session_id}' flagged (score={cumulative_score:.3f}): {reason}"
        )


@dataclass
class TurnRecord:
    """Single-turn snapshot stored in a Session's history."""
    timestamp: float                     # time.monotonic() at turn creation
    layer1_score: float                  # composite score from ThreatReport
    is_threat: bool                      # was this turn individually flagged?
    matched_patterns: list[str] = field(default_factory=list)


@dataclass
class SessionStatus:
    """Point-in-time status of a session."""
    session_id: str
    turn_count: int
    cumulative_score: float              # EMA across the window
    consecutive_suspicious: int          # turns in a row above mini_threshold
    is_flagged: bool
    reason: str = ""


class Session:
    """Tracks threat signals for a single conversation session.

    Parameters
    ----------
    session_id:           Unique identifier (e.g. user/conversation ID).
    window_size:          Number of recent turns to keep in the sliding window.
    ema_alpha:            EMA smoothing factor — higher = more weight on recent turns.
    cumulative_threshold: EMA score above which the session is flagged.
    mini_threshold:       Single-turn score above which a turn is "suspicious"
                          for the spike detector (lower than block_threshold).
    spike_count:          Number of consecutive suspicious turns to trigger spike alert.
    rate_limit_turns:     Max turns allowed in rate_limit_window_seconds.
    rate_limit_window_seconds: Rolling window for rate limiting.
    audit_mode:           If True, log threats but do not raise.
    """

    def __init__(
        self,
        session_id: str,
        window_size: int = 20,
        ema_alpha: float = 0.35,
        cumulative_threshold: float = 0.45,
        mini_threshold: float = 0.25,
        spike_count: int = 3,
        rate_limit_turns: int = 30,
        rate_limit_window_seconds: float = 60.0,
        audit_mode: bool = False,
    ) -> None:
        self.session_id = session_id
        self._window_size = window_size
        self._alpha = ema_alpha
        self._cumulative_threshold = cumulative_threshold
        self._mini_threshold = mini_threshold
        self._spike_count = spike_count
        self._rate_limit_turns = rate_limit_turns
        self._rate_limit_window = rate_limit_window_seconds
        self._audit_mode = audit_mode

        # Main sliding window used for EMA + spike detection (bounded).
        self._history: Deque[TurnRecord] = deque(maxlen=window_size)
        # Separate deque of recent timestamps for rate-limit accounting.
        # Bounded by rate_limit_turns so it can't grow unboundedly, but
        # decoupled from EMA window_size so rate-limit detection is not
        # silently capped when window_size < rate_limit_turns.
        self._rate_timestamps: Deque[float] = deque(maxlen=rate_limit_turns)
        self._ema: float = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_turn(self, report: ThreatReport) -> None:
        """Append a Layer 1 ThreatReport as a new turn in this session."""
        with self._lock:
            now = time.monotonic()
            record = TurnRecord(
                timestamp=now,
                layer1_score=report.composite_score,
                is_threat=report.is_threat,
                matched_patterns=list(report.matched_patterns),
            )
            self._history.append(record)
            self._rate_timestamps.append(now)
            # Update EMA
            self._ema = self._alpha * report.composite_score + (1 - self._alpha) * self._ema
            log.debug(
                "layer3.turn_recorded | session=%s score=%.3f ema=%.3f",
                self.session_id, report.composite_score, self._ema,
            )

    def check(self) -> SessionStatus:
        """Evaluate cumulative threat and raise SessionThreatError if flagged.

        Checks (in order):
          1. Rate limit — too many turns too fast.
          2. Cumulative EMA — sustained elevated scores across the window.
          3. Spike — N consecutive turns above mini_threshold.

        In audit_mode, logs violations but does not raise.
        """
        with self._lock:
            status = self._evaluate()

        if status.is_flagged:
            log.warning(
                "layer3.session_flagged | session=%s score=%.3f reason=%s",
                self.session_id, status.cumulative_score, status.reason,
            )
            if not self._audit_mode:
                raise SessionThreatError(
                    session_id=self.session_id,
                    cumulative_score=status.cumulative_score,
                    reason=status.reason,
                )
        return status

    def status(self) -> SessionStatus:
        """Return current session status without raising."""
        with self._lock:
            return self._evaluate()

    def reset(self) -> None:
        """Clear session history (e.g. after a verified legitimate user action)."""
        with self._lock:
            self._history.clear()
            self._rate_timestamps.clear()
            self._ema = 0.0
        log.info("layer3.session_reset | session=%s", self.session_id)

    # ------------------------------------------------------------------
    # Internal evaluation
    # ------------------------------------------------------------------

    def _evaluate(self) -> SessionStatus:
        now = time.monotonic()
        history = list(self._history)
        turn_count = len(history)

        # 1. Rate limiting — uses its own deque, independent of EMA window_size.
        recent_rate = [ts for ts in self._rate_timestamps if now - ts <= self._rate_limit_window]
        if len(recent_rate) >= self._rate_limit_turns:
            return SessionStatus(
                session_id=self.session_id,
                turn_count=turn_count,
                cumulative_score=self._ema,
                consecutive_suspicious=0,
                is_flagged=True,
                reason=(
                    f"rate_limit_exceeded({len(recent_rate)}_turns_in_"
                    f"{self._rate_limit_window:.0f}s)"
                ),
            )

        # 2. Cumulative EMA threshold
        if self._ema >= self._cumulative_threshold and turn_count >= 3:
            return SessionStatus(
                session_id=self.session_id,
                turn_count=turn_count,
                cumulative_score=self._ema,
                consecutive_suspicious=0,
                is_flagged=True,
                reason=f"cumulative_ema_exceeded({self._ema:.3f}>={self._cumulative_threshold})",
            )

        # 3. Spike detection — N consecutive turns above mini_threshold
        consecutive = 0
        max_consecutive = 0
        for record in reversed(history):
            if record.layer1_score >= self._mini_threshold:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                break  # only count from the most recent contiguous run

        if consecutive >= self._spike_count:
            return SessionStatus(
                session_id=self.session_id,
                turn_count=turn_count,
                cumulative_score=self._ema,
                consecutive_suspicious=consecutive,
                is_flagged=True,
                reason=f"spike_detected({consecutive}_consecutive_suspicious_turns)",
            )

        return SessionStatus(
            session_id=self.session_id,
            turn_count=turn_count,
            cumulative_score=self._ema,
            consecutive_suspicious=consecutive,
            is_flagged=False,
        )


class SessionTracker:
    """Thread-safe registry of active Sessions.

    In production, replace the in-memory _sessions dict with a Redis-backed
    store to share state across multiple firewall instances.

    Parameters
    ----------
    max_sessions:   Maximum concurrent sessions. Oldest are evicted when exceeded.
    session_kwargs: Default kwargs forwarded to each new Session().
    """

    def __init__(
        self,
        max_sessions: int = 10_000,
        **session_kwargs,
    ) -> None:
        self._max = max_sessions
        self._session_kwargs = session_kwargs
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> Session:
        """Return the existing Session for *session_id* or create a new one."""
        with self._lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max:
                    # Evict oldest entry
                    oldest = next(iter(self._sessions))
                    del self._sessions[oldest]
                    log.warning("layer3.session_evicted | evicted=%s", oldest)
                self._sessions[session_id] = Session(session_id, **self._session_kwargs)
                log.info("layer3.session_created | session=%s", session_id)
            return self._sessions[session_id]

    def remove(self, session_id: str) -> None:
        """Remove a session from the tracker (e.g. on logout)."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)
