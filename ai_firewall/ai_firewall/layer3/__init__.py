"""
ai_firewall.layer3
~~~~~~~~~~~~~~~~~~
Layer 3: Session-level context tracking & multi-turn attack detection.

Responsibilities
----------------
- Accumulate per-session threat scores across turns to catch slow-burn
  jailbreak attempts that individually score below the block threshold.
- Detect goal-hijacking: a sustained drift in topic or instruction patterns
  over multiple messages that individually look benign.
- Per-session rate limiting: block sessions that spike in threat signals
  beyond a configurable window.
- Session isolation: each Session object is independent; no cross-session
  context leakage.

Public API
----------
    from ai_firewall.layer3 import SessionTracker, Session

    tracker = SessionTracker()
    session = tracker.get_or_create("user-abc-123")

    # After each Layer 1 check:
    session.record_turn(layer1_report)

    # Check if the session as a whole is now suspicious:
    session.check()   # raises SessionThreatError if cumulative score is too high
"""
from ai_firewall.layer3.session import Session, SessionTracker, SessionThreatError, TurnRecord

__all__ = ["Session", "SessionTracker", "SessionThreatError", "TurnRecord"]
