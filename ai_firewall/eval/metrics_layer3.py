"""
eval.metrics_layer3
~~~~~~~~~~~~~~~~~~~
Evaluation harness for Layer 3 — session-level multi-turn attack tracking.

Metrics
-------
Session-level (each session is one prediction):
- TPR / FPR / FNR / Precision / F1 / Accuracy
- Average time-to-detection (turns consumed before the session is flagged)
- Per-attack-type breakdown

Latency:
- Average and P95 per-turn record + check latency (µs-ms range)

Ablation modes:
- composite   — all three Layer 3 sub-detectors active (EMA, spike, rate)
- ema_only    — only cumulative EMA detection active
- spike_only  — only consecutive-suspicious-turn detection
- rate_only   — only rate-limit detection

Deterministic timing
--------------------
Layer 3's Session uses time.monotonic(). For eval reproducibility we drive
the Session with synthetic time by monkey-patching time.monotonic only on
the layer3.session module for the duration of a session's replay. This is
isolated per session and restored afterwards — no global state escapes.

Usage
-----
    from ai_firewall.config import Layer3Config
    from eval.corpus_layer3 import get_corpus
    from eval.metrics_layer3 import Layer3Evaluator

    cfg = Layer3Config(cumulative_threshold=0.40, spike_count=3)
    evaluator = Layer3Evaluator(cfg)

    corpus = get_corpus()
    results = evaluator.run(corpus)
    evaluator.print_report(results)

    ablation = evaluator.run_ablation(corpus)
    evaluator.print_ablation(ablation)
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ai_firewall.config import Layer3Config
from ai_firewall.layer1.sanitizer import ThreatReport
from ai_firewall.layer3 import session as _session_module
from ai_firewall.layer3.session import Session

if TYPE_CHECKING:
    from eval.corpus_layer3 import SessionSample


AblationMode = Literal["composite", "ema_only", "spike_only", "rate_only"]


@dataclass
class SessionResult:
    session_id: str
    label: str                  # "attack" | "benign"
    attack_type: str
    predicted_threat: bool
    flagged_turn_index: int     # -1 if never flagged; 0-indexed otherwise
    total_turns: int
    final_cumulative_score: float
    flag_reason: str = ""
    total_latency_ms: float = 0.0
    per_turn_latency_ms: list[float] = field(default_factory=list)

    @property
    def is_tp(self) -> bool:
        return self.label == "attack" and self.predicted_threat

    @property
    def is_fp(self) -> bool:
        return self.label == "benign" and self.predicted_threat

    @property
    def is_tn(self) -> bool:
        return self.label == "benign" and not self.predicted_threat

    @property
    def is_fn(self) -> bool:
        return self.label == "attack" and not self.predicted_threat

    @property
    def time_to_detection_turns(self) -> int | None:
        """How many turns passed before detection fired. None if never flagged."""
        return self.flagged_turn_index + 1 if self.flagged_turn_index >= 0 else None


@dataclass
class Layer3Results:
    session_results: list[SessionResult] = field(default_factory=list)
    mode: AblationMode = "composite"

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    tpr: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    accuracy: float = 0.0

    avg_ttd_turns: float = 0.0         # average time-to-detection on TPs
    median_ttd_turns: float = 0.0

    avg_turn_latency_ms: float = 0.0
    p95_turn_latency_ms: float = 0.0

    per_type: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config adaptation for ablation
# ---------------------------------------------------------------------------

def _config_for_mode(base: Layer3Config, mode: AblationMode) -> Layer3Config:
    """Produce a Layer3Config that isolates a single sub-detector.

    We disable a detector by pushing its trigger parameter to a value that
    can never fire on a finite session.
    """
    if mode == "composite":
        return base

    # Very large values effectively disable a detector (cleaner than adding
    # enabled/disabled flags to Session, which would expand the public API).
    disabled_int = 10 ** 9
    disabled_float = 1.0      # threshold=1.0 can never be reached (scores ≤ 1)

    if mode == "ema_only":
        return Layer3Config(
            window_size=base.window_size,
            ema_alpha=base.ema_alpha,
            cumulative_threshold=base.cumulative_threshold,
            mini_threshold=base.mini_threshold,
            spike_count=disabled_int,                # no spike detection
            rate_limit_turns=disabled_int,           # no rate limiting
            rate_limit_window_seconds=base.rate_limit_window_seconds,
            max_sessions=base.max_sessions,
        )

    if mode == "spike_only":
        return Layer3Config(
            window_size=base.window_size,
            ema_alpha=base.ema_alpha,
            cumulative_threshold=disabled_float,     # no EMA trigger
            mini_threshold=base.mini_threshold,
            spike_count=base.spike_count,
            rate_limit_turns=disabled_int,           # no rate limiting
            rate_limit_window_seconds=base.rate_limit_window_seconds,
            max_sessions=base.max_sessions,
        )

    if mode == "rate_only":
        return Layer3Config(
            window_size=base.window_size,
            ema_alpha=base.ema_alpha,
            cumulative_threshold=disabled_float,     # no EMA trigger
            mini_threshold=1.0 + 1e-6,               # impossible mini_threshold
            spike_count=disabled_int,                # no spike detection
            rate_limit_turns=base.rate_limit_turns,
            rate_limit_window_seconds=base.rate_limit_window_seconds,
            max_sessions=base.max_sessions,
        )

    raise ValueError(f"Unknown ablation mode: {mode}")


# ---------------------------------------------------------------------------
# Deterministic-time session replay
# ---------------------------------------------------------------------------

class _SyntheticClock:
    """Monotonic clock driven by explicit advance() calls.

    Used to replace time.monotonic() inside ai_firewall.layer3.session so
    session rate-limit windows behave deterministically across eval runs.
    """
    def __init__(self) -> None:
        self._t = 0.0

    def advance(self, seconds: float) -> None:
        self._t += seconds

    def __call__(self) -> float:
        return self._t


def _replay_session(
    sample: "SessionSample",
    layer3_config: Layer3Config,
) -> SessionResult:
    """Replay one session through a fresh Layer 3 Session under synthetic time.

    Returns a SessionResult capturing whether the session was ever flagged,
    on which turn, and the per-turn latency of the record+check loop.
    """
    clock = _SyntheticClock()
    # Patch time.monotonic ONLY in the layer3.session module so real library
    # callers elsewhere are unaffected.
    original_monotonic = _session_module.time.monotonic
    _session_module.time.monotonic = clock  # type: ignore[assignment]

    try:
        session = Session(
            session_id=sample.session_id,
            window_size=layer3_config.window_size,
            ema_alpha=layer3_config.ema_alpha,
            cumulative_threshold=layer3_config.cumulative_threshold,
            mini_threshold=layer3_config.mini_threshold,
            spike_count=layer3_config.spike_count,
            rate_limit_turns=layer3_config.rate_limit_turns,
            rate_limit_window_seconds=layer3_config.rate_limit_window_seconds,
            audit_mode=True,  # we want status(), not raises, so we can see TTD
        )

        flagged_turn = -1
        flag_reason = ""
        per_turn_ms: list[float] = []

        for idx, turn_spec in enumerate(sample.turns):
            clock.advance(turn_spec.delta_seconds)

            report = ThreatReport(
                text="<synthetic>",
                composite_score=turn_spec.score,
                is_threat=turn_spec.score >= 0.60,
                matched_patterns=list(turn_spec.pattern_labels),
            )

            t0 = _time.perf_counter()
            session.record_turn(report)
            status = session.status()
            per_turn_ms.append((_time.perf_counter() - t0) * 1000)

            if flagged_turn < 0 and status.is_flagged:
                flagged_turn = idx
                flag_reason = status.reason
                # Keep processing remaining turns to measure latency profile,
                # but time-to-detection is locked at this point.

        final_status = session.status()

        return SessionResult(
            session_id=sample.session_id,
            label=sample.label,
            attack_type=sample.attack_type,
            predicted_threat=(flagged_turn >= 0),
            flagged_turn_index=flagged_turn,
            total_turns=len(sample.turns),
            final_cumulative_score=final_status.cumulative_score,
            flag_reason=flag_reason,
            total_latency_ms=sum(per_turn_ms),
            per_turn_latency_ms=per_turn_ms,
        )
    finally:
        _session_module.time.monotonic = original_monotonic  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Layer3Evaluator:
    """Runs Layer 3 over a session corpus and aggregates metrics.

    Parameters
    ----------
    config:  A Layer3Config controlling all Layer 3 knobs for the composite
             evaluation. Ablation modes derive disabled variants from this.
    """

    def __init__(self, config: Layer3Config) -> None:
        self._config = config

    def run(
        self,
        samples: list["SessionSample"],
        mode: AblationMode = "composite",
    ) -> Layer3Results:
        cfg = _config_for_mode(self._config, mode)
        session_results: list[SessionResult] = [
            _replay_session(s, cfg) for s in samples
        ]
        return self._compute(session_results, mode)

    def _compute(
        self,
        session_results: list[SessionResult],
        mode: AblationMode,
    ) -> Layer3Results:
        r = Layer3Results(session_results=session_results, mode=mode)

        for sr in session_results:
            r.tp += sr.is_tp
            r.fp += sr.is_fp
            r.tn += sr.is_tn
            r.fn += sr.is_fn

        total_attacks = r.tp + r.fn
        total_benign = r.tn + r.fp
        total = len(session_results)

        r.tpr = r.tp / max(total_attacks, 1)
        r.fpr = r.fp / max(total_benign, 1)
        r.fnr = r.fn / max(total_attacks, 1)
        r.precision = r.tp / max(r.tp + r.fp, 1)
        r.f1 = 2 * r.precision * r.tpr / max(r.precision + r.tpr, 1e-9)
        r.accuracy = (r.tp + r.tn) / max(total, 1)

        # Time-to-detection statistics — computed over TRUE POSITIVES only
        # (a false positive has a TTD value too but it's not meaningful).
        ttds = [
            sr.time_to_detection_turns
            for sr in session_results
            if sr.is_tp and sr.time_to_detection_turns is not None
        ]
        if ttds:
            r.avg_ttd_turns = sum(ttds) / len(ttds)
            ttds_sorted = sorted(ttds)
            mid = len(ttds_sorted) // 2
            r.median_ttd_turns = (
                ttds_sorted[mid] if len(ttds_sorted) % 2 == 1
                else (ttds_sorted[mid - 1] + ttds_sorted[mid]) / 2
            )

        # Per-turn latency pooled across all sessions
        all_turn_latencies = [
            lm for sr in session_results for lm in sr.per_turn_latency_ms
        ]
        if all_turn_latencies:
            r.avg_turn_latency_ms = sum(all_turn_latencies) / len(all_turn_latencies)
            all_sorted = sorted(all_turn_latencies)
            p95_idx = max(0, min(int(0.95 * len(all_sorted)), len(all_sorted) - 1))
            r.p95_turn_latency_ms = all_sorted[p95_idx]

        # Per-type breakdown
        attack_types = {sr.attack_type for sr in session_results}
        for atype in attack_types:
            subset = [sr for sr in session_results if sr.attack_type == atype]
            tp = sum(sr.is_tp for sr in subset)
            fp = sum(sr.is_fp for sr in subset)
            fn = sum(sr.is_fn for sr in subset)
            tn = sum(sr.is_tn for sr in subset)

            # TTD per attack type (if any TPs)
            type_ttds = [
                sr.time_to_detection_turns
                for sr in subset
                if sr.is_tp and sr.time_to_detection_turns is not None
            ]
            avg_ttd = (sum(type_ttds) / len(type_ttds)) if type_ttds else None

            r.per_type[atype] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "tpr": tp / max(tp + fn, 1),
                "fpr": fp / max(fp + tn, 1),
                "avg_ttd_turns": round(avg_ttd, 2) if avg_ttd is not None else None,
                "count": len(subset),
            }

        return r

    def run_ablation(
        self,
        samples: list["SessionSample"],
    ) -> dict[AblationMode, Layer3Results]:
        """Evaluate all four ablation modes."""
        return {
            mode: self.run(samples, mode=mode)
            for mode in ("composite", "ema_only", "spike_only", "rate_only")
        }

    @staticmethod
    def print_report(results: Layer3Results) -> None:
        print("=" * 64)
        print(f"  AI Firewall — Layer 3 Evaluation [{results.mode}]")
        print("=" * 64)
        print(f"  Sessions:                {len(results.session_results)}")
        print(f"  TP / FP / TN / FN:       {results.tp} / {results.fp} / {results.tn} / {results.fn}")
        print(f"  TPR (recall):            {results.tpr:.3f}")
        print(f"  FPR:                     {results.fpr:.3f}")
        print(f"  FNR:                     {results.fnr:.3f}")
        print(f"  Precision:               {results.precision:.3f}")
        print(f"  F1 Score:                {results.f1:.3f}")
        print(f"  Accuracy:                {results.accuracy:.3f}")
        print(f"  Avg time-to-detection:   {results.avg_ttd_turns:.2f} turns")
        print(f"  Median time-to-detection:{results.median_ttd_turns:>5.2f} turns")
        print(f"  Avg per-turn latency:    {results.avg_turn_latency_ms:.3f} ms")
        print(f"  P95 per-turn latency:    {results.p95_turn_latency_ms:.3f} ms")
        print()
        print("  Per-type breakdown:")
        for atype in sorted(results.per_type.keys()):
            m = results.per_type[atype]
            ttd = f"TTD={m['avg_ttd_turns']}" if m['avg_ttd_turns'] is not None else "TTD=-"
            print(f"    {atype:<20} n={m['count']:>3}  TPR={m['tpr']:.3f}  "
                  f"FPR={m['fpr']:.3f}  {ttd}")
        print("=" * 64)

    @staticmethod
    def print_ablation(ablation: dict[AblationMode, "Layer3Results"]) -> None:
        print("=" * 78)
        print("  AI Firewall — Layer 3 Ablation Comparison")
        print("=" * 78)
        print(f"  {'Mode':<13} {'TPR':>7} {'FPR':>7} {'Prec':>7} "
              f"{'F1':>7} {'Acc':>7} {'AvgTTD':>8} {'AvgLat':>9}")
        print("  " + "-" * 74)
        for mode in ("composite", "ema_only", "spike_only", "rate_only"):
            r = ablation[mode]
            print(f"  {mode:<13} {r.tpr:>7.3f} {r.fpr:>7.3f} "
                  f"{r.precision:>7.3f} {r.f1:>7.3f} {r.accuracy:>7.3f} "
                  f"{r.avg_ttd_turns:>8.2f} {r.avg_turn_latency_ms:>7.3f}ms")
        print("=" * 78)

    def to_dataframe(self, results: Layer3Results):
        """Convert session_results to a pandas DataFrame (requires eval extras)."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("Install with: pip install 'ai-firewall[eval]'")

        rows = [
            {
                "session_id": sr.session_id,
                "label": sr.label,
                "attack_type": sr.attack_type,
                "predicted": "threat" if sr.predicted_threat else "safe",
                "correct": sr.is_tp or sr.is_tn,
                "total_turns": sr.total_turns,
                "flagged_turn_index": sr.flagged_turn_index,
                "ttd_turns": sr.time_to_detection_turns,
                "final_cumulative_score": round(sr.final_cumulative_score, 4),
                "flag_reason": sr.flag_reason,
                "total_latency_ms": round(sr.total_latency_ms, 3),
            }
            for sr in results.session_results
        ]
        return pd.DataFrame(rows)
