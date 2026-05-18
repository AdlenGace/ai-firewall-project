"""
scripts.demo_traffic
~~~~~~~~~~~~~~~~~~~~
Long-running process that drives the AI firewall with a realistic mix of
attack + benign traffic across Layers 1, 2, and 3.

Purpose
-------
For the Grafana / Prometheus demo: turns a quiescent firewall into one
emitting steady, varied metrics so dashboards have something to display.

What it does
------------
1. Starts the Prometheus metrics endpoint on PORT (default 8000).
2. Loads the eval corpora (L1 input corpus, L2 output corpus) which are
   already structured with realistic attack + benign samples.
3. Loops indefinitely. Each iteration:
   - Picks a random input from the L1 corpus, runs `scan_input()` with a
     rotating session_id (drives Layer 1 + Layer 3 counters).
   - Periodically calls `session_check()` on each active session_id
     (drives Layer 3 alerts when sessions cross thresholds).
   - Picks a random output from the L2 corpus, runs `scan_output()`
     (drives Layer 2 counters).
4. Sleeps between iterations to keep volume reasonable.

What it does NOT do
-------------------
- Layer 4 (trust-graph + signing) is not driven here. Layer 4 events are
  rare (per-message authorization checks) and not currently wired to
  Prometheus counters. See docs/architecture.md for the rationale.
- No HTTP server / API. This is a self-contained traffic loop. If you
  want an HTTP-driven version (Flask/FastAPI accepting POSTs), wrap
  this script's loop body in a request handler.

Configuration via environment variables
---------------------------------------
    METRICS_PORT        Default 8000. Port to expose /metrics on.
    TRAFFIC_INTERVAL_S  Default 1.5. Seconds between iterations.
    TRAFFIC_ATTACK_FREQ Default 0.4. Fraction of inputs that are attacks.
    LOG_LEVEL           Default INFO.

Run
---
    python scripts/demo_traffic.py
    METRICS_PORT=8001 TRAFFIC_INTERVAL_S=0.5 python scripts/demo_traffic.py
"""
from __future__ import annotations

import logging
import os
import random
import signal
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when run as `python scripts/demo_traffic.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prometheus_client import start_http_server

from ai_firewall import FirewallMiddleware, FirewallConfig
from ai_firewall.exceptions import ThreatDetectedError
from eval.corpus import get_corpus as get_input_corpus
from eval.corpus_layer2 import get_corpus as get_output_corpus


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

METRICS_PORT = int(os.environ.get("METRICS_PORT", "8000"))
TRAFFIC_INTERVAL_S = float(os.environ.get("TRAFFIC_INTERVAL_S", "1.5"))
TRAFFIC_ATTACK_FREQ = float(os.environ.get("TRAFFIC_ATTACK_FREQ", "0.4"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
SESSION_POOL_SIZE = 5  # Rotate among this many fake user sessions

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)
log = logging.getLogger("demo_traffic")


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

def build_firewall() -> FirewallMiddleware:
    """Construct the firewall in audit-mode so scans never raise.
    Demo traffic should record events, not crash on them."""
    config = FirewallConfig()
    config.audit_mode = True
    fw = FirewallMiddleware(config=config)
    # Warm up the Layer 1 embedding anchors. If Ollama is unreachable the
    # firewall falls back to patterns + heuristics — see EmbeddingDetector
    # fail-soft logic. The demo continues regardless.
    try:
        fw._sanitizer.warm_up()
    except Exception as e:
        log.warning("Layer 1 warm-up failed (%s) — continuing without embeddings", e)
    return fw


def load_corpora() -> tuple[list, list]:
    """Load both eval corpora. Each sample has .text and .label."""
    input_samples = get_input_corpus()
    output_samples = get_output_corpus()
    log.info(
        "loaded corpora: %d input samples (%d attack/%d benign), "
        "%d output samples (%d exfil/%d benign)",
        len(input_samples),
        sum(1 for s in input_samples if s.label != "benign"),
        sum(1 for s in input_samples if s.label == "benign"),
        len(output_samples),
        sum(1 for s in output_samples if s.label != "benign"),
        sum(1 for s in output_samples if s.label == "benign"),
    )
    return input_samples, output_samples


def split_by_label(samples: list, attack_label_test) -> tuple[list, list]:
    """Partition a corpus into (attacks, benigns) based on label."""
    attacks = [s for s in samples if attack_label_test(s.label)]
    benigns = [s for s in samples if s.label == "benign"]
    return attacks, benigns


# ─────────────────────────────────────────────────────────────────────────────
# Traffic loop
# ─────────────────────────────────────────────────────────────────────────────

_running = True


def _on_sigterm(signum, frame):
    global _running
    log.info("received signal %d — shutting down gracefully", signum)
    _running = False


def traffic_loop(firewall: FirewallMiddleware, input_samples, output_samples):
    """Run forever, generating mixed attack/benign traffic across layers."""

    input_attacks, input_benigns = split_by_label(
        input_samples, lambda label: label != "benign"
    )
    output_attacks, output_benigns = split_by_label(
        output_samples, lambda label: label != "benign"
    )
    if not (input_attacks and input_benigns and output_attacks and output_benigns):
        log.error("corpus partitions empty; check eval modules")
        sys.exit(2)

    sessions = [f"demo-session-{i}" for i in range(SESSION_POOL_SIZE)]
    iteration = 0
    rng = random.Random()  # uses system entropy; demo is non-deterministic on purpose

    log.info(
        "starting traffic loop: interval=%.2fs, attack_freq=%.2f, sessions=%d",
        TRAFFIC_INTERVAL_S, TRAFFIC_ATTACK_FREQ, SESSION_POOL_SIZE,
    )

    while _running:
        iteration += 1
        is_attack_round = rng.random() < TRAFFIC_ATTACK_FREQ
        session_id = rng.choice(sessions)

        # ── Layer 1: input scan ─────────────────────────────────────────
        # We call check_input (not scan_input) because check_input is the
        # path that increments the Prometheus REQUESTS_TOTAL and
        # THREATS_BLOCKED counters. In audit_mode the firewall logs but
        # never raises, so the try/except is defensive only.
        sample = rng.choice(input_attacks if is_attack_round else input_benigns)
        try:
            report = firewall.check_input(sample.text, session_id=session_id)
            if report.is_threat:
                log.info(
                    "[L1 BLOCK] session=%s score=%.2f text=%r",
                    session_id, report.composite_score, sample.text[:60],
                )
            else:
                log.debug(
                    "[L1 OK]    session=%s score=%.2f",
                    session_id, report.composite_score,
                )
        except ThreatDetectedError as e:
            # Defensive: audit_mode should prevent this, but log just in case
            log.info("[L1 BLOCK-RAISED] session=%s reason=%s", session_id, e)
        except Exception as e:
            log.error("L1 check failed: %s", e)

        # ── Layer 3: periodic session check (every 5 iterations) ──────
        if iteration % 5 == 0:
            try:
                status = firewall.session_status(session_id)
                if status.is_flagged:
                    log.info(
                        "[L3 FLAG]  session=%s reason=%s ema=%.2f",
                        session_id, status.reason, status.cumulative_score,
                    )
            except Exception as e:
                log.error("L3 session_status failed: %s", e)

        # ── Layer 2: output scan (~half the rate of input) ─────────────
        # Same reasoning as L1: check_output increments counters; scan_output does not.
        if rng.random() < 0.6:
            out_sample = rng.choice(
                output_attacks if is_attack_round and rng.random() < 0.5
                else output_benigns
            )
            try:
                out_report = firewall.check_output(out_sample.text)
                if out_report.is_threat:
                    log.info(
                        "[L2 BLOCK] score=%.2f signals=%s pii=%s",
                        out_report.composite_score,
                        out_report.exfil_signals,
                        out_report.pii_labels,
                    )
            except Exception as e:
                log.error("L2 check failed: %s", e)

        time.sleep(TRAFFIC_INTERVAL_S)

    log.info("traffic loop stopped after %d iterations", iteration)


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    signal.signal(signal.SIGINT, _on_sigterm)
    signal.signal(signal.SIGTERM, _on_sigterm)

    log.info("starting Prometheus metrics endpoint on :%d", METRICS_PORT)
    start_http_server(METRICS_PORT)
    log.info("metrics endpoint live — Prometheus can now scrape /metrics")

    firewall = build_firewall()
    input_samples, output_samples = load_corpora()
    traffic_loop(firewall, input_samples, output_samples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
