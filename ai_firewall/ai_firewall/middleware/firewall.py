"""
ai_firewall.middleware.firewall
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
FirewallMiddleware — the unified public API of the library.

Layer responsibilities
----------------------
  Layer 1  check_input / scan_input       — input sanitization & threat detection
  Layer 2  check_output / scan_output     — output scanning & exfiltration prevention
  Layer 3  session tracking               — multi-turn cumulative attack detection
  Layer 4  sign_message / verify_message  — inter-agent HMAC trust & authorization

Use guarded_invoke() for a full-stack guarded agent call (all four layers).
"""
from __future__ import annotations

import logging
from typing import Any

from ai_firewall.config import FirewallConfig
from ai_firewall.exceptions import AgentAuthError
from ai_firewall.layer1.sanitizer import Sanitizer, ThreatReport
from ai_firewall.layer2.scanner import OutputScanner, OutputReport
from ai_firewall.layer3.session import SessionTracker, Session
from ai_firewall.layer4.registry import AgentRegistry
from ai_firewall.layer4.signing import SignedMessage
from ai_firewall.layer4.trust_graph import TrustGraph

from prometheus_client import Counter, Histogram, start_http_server

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

THREATS_BLOCKED = Counter(
    "firewall_threats_blocked_total",
    "Total inputs blocked by layer",
    ["layer", "attack_type"],
)

REQUESTS_TOTAL = Counter(
    "firewall_requests_total",
    "Total requests processed",
    ["direction"],           # "input" or "output"
)

LATENCY = Histogram(
    "firewall_latency_seconds",
    "Scan latency by layer",
    ["layer"],
    buckets=[0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

def _configure_logging(structured: bool) -> None:
    """Activate structlog JSON rendering when structured_logging=True."""
    if not structured:
        return
    try:
        import structlog
        structlog.configure(
            processors=[
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
            logger_factory=structlog.PrintLoggerFactory(),
        )
    except ImportError:
        log.warning(
            "structured_logging=True but 'structlog' is not installed. "
            "Falling back to stdlib logging. Run: pip install structlog"
        )


# ---------------------------------------------------------------------------
# FirewallMiddleware
# ---------------------------------------------------------------------------

class FirewallMiddleware:
    """Central enforcement point for all four firewall layers.

    Parameters
    ----------
    config:       Full FirewallConfig (all layers).
    registry:     AgentRegistry for Layer 4 (optional — Layer 4 disabled if absent).
    trust_graph:  TrustGraph for Layer 4 (optional).
    sanitizer:    Pre-constructed Layer 1 Sanitizer (created from config if absent).
    output_scanner: Pre-constructed Layer 2 OutputScanner (created from config if absent).
    session_tracker: Pre-constructed Layer 3 SessionTracker (created from config if absent).
    """

    def __init__(
        self,
        config: FirewallConfig | None = None,
        registry: AgentRegistry | None = None,
        trust_graph: TrustGraph | None = None,
        sanitizer: Sanitizer | None = None,
        output_scanner: OutputScanner | None = None,
        session_tracker: SessionTracker | None = None,
    ) -> None:
        self._config = config or FirewallConfig()
        _configure_logging(self._config.structured_logging)

        # Layer 1
        self._sanitizer = sanitizer or Sanitizer(config=self._config)

        # Layer 2
        cfg2 = self._config.layer2
        self._output_scanner = output_scanner or OutputScanner(
            block_threshold=cfg2.block_threshold,
            audit_mode=self._config.audit_mode,
            pii_weight=cfg2.pii_weight,
            exfil_weight=cfg2.exfil_weight,
            length_weight=cfg2.length_weight,
        )

        # Layer 3
        cfg3 = self._config.layer3
        self._session_tracker = session_tracker or SessionTracker(
            max_sessions=cfg3.max_sessions,
            window_size=cfg3.window_size,
            ema_alpha=cfg3.ema_alpha,
            cumulative_threshold=cfg3.cumulative_threshold,
            mini_threshold=cfg3.mini_threshold,
            spike_count=cfg3.spike_count,
            rate_limit_turns=cfg3.rate_limit_turns,
            rate_limit_window_seconds=cfg3.rate_limit_window_seconds,
            audit_mode=self._config.audit_mode,
        )

        # Layer 4 — unify audit_mode with TrustGraph enforcement
        self._registry = registry
        if trust_graph is not None and self._config.audit_mode:
            trust_graph._enforce = False
        self._trust_graph = trust_graph

    # ------------------------------------------------------------------
    # Layer 1 — input sanitization
    # ------------------------------------------------------------------

    def check_input(self, text: str, session_id: str | None = None) -> ThreatReport:
        """Run Layer 1 on *text*. Raises ThreatDetectedError if a threat is found.

        If *session_id* is provided, the result is also recorded into the
        Layer 3 session tracker. Call session_check(session_id) afterwards
        to evaluate cumulative session-level risk.
        """
        REQUESTS_TOTAL.labels(direction="input").inc()

        with LATENCY.labels(layer="layer1").time():
            report = self._sanitizer.check(text)

        if report.is_threat:
            attack_type = (
                report.matched_patterns[0] if report.matched_patterns
                else "heuristic_or_embedding"
            )
            THREATS_BLOCKED.labels(layer="layer1", attack_type=attack_type).inc()

        if session_id is not None:
            session = self._session_tracker.get_or_create(session_id)
            session.record_turn(report)

        return report

    def scan_input(self, text: str, session_id: str | None = None) -> ThreatReport:
        """Run Layer 1 without raising — inspect the ThreatReport yourself."""
        return self._sanitizer.scan(text)

    # ------------------------------------------------------------------
    # Layer 2 — output scanning
    # ------------------------------------------------------------------

    def check_output(self, text: str) -> OutputReport:
        """Scan an LLM output through Layer 2. Raises OutputThreatError if flagged.

        Catches:
          - System-prompt echo / exfiltration patterns
          - PII and secrets (API keys, JWTs, credit cards, etc.)
          - Injection relay payloads embedded in the model's response
          - Anomalously long outputs (potential data-dump exfiltration)
        """
        REQUESTS_TOTAL.labels(direction="output").inc()

        with LATENCY.labels(layer="layer2").time():
            report = self._output_scanner.check(text)

        if report.is_threat:
            attack_type = (
                report.exfil_signals[0] if report.exfil_signals
                else ("pii" if report.pii_labels else "length_anomaly")
            )
            THREATS_BLOCKED.labels(layer="layer2", attack_type=f"output_{attack_type}").inc()
            log.warning(
                "layer2.output_threat | composite=%.3f signals=%s pii=%s",
                report.composite_score, report.exfil_signals, report.pii_labels,
            )

        return report

    def scan_output(self, text: str) -> OutputReport:
        """Run Layer 2 without raising — inspect the OutputReport yourself."""
        return self._output_scanner.scan(text)

    # ------------------------------------------------------------------
    # Layer 3 — session-level tracking
    # ------------------------------------------------------------------

    def session_check(self, session_id: str) -> None:
        """Evaluate cumulative session risk. Raises SessionThreatError if flagged.

        Call this after check_input(text, session_id=...) to apply multi-turn
        slow-burn detection on top of per-turn Layer 1 checks.
        """
        session = self._session_tracker.get_or_create(session_id)
        session.check()

    def session_status(self, session_id: str):
        """Return the current SessionStatus without raising."""
        session = self._session_tracker.get_or_create(session_id)
        return session.status()

    def session_reset(self, session_id: str) -> None:
        """Clear threat history for a session (e.g. after user re-authentication)."""
        session = self._session_tracker.get_or_create(session_id)
        session.reset()

    def get_session(self, session_id: str) -> Session:
        """Return the raw Session object for advanced introspection."""
        return self._session_tracker.get_or_create(session_id)

    # ------------------------------------------------------------------
    # Layer 4 — inter-agent message security
    # ------------------------------------------------------------------

    def sign_message(
        self,
        sender_id: str,
        payload: str,
        metadata: dict | None = None,
    ) -> SignedMessage:
        """Create a signed message envelope for *sender_id*."""
        self._require_registry()
        signer = self._registry.signer_for(  # type: ignore[union-attr]
            sender_id,
            algorithm=self._config.layer4.hmac_algorithm,
        )
        msg = signer.sign(payload, metadata)
        log.info("layer4.signed | sender=%s payload_len=%d", sender_id, len(payload))
        return msg

    def verify_message(
        self,
        msg: SignedMessage,
        expected_receiver: str | None = None,
    ) -> None:
        """Verify a SignedMessage — raises AgentAuthError or TrustViolationError."""
        self._require_registry()
        verifier = self._registry.verifier_for(  # type: ignore[union-attr]
            msg.sender_id,
            algorithm=self._config.layer4.hmac_algorithm,
            max_age_seconds=self._config.layer4.max_message_age_seconds,
        )
        if not verifier.verify(msg):
            raise AgentAuthError(
                msg.sender_id,
                "HMAC verification failed or message is stale",
            )
        if (
            expected_receiver
            and self._trust_graph
            and self._config.layer4.enforce_trust_graph
        ):
            self._trust_graph.check(msg.sender_id, expected_receiver)
        log.info("layer4.verified | sender=%s receiver=%s", msg.sender_id, expected_receiver)

    # ------------------------------------------------------------------
    # Combined: full-stack guarded invocation
    # ------------------------------------------------------------------

    def guarded_invoke(
        self,
        agent: Any,
        user_input: str,
        sender_id: str | None = None,
        receiver_id: str | None = None,
        session_id: str | None = None,
        invoke_kwargs: dict | None = None,
    ) -> Any:
        """Full-stack guarded agent invocation across all four layers.

        Execution order
        ---------------
        1. Layer 1 — scan user_input; record into session if session_id given.
        2. Layer 3 — evaluate cumulative session risk (if session_id given).
        3. Layer 4 — sign + verify inter-agent message (if sender/receiver given).
        4. Agent   — invoke the agent.
        5. Layer 2 — scan the agent's output before returning.
        """

        # --- Layer 1: input scan ---
        report = self.check_input(user_input, session_id=session_id)
        log.info("guarded_invoke.layer1_passed | composite=%.3f", report.composite_score)

        # --- Layer 3: session cumulative check ---
        if session_id is not None:
            self.session_check(session_id)
            log.info("guarded_invoke.layer3_passed | session=%s", session_id)

        # --- Layer 4: inter-agent message auth ---
        if sender_id and receiver_id and self._registry:
            msg = self.sign_message(sender_id, user_input)
            self.verify_message(msg, expected_receiver=receiver_id)
            log.info("guarded_invoke.layer4_passed | sender=%s receiver=%s", sender_id, receiver_id)
        elif sender_id or receiver_id:
            log.warning(
                "guarded_invoke.layer4_skipped | sender_id=%r receiver_id=%r registry=%s — "
                "both sender_id and receiver_id are required for Layer 4 enforcement.",
                sender_id, receiver_id, "present" if self._registry else "missing",
            )

        # --- Agent invocation ---
        kwargs = invoke_kwargs or {}
        result = agent.invoke({"input": user_input, **kwargs})

        # --- Layer 2: output scan ---
        output_text: str | None = None
        if isinstance(result, str):
            output_text = result
        elif isinstance(result, dict) and "output" in result:
            output_text = str(result["output"])

        if output_text:
            output_report = self.check_output(output_text)
            log.info(
                "guarded_invoke.layer2_passed | composite=%.3f is_threat=%s",
                output_report.composite_score, output_report.is_threat,
            )

        return result

    # ------------------------------------------------------------------
    # Warm-up / lifecycle
    # ------------------------------------------------------------------

    def warm_up(self) -> None:
        """Pre-compute Layer 1 embedding anchors. Call once at service start."""
        self._sanitizer.warm_up()

    def start_metrics_server(self, port: int = 8000) -> None:
        """Expose Prometheus metrics at http://localhost:{port}/metrics."""
        start_http_server(port)
        log.info("Prometheus metrics available at http://localhost:%d/metrics", port)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_registry(self) -> None:
        if self._registry is None:
            raise RuntimeError(
                "FirewallMiddleware was constructed without an AgentRegistry. "
                "Layer 4 operations are unavailable."
            )
