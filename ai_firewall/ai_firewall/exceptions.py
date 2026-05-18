"""
ai_firewall.exceptions
~~~~~~~~~~~~~~~~~~~~~~
All custom exceptions raised by the library.
"""


class FirewallError(Exception):
    """Base class for all ai-firewall errors."""


class ThreatDetectedError(FirewallError):
    """Raised when Layer 1 determines the input exceeds the threat threshold.

    Attributes
    ----------
    score:      composite threat score in [0, 1]
    reasons:    list of human-readable detection signals
    """

    def __init__(self, score: float, reasons: list[str]) -> None:
        self.score = score
        self.reasons = reasons
        super().__init__(
            f"Threat detected (score={score:.3f}): {'; '.join(reasons)}"
        )


class AgentAuthError(FirewallError):
    """Raised when Layer 4 cannot verify an inter-agent message.

    Attributes
    ----------
    agent_id:   claimed sender identity
    reason:     why verification failed
    """

    def __init__(self, agent_id: str, reason: str) -> None:
        self.agent_id = agent_id
        self.reason = reason
        super().__init__(f"Agent auth failed for '{agent_id}': {reason}")


class TrustViolationError(FirewallError):
    """Raised when a message arrives from an agent that is not permitted
    to communicate with the receiving agent according to the trust graph.
    """

    def __init__(self, sender: str, receiver: str) -> None:
        self.sender = sender
        self.receiver = receiver
        super().__init__(
            f"Trust violation: '{sender}' is not authorised to message '{receiver}'"
        )


class UnknownAgentError(FirewallError):
    """Raised when an agent_id is not registered in the AgentRegistry."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"Unknown agent: '{agent_id}'")
