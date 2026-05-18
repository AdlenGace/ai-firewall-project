"""
ai_firewall.layer4.signing
~~~~~~~~~~~~~~~~~~~~~~~~~~
HMAC-SHA256 message signing for inter-agent communication.

Every message passed between agents in the pipeline is wrapped in a
SignedMessage envelope.  The envelope binds:

    sender_id   — registered identity of the sending agent
    payload     — the actual message content (arbitrary string / JSON)
    timestamp   — Unix time at signing (used for replay-attack prevention)
    nonce       — random 16-byte value (extra replay protection)
    signature   — HMAC-SHA256(key, canonical_string)

The canonical string is:
    "{sender_id}|{timestamp}|{nonce}|{payload}"

Threat model
------------
This directly addresses the *agent impersonation* attack class:
a malicious external input or a compromised downstream agent cannot
forge a valid signature without knowing the shared secret assigned
to the legitimate sender in the AgentRegistry.

See Layer4Config.max_message_age_seconds for the replay window.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# SignedMessage envelope
# ---------------------------------------------------------------------------


@dataclass
class SignedMessage:
    sender_id: str
    payload: str
    timestamp: float
    nonce: str
    signature: str
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "sender_id": self.sender_id,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "nonce": self.nonce,
            "signature": self.signature,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "SignedMessage":
        return cls(
            sender_id=d["sender_id"],
            payload=d["payload"],
            timestamp=float(d["timestamp"]),
            nonce=d["nonce"],
            signature=d["signature"],
            metadata=d.get("metadata", {}),
        )

    @classmethod
    def from_json(cls, s: str) -> "SignedMessage":
        return cls.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# Canonical string & HMAC helpers
# ---------------------------------------------------------------------------


def _canonical(sender_id: str, timestamp: float, nonce: str, payload: str) -> str:
    return f"{sender_id}|{timestamp}|{nonce}|{payload}"


def _compute_hmac(secret: bytes, canonical: str, algorithm: str = "sha256") -> str:
    mac = hmac.new(secret, canonical.encode("utf-8"), algorithm)
    return mac.hexdigest()


# ---------------------------------------------------------------------------
# MessageSigner — used by the sending agent
# ---------------------------------------------------------------------------


class MessageSigner:
    """Signs outgoing messages on behalf of a registered agent.

    Parameters
    ----------
    agent_id:   The sending agent's registered identity.
    secret:     The HMAC secret assigned to this agent (bytes or str).
    algorithm:  HMAC digest algorithm (default sha256).
    """

    def __init__(
        self,
        agent_id: str,
        secret: bytes | str,
        algorithm: str = "sha256",
    ) -> None:
        self.agent_id = agent_id
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        self._algorithm = algorithm

    def sign(self, payload: str, metadata: dict | None = None) -> SignedMessage:
        """Wrap *payload* in a signed envelope."""
        ts = time.time()
        nonce = os.urandom(16).hex()
        canonical = _canonical(self.agent_id, ts, nonce, payload)
        sig = _compute_hmac(self._secret, canonical, self._algorithm)
        return SignedMessage(
            sender_id=self.agent_id,
            payload=payload,
            timestamp=ts,
            nonce=nonce,
            signature=sig,
            metadata=metadata or {},
        )


# ---------------------------------------------------------------------------
# MessageVerifier — used by the receiving agent / middleware
# ---------------------------------------------------------------------------


class MessageVerifier:
    """Verifies incoming SignedMessage envelopes.

    Parameters
    ----------
    secret:              The HMAC secret of the *claimed* sender.
    algorithm:           Must match the signer's algorithm.
    max_age_seconds:     Reject messages older than this (replay prevention).
    """

    def __init__(
        self,
        secret: bytes | str,
        algorithm: str = "sha256",
        max_age_seconds: int = 30,
    ) -> None:
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        self._algorithm = algorithm
        self._max_age = max_age_seconds

    def verify(self, msg: SignedMessage) -> bool:
        """Return True iff the message is authentic and fresh.

        Does NOT raise — callers should raise AgentAuthError on False.
        """
        # 1. Freshness check
        age = time.time() - msg.timestamp
        if age > self._max_age or age < -5:  # allow small clock skew
            return False

        # 2. HMAC comparison (constant-time)
        canonical = _canonical(msg.sender_id, msg.timestamp, msg.nonce, msg.payload)
        expected = _compute_hmac(self._secret, canonical, self._algorithm)
        return hmac.compare_digest(expected, msg.signature)
