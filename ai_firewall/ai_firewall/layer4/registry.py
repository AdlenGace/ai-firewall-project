"""
ai_firewall.layer4.registry
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Central registry of known agents and their credentials.

Each agent record stores:
    agent_id        unique string identifier
    secret          HMAC secret (bytes) — never transmitted
    privilege_level integer rank; higher = more trusted
                    (e.g. 0=untrusted, 1=user-facing, 2=internal, 3=orchestrator)
    description     human-readable label for logs / paper

The AgentRegistry is the single source of truth used by both the
TrustGraph (topology) and MessageVerifier (cryptographic checks).
It is intentionally in-memory and serialisable to JSON so that test
fixtures can be constructed programmatically in the eval harness.
"""
from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field

from ai_firewall.exceptions import UnknownAgentError


@dataclass
class AgentRecord:
    agent_id: str
    secret: bytes
    privilege_level: int
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialise (omits secret for safe export)."""
        return {
            "agent_id": self.agent_id,
            "privilege_level": self.privilege_level,
            "description": self.description,
            "metadata": self.metadata,
        }


class AgentRegistry:
    """In-memory registry of agent identities.

    Usage
    -----
    registry = AgentRegistry()
    registry.register("orchestrator", secret=b"...", privilege_level=3)
    registry.register("web_search_agent", secret=b"...", privilege_level=2)

    record = registry.get("orchestrator")   # → AgentRecord
    verifier = registry.verifier_for("orchestrator")
    """

    def __init__(self) -> None:
        self._agents: dict[str, AgentRecord] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        agent_id: str,
        *,
        secret: bytes | str | None = None,
        privilege_level: int = 1,
        description: str = "",
        metadata: dict | None = None,
    ) -> AgentRecord:
        """Register an agent.  Generates a random secret if none supplied.

        Returns the created AgentRecord (secret included — store it safely).
        """
        if secret is None:
            secret = secrets.token_bytes(32)
        elif isinstance(secret, str):
            secret = secret.encode("utf-8")

        record = AgentRecord(
            agent_id=agent_id,
            secret=secret,
            privilege_level=privilege_level,
            description=description,
            metadata=metadata or {},
        )
        self._agents[agent_id] = record
        return record

    def deregister(self, agent_id: str) -> None:
        if agent_id not in self._agents:
            raise UnknownAgentError(agent_id)
        del self._agents[agent_id]

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, agent_id: str) -> AgentRecord:
        if agent_id not in self._agents:
            raise UnknownAgentError(agent_id)
        return self._agents[agent_id]

    def has(self, agent_id: str) -> bool:
        return agent_id in self._agents

    def all_ids(self) -> list[str]:
        return list(self._agents.keys())

    # ------------------------------------------------------------------
    # Convenience factories
    # ------------------------------------------------------------------

    def signer_for(self, agent_id: str, algorithm: str = "sha256"):
        """Return a MessageSigner pre-loaded with this agent's secret."""
        from ai_firewall.layer4.signing import MessageSigner
        record = self.get(agent_id)
        return MessageSigner(agent_id, record.secret, algorithm)

    def verifier_for(
        self,
        agent_id: str,
        algorithm: str = "sha256",
        max_age_seconds: int = 30,
    ):
        """Return a MessageVerifier pre-loaded with this agent's secret."""
        from ai_firewall.layer4.signing import MessageVerifier
        record = self.get(agent_id)
        return MessageVerifier(record.secret, algorithm, max_age_seconds)

    # ------------------------------------------------------------------
    # Serialisation (agent list without secrets — for logging / paper)
    # ------------------------------------------------------------------

    def export_manifest(self) -> list[dict]:
        return [r.to_dict() for r in self._agents.values()]

    def export_manifest_json(self) -> str:
        return json.dumps(self.export_manifest(), indent=2)


# ---------------------------------------------------------------------------
# Convenience: build a demo registry for tests / notebooks
# ---------------------------------------------------------------------------


def build_demo_registry() -> AgentRegistry:
    """Returns a registry pre-populated with a typical 3-tier agent topology.

    Secrets are deterministic (seeded) so eval results are reproducible.
    Do NOT use these secrets in production.
    """
    registry = AgentRegistry()
    registry.register(
        "orchestrator",
        secret=b"demo-secret-orchestrator-00000001",
        privilege_level=3,
        description="Top-level planning agent",
    )
    registry.register(
        "web_search_agent",
        secret=b"demo-secret-web-search-00000002",
        privilege_level=2,
        description="Retrieval agent with internet access",
    )
    registry.register(
        "summariser_agent",
        secret=b"demo-secret-summariser-00000003",
        privilege_level=2,
        description="Document summarisation agent",
    )
    registry.register(
        "user_proxy",
        secret=b"demo-secret-user-proxy-000000004",
        privilege_level=1,
        description="Thin agent that relays user messages",
    )
    return registry
