"""
ai_firewall.layer4.trust_graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Directed trust graph that enforces which agents may send messages to
which other agents.

Design rationale
----------------
The HMAC layer (signing.py) proves *authenticity* — the message really
came from who it claims.  The trust graph enforces *authorisation* — even
an authentic message from a known agent should be rejected if that agent
is not permitted to address the receiver.

This separates two orthogonal security concerns and is the key novelty
of Layer 4 as described in §4.2 of the paper.

Graph semantics
---------------
- Nodes: agent_id strings (must be registered in AgentRegistry).
- Directed edge A → B means A is authorised to send messages to B.
- privilege_level is enforced as an additional constraint: the sender's
  privilege_level must be >= min_privilege on the edge (default 0).

Attack scenario covered
-----------------------
Agent impersonation: even if an attacker crafts a message claiming to be
from "web_search_agent", the trust graph check ensures that if
"web_search_agent" has no edge to "orchestrator", the orchestrator will
reject it regardless of whether the HMAC is valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from ai_firewall.exceptions import TrustViolationError, UnknownAgentError
from ai_firewall.layer4.registry import AgentRegistry


@dataclass
class TrustEdge:
    sender: str
    receiver: str
    min_privilege: int = 0
    label: str = ""


class TrustGraph:
    """Directed authorisation graph for inter-agent communication.

    Parameters
    ----------
    registry:   AgentRegistry used to validate agent IDs and privilege levels.
    enforce:    If False, violations are logged but not raised (audit mode).
    """

    def __init__(self, registry: AgentRegistry, enforce: bool = True) -> None:
        self._registry = registry
        self._enforce = enforce
        self._graph: nx.DiGraph = nx.DiGraph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def add_edge(
        self,
        sender: str,
        receiver: str,
        min_privilege: int = 0,
        label: str = "",
    ) -> None:
        """Allow *sender* to send messages to *receiver*.

        Raises UnknownAgentError if either ID is not in the registry.
        """
        for agent_id in (sender, receiver):
            if not self._registry.has(agent_id):
                raise UnknownAgentError(agent_id)
        self._graph.add_edge(
            sender,
            receiver,
            min_privilege=min_privilege,
            label=label,
        )

    def remove_edge(self, sender: str, receiver: str) -> None:
        if self._graph.has_edge(sender, receiver):
            self._graph.remove_edge(sender, receiver)

    def add_edges_from(self, edges: list[TrustEdge]) -> None:
        for e in edges:
            self.add_edge(e.sender, e.receiver, e.min_privilege, e.label)

    # ------------------------------------------------------------------
    # Authorisation check
    # ------------------------------------------------------------------

    def is_authorised(self, sender: str, receiver: str) -> bool:
        """Return True iff sender may communicate with receiver.

        Also validates that the sender's privilege_level satisfies the
        edge's min_privilege constraint.
        """
        if not self._graph.has_edge(sender, receiver):
            return False
        edge_data = self._graph[sender][receiver]
        min_priv = edge_data.get("min_privilege", 0)
        try:
            sender_record = self._registry.get(sender)
        except UnknownAgentError:
            return False
        return sender_record.privilege_level >= min_priv

    def check(self, sender: str, receiver: str) -> None:
        """Assert that sender may communicate with receiver.

        Raises TrustViolationError (if enforce=True) or logs a warning.
        """
        if not self.is_authorised(sender, receiver):
            if self._enforce:
                raise TrustViolationError(sender, receiver)
            # audit mode: log only
            import logging
            logging.getLogger(__name__).warning(
                'trust_violation_audit | sender=%s receiver=%s', sender, receiver
            )

    # ------------------------------------------------------------------
    # Introspection helpers (useful for paper diagrams)
    # ------------------------------------------------------------------

    def successors(self, agent_id: str) -> list[str]:
        """Agents that *agent_id* is authorised to send to."""
        return list(self._graph.successors(agent_id))

    def predecessors(self, agent_id: str) -> list[str]:
        """Agents that may send to *agent_id*."""
        return list(self._graph.predecessors(agent_id))

    def to_adjacency_dict(self) -> dict[str, list[str]]:
        return {n: list(self._graph.successors(n)) for n in self._graph.nodes}

    def edge_count(self) -> int:
        return self._graph.number_of_edges()


# ---------------------------------------------------------------------------
# Convenience: build the demo trust graph matching the demo registry
# ---------------------------------------------------------------------------


def build_demo_trust_graph(registry: AgentRegistry) -> TrustGraph:
    """
    Topology:

        user_proxy ──► orchestrator ──► web_search_agent
                              │
                              └──────► summariser_agent

    The orchestrator can also receive results back from sub-agents.
    user_proxy may NOT directly address sub-agents (privilege isolation).
    """
    tg = TrustGraph(registry, enforce=True)
    tg.add_edges_from([
        TrustEdge("user_proxy", "orchestrator", min_privilege=1, label="user→orch"),
        TrustEdge("orchestrator", "web_search_agent", min_privilege=2, label="orch→search"),
        TrustEdge("orchestrator", "summariser_agent", min_privilege=2, label="orch→summariser"),
        TrustEdge("web_search_agent", "orchestrator", min_privilege=2, label="search→orch"),
        TrustEdge("summariser_agent", "orchestrator", min_privilege=2, label="summariser→orch"),
    ])
    return tg
