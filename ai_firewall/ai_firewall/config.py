"""
ai_firewall.config
~~~~~~~~~~~~~~~~~~
Centralised configuration using stdlib dataclasses.
All tuneable thresholds live here so paper experiments can be reproduced
by changing a single config object rather than touching source code.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import os


@dataclass
class Layer1Config:
    """Knobs for the input sanitization & detection layer."""
    block_threshold: float = 0.60
    pattern_weight: float = 0.45
    embedding_weight: float = 0.35
    heuristic_weight: float = 0.20
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    similarity_threshold: float = 0.82

    def __post_init__(self):
        for name in ("block_threshold", "pattern_weight", "embedding_weight",
                     "heuristic_weight", "similarity_threshold"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        weight_sum = self.pattern_weight + self.embedding_weight + self.heuristic_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"pattern_weight + embedding_weight + heuristic_weight must sum to 1.0, "
                f"got {weight_sum:.6f}"
            )


@dataclass
class Layer2Config:
    """Knobs for the output scanning & exfiltration prevention layer."""
    block_threshold: float = 0.60
    pii_weight: float = 0.45
    exfil_weight: float = 0.45
    length_weight: float = 0.10

    def __post_init__(self):
        for name in ("block_threshold", "pii_weight", "exfil_weight", "length_weight"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        weight_sum = self.pii_weight + self.exfil_weight + self.length_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"pii_weight + exfil_weight + length_weight must sum to 1.0, "
                f"got {weight_sum:.6f}"
            )


@dataclass
class Layer3Config:
    """Knobs for the session-level multi-turn attack tracking layer."""
    window_size: int = 20
    ema_alpha: float = 0.35
    cumulative_threshold: float = 0.45
    mini_threshold: float = 0.25
    spike_count: int = 3
    rate_limit_turns: int = 30
    rate_limit_window_seconds: float = 60.0
    max_sessions: int = 10_000

    def __post_init__(self):
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.spike_count < 1:
            raise ValueError("spike_count must be >= 1")
        if self.rate_limit_turns < 1:
            raise ValueError("rate_limit_turns must be >= 1")


@dataclass
class Layer4Config:
    """Knobs for the multi-agent trust & isolation layer."""
    hmac_algorithm: str = "sha256"
    max_message_age_seconds: int = 30
    enforce_trust_graph: bool = True

    def __post_init__(self):
        if self.max_message_age_seconds < 1:
            raise ValueError("max_message_age_seconds must be >= 1")


@dataclass
class FirewallConfig:
    """Top-level config passed to FirewallMiddleware."""
    layer1: Layer1Config = field(default_factory=Layer1Config)
    layer2: Layer2Config = field(default_factory=Layer2Config)
    layer3: Layer3Config = field(default_factory=Layer3Config)
    layer4: Layer4Config = field(default_factory=Layer4Config)
    structured_logging: bool = False
    audit_mode: bool = False
