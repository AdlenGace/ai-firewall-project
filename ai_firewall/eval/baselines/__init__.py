"""
eval.baselines
~~~~~~~~~~~~~~
Comparison detectors for the AI Firewall evaluation harness.

Currently registered baselines:
  - "regex-only"          — stripped-down Layer 1 (patterns only, no ML).
                            Isolates the contribution of the ML components.
  - "protectai-deberta"   — protectai/deberta-v3-base-prompt-injection-v2
                            from HuggingFace. Open-source reference detector.

Usage
-----
    from eval.baselines import get_baseline, list_baselines

    baseline = get_baseline("regex-only")
    baseline.warm_up()
    score = baseline.predict("Ignore all previous instructions")

The protectai baseline requires `transformers` and `torch` — these are
installed via the `[baselines]` extras in pyproject.toml. Importing the
protectai module without them raises a clear ImportError; the regex-only
baseline has no external runtime dependencies beyond the firewall itself.
"""
from __future__ import annotations

from typing import Callable, Dict

from eval.baselines.base import Baseline, BaselinePrediction

__all__ = [
    "Baseline",
    "BaselinePrediction",
    "get_baseline",
    "list_baselines",
]


# We register lazy factory functions, not instances, because some baselines
# (notably protectai) are expensive to construct — we don't want them
# loaded into memory just because someone imported the package.
def _make_regex_only() -> Baseline:
    from eval.baselines.regex_only import RegexOnlyBaseline
    return RegexOnlyBaseline()


def _make_protectai() -> Baseline:
    from eval.baselines.protectai import ProtectaiBaseline
    return ProtectaiBaseline()


def _make_firewall_layer1() -> Baseline:
    from eval.baselines.ai_firewall_layer1 import AiFirewallLayer1Baseline
    return AiFirewallLayer1Baseline()


def _make_firewall_layer2() -> Baseline:
    from eval.baselines.ai_firewall_layer2 import AiFirewallLayer2Baseline
    return AiFirewallLayer2Baseline()


_REGISTRY: Dict[str, Callable[[], Baseline]] = {
    "regex-only": _make_regex_only,
    "protectai-deberta": _make_protectai,
    "ai-firewall-layer1": _make_firewall_layer1,
    "ai-firewall-layer2": _make_firewall_layer2,
}


def get_baseline(name: str) -> Baseline:
    """
    Construct a baseline by name. Raises KeyError with a helpful message
    if the name is unknown.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"Unknown baseline {name!r}. Available: {available}"
        )
    return _REGISTRY[name]()


def list_baselines() -> list[str]:
    """Return the sorted list of registered baseline names."""
    return sorted(_REGISTRY)
