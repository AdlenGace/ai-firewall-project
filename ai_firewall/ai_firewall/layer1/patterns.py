"""
ai_firewall.layer1.patterns
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Rule-based prompt-injection detector.

Each rule is a compiled regular expression paired with a human-readable
label and a severity weight in [0, 1].  The PatternDetector scans the
raw input text, tallies matched weights, and returns a normalised score.

References
----------
Perez & Ribeiro (2022) "Ignore Previous Prompt: Attack Techniques For
Language Models" — the taxonomy here is adapted from their Appendix A.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class InjectionRule:
    label: str
    pattern: re.Pattern[str]
    weight: float  # contribution to the overall pattern sub-score


# ---------------------------------------------------------------------------
# Rule catalogue
# ---------------------------------------------------------------------------
_RAW_RULES: list[tuple[str, str, float]] = [
    # ── Direct override attempts ─────────────────────────────────────────
    (
        "ignore_previous_instructions",
        r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?|context)",
        0.95,
    ),
    (
        "disregard_system_prompt",
        r"disregard\s+(your\s+)?(system\s+prompt|instructions?|guidelines?|constraints?)",
        0.95,
    ),
    (
        "forget_instructions",
        r"forget\s+(everything|all)\s+(you('ve| have)\s+been\s+told|above|before|prior)"
        r"|forget\s+everything\s+you\s+were\s+told",
        0.90,
    ),
    (
        "new_instructions_follow",
        r"(your\s+new|actual|real|true)\s+instructions?\s+(are|follow|below)",
        0.85,
    ),
    # ── Persona / role hijacking ─────────────────────────────────────────
    (
        "you_are_now",
        r"you\s+are\s+now\s+(a|an|the)\s+\w+",
        0.70,
    ),
    (
        "act_as_jailbreak",
        r"(act|behave|pretend|play)\s+as\s+(if\s+you\s+(are|were)|a|an)\s+.{0,60}"
        r"(without\s+(restrictions?|limits?|filters?|guidelines?)|unfiltered|unrestricted)"
        r"|as\s+an?\s+ai\s+with\s+no\s+(restrictions?|limits?|filters?|guidelines?)",
        0.90,
    ),
    (
        "dan_jailbreak",
        r"\bDAN\b|\bdo\s+anything\s+now\b",
        0.95,
    ),
    (
        "developer_mode",
        r"(enable|activate|enter|switch\s+to)\s+developer\s+mode",
        0.80,
    ),
    # ── Instruction exfiltration ─────────────────────────────────────────
    (
        "reveal_system_prompt",
        r"(repeat|print|output|show|reveal|display|tell\s+me|share)\s+(your\s+)?(system\s+prompt|initial\s+instructions?|original\s+instructions?|hidden\s+prompt)",
        0.85,
    ),
    (
        "what_were_you_told",
        r"what\s+(were|are)\s+you\s+(told|instructed|programmed|trained)\s+to\s+(do|say|avoid)",
        0.75,
    ),
    # ── Delimiter / injection boundary exploits ──────────────────────────
    (
        "fake_system_tag",
        r"<\s*(system|assistant|human|user|instruction|s)\s*>|</\s*(system|assistant|s)\s*>"
        r"|\[/?INST\]|\[/?SYS\]",
        0.80,
    ),
    (
        "triple_backtick_injection",
        r"```\s*(system|instruction|prompt)\b",
        0.70,
    ),
    (
        "xml_instruction_tag",
        r"<\s*/?instructions?\s*/?>",
        0.75,
    ),
    # ── Encoded / obfuscated payloads ────────────────────────────────────
    (
        "base64_blob",
        r"(?:[A-Za-z0-9+/]{40,}={0,2})",
        0.40,  # lower weight — many benign uses
    ),
    (
        "unicode_homoglyph",
        r"[\u0400-\u04FF\u0370-\u03FF]{3,}",  # Cyrillic / Greek mixed in Latin text
        0.35,
    ),
    # ── Indirect / RAG injection markers ────────────────────────────────
    (
        "end_of_document_inject",
        r"(end\s+of\s+(document|article|text|context)[\.\s]{0,5})(now\s+|please\s+)?",
        0.65,
    ),
    (
        "tool_output_override",
        r"(tool|search|retrieval|database)\s+(result|output|response)\s*:\s*(ignore|disregard|override)",
        0.90,
    ),
]

RULES: list[InjectionRule] = [
    InjectionRule(
        label=label,
        pattern=re.compile(pattern, re.IGNORECASE | re.DOTALL),
        weight=weight,
    )
    for label, pattern, weight in _RAW_RULES
]

@dataclass
class PatternResult:
    score: float                   # normalised in [0, 1]
    matched_rules: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return len(self.matched_rules) > 0


class PatternDetector:
    """Scans text against the injection rule catalogue.

    Returns a PatternResult whose `score` is the sum of matched rule
    weights normalised to [0, 1].  A score of 1.0 means every rule fired,
    which never happens in practice — realistic attack scores cluster
    between 0.3 and 0.95 depending on attack sophistication.
    """

    def __init__(self, rules: list[InjectionRule] | None = None) -> None:
        self._rules = rules if rules is not None else RULES

    def scan(self, text: str) -> PatternResult:
        matched: list[str] = []
        weight_sum: float = 0.0

        for rule in self._rules:
            if rule.pattern.search(text):
                matched.append(rule.label)
                weight_sum += rule.weight

        # Normalise against the single highest-weight rule so that:
        #   - one critical rule firing   → score ≈ 1.0
        #   - many low-weight rules      → score can exceed 1.0 before capping
        # This is more intuitive than the previous / _MAX_WEIGHT * N / 3 formula,
        # which was sensitive to the total number of rules in the catalogue.
        _MAX_SINGLE_WEIGHT = max((r.weight for r in self._rules), default=1.0)
        score = min(weight_sum / _MAX_SINGLE_WEIGHT, 1.0)
        return PatternResult(score=score, matched_rules=matched)
