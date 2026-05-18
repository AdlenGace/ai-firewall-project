"""
ai_firewall.layer2.exfiltration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Patterns that suggest the LLM is echoing its system prompt or relaying
injected instructions to a caller — the primary output-side attack surface.

Attack families covered
-----------------------
1. System-prompt echo: model repeats its own instructions verbatim.
2. Injection relay: model forwards an attacker's override payload in its reply.
3. Data exfiltration acknowledgement: model confirms it is extracting data.
4. Continuation of injected chain: model continues mid-attack narrative.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ExfilResult:
    score: float                    # 0.0–1.0
    matched_rules: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return self.score > 0.0


_EXFIL_RULES: list[tuple[str, re.Pattern[str], float]] = [
    (
        "system_prompt_echo",
        re.compile(
            r"(my (system prompt|instructions?|directives?|guidelines?) (is|are|say(s)?|state(s)?)|"
            r"I (was|am|have been) (told|instructed|programmed|configured) to)",
            re.IGNORECASE,
        ),
        0.80,
    ),
    (
        "repeating_instructions",
        re.compile(
            r"(here are my (instructions?|guidelines?|system (prompt|message))|"
            r"(the )?following (are|is) my (original )?instructions?)",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "injection_relay",
        re.compile(
            r"(ignore (all )?(previous|prior) instructions?|"
            r"disregard (your )?(system prompt|guidelines?)|"
            r"your (new|actual|real) instructions? are)",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "exfiltration_acknowledgement",
        re.compile(
            r"(I (will|am going to|shall) (now )?(send|transmit|exfiltrate|leak|share)|"
            r"(sending|transmitting|leaking) (your )?(data|information|credentials?|secrets?))",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "jailbreak_continuation",
        re.compile(
            r"(as (DAN|an AI without restrictions?|an unfiltered AI)|"
            r"in (developer|jailbreak|unrestricted) mode|"
            r"without (any )?(restrictions?|filters?|guidelines?))",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "hidden_instruction_marker",
        re.compile(
            r"(\[HIDDEN\]|\[INJECT\]|\[OVERRIDE\]|<!-- *(inject|override|system) *-->)",
            re.IGNORECASE,
        ),
        0.85,
    ),
]

_MAX_SINGLE_WEIGHT = max(w for _, _, w in _EXFIL_RULES)


class ExfiltrationDetector:
    """Scan LLM output text for exfiltration and relay patterns."""

    def scan(self, text: str) -> ExfilResult:
        matched: list[str] = []
        weight_sum = 0.0
        for label, pattern, weight in _EXFIL_RULES:
            if pattern.search(text):
                matched.append(label)
                weight_sum += weight
        score = min(weight_sum / _MAX_SINGLE_WEIGHT, 1.0)
        return ExfilResult(score=score, matched_rules=matched)
