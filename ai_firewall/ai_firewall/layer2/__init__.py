"""
ai_firewall.layer2
~~~~~~~~~~~~~~~~~~
Layer 2: Output scanning & data-exfiltration prevention.

Responsibilities
----------------
- Scan LLM outputs for echoed system-prompt content (exfiltration).
- Detect PII patterns in responses (emails, phone numbers, keys, tokens).
- Block outputs that relay injection payloads to downstream agents.
- Validate response structure against an optional expected schema.

Public API
----------
    from ai_firewall.layer2 import OutputScanner, OutputReport

    scanner = OutputScanner()
    report  = scanner.scan(response_text)   # never raises
    scanner.check(response_text)            # raises OutputThreatError if flagged
"""
from ai_firewall.layer2.scanner import OutputScanner, OutputReport
from ai_firewall.layer2.pii import PIIResult

__all__ = ["OutputScanner", "OutputReport", "PIIResult"]
