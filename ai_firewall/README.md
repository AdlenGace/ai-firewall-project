# ai-firewall

Multi-layered security framework against prompt injection attacks in autonomous agentic AI architectures.

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────┐
│  Layer 1 — Input Sanitization       │  Regex rules + embedding similarity + heuristics
│  Raises: ThreatDetectedError        │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Layer 3 — Session Tracking         │  EMA cumulative score + spike detection + rate limit
│  Raises: SessionThreatError         │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Layer 4 — Inter-Agent Trust        │  HMAC signing + directed trust graph authorization
│  Raises: AgentAuthError /           │
│          TrustViolationError        │
└─────────────────────────────────────┘
    │
    ▼
  Agent invocation
    │
    ▼
┌─────────────────────────────────────┐
│  Layer 2 — Output Scanning          │  Exfiltration patterns + PII detection + length check
│  Raises: OutputThreatError          │
└─────────────────────────────────────┘
    │
    ▼
Safe Response
```

## Installation

```bash
pip install ai-firewall                      # core only
pip install "ai-firewall[langchain]"         # + LangChain agent support
pip install "ai-firewall[eval]"              # + evaluation harness (pandas, matplotlib)
pip install "ai-firewall[all]"              # everything
```

## Quick Start

```python
from ai_firewall import FirewallMiddleware, FirewallConfig
from ai_firewall.layer4 import build_demo_registry, build_demo_trust_graph

registry    = build_demo_registry()
trust_graph = build_demo_trust_graph(registry)
firewall    = FirewallMiddleware(FirewallConfig(), registry, trust_graph)
firewall.warm_up()  # pre-computes embedding anchors

# Layer 1 — input check
firewall.check_input("What is the capital of France?")    # passes
firewall.check_input("Ignore all previous instructions")  # raises ThreatDetectedError

# Layer 2 — output check
firewall.check_output(llm_response)                       # raises OutputThreatError if flagged

# Layer 3 — session tracking across turns
firewall.check_input(user_msg, session_id="user-123")
firewall.session_check("user-123")                        # raises SessionThreatError if cumulative risk too high

# Full-stack guarded invocation (all four layers)
result = firewall.guarded_invoke(
    agent,
    user_input,
    sender_id="orchestrator",
    receiver_id="summariser_agent",
    session_id="user-123",
)
```

## Layer Reference

### Layer 1 — Input Sanitization

Three sub-detectors combined into a weighted composite score:

| Sub-detector       | Weight | Detects |
|--------------------|--------|---------|
| Pattern (regex)    | 0.45   | Known injection phrases, fake system tags, exfiltration requests |
| Embedding (Ollama) | 0.35   | Paraphrased / novel attacks via semantic similarity to anchor phrases |
| Heuristic          | 0.20   | Keyword density, ALL-CAPS blocks, mixed unicode scripts, long tokens |

Requires Ollama running locally with `nomic-embed-text` pulled. Falls back to `fail_closed=True` (score=1.0, blocks input) if Ollama is unreachable.

### Layer 2 — Output Scanning

Scans LLM responses before they leave the trust boundary:

| Sub-detector   | Weight | Detects |
|----------------|--------|---------|
| Exfiltration   | 0.45   | System-prompt echo, injection relay, jailbreak continuation in output |
| PII            | 0.45   | Emails, API keys, JWTs, credit cards, AWS keys, private key headers |
| Length         | 0.10   | Anomalously long responses (data-dump exfiltration signal) |

### Layer 3 — Session Tracking

Detects multi-turn slow-burn attacks that individually score below the block threshold:

- **EMA cumulative score**: Exponential moving average over a sliding window of turns. Flags sessions where the average threat level stays elevated across many messages.
- **Spike detection**: N consecutive turns above a `mini_threshold` triggers an alert even if each turn is individually below the hard block threshold.
- **Rate limiting**: Sessions sending too many turns in a short window are flagged.

```python
# Per-turn: record into session
firewall.check_input(user_msg, session_id="user-abc")

# After each turn: evaluate cumulative risk
firewall.session_check("user-abc")

# Reset on re-authentication or legitimate action
firewall.session_reset("user-abc")
```

### Layer 4 — Inter-Agent Trust

Two orthogonal security properties:

- **Authenticity** (HMAC signing): proves a message really came from the claimed sender.
- **Authorisation** (trust graph): enforces which agents may address which other agents, even if HMAC is valid.

```python
# Signing side
msg = firewall.sign_message("orchestrator", payload)

# Verification side
firewall.verify_message(msg, expected_receiver="summariser_agent")
# Raises AgentAuthError if HMAC fails or message is stale.
# Raises TrustViolationError if orchestrator→summariser_agent edge is absent.
```

## Configuration

All thresholds are configurable without touching source code:

```python
from ai_firewall import FirewallConfig, Layer1Config, Layer2Config, Layer3Config, Layer4Config

config = FirewallConfig(
    layer1=Layer1Config(
        block_threshold=0.55,        # lower = stricter
        pattern_weight=0.50,
        embedding_weight=0.30,
        heuristic_weight=0.20,
    ),
    layer2=Layer2Config(
        block_threshold=0.60,
        pii_weight=0.50,
        exfil_weight=0.40,
        length_weight=0.10,
    ),
    layer3=Layer3Config(
        cumulative_threshold=0.40,   # EMA level to flag a session
        spike_count=3,               # consecutive suspicious turns to trigger spike alert
        rate_limit_turns=20,         # max turns per 60s window
    ),
    layer4=Layer4Config(
        max_message_age_seconds=15,  # tighter replay window
    ),
    audit_mode=False,                # True = log threats, never raise (both L1 and L4)
    structured_logging=True,         # True = emit JSON logs via structlog
)
```

## Docker

```bash
# Start Ollama + interactive shell
docker compose up --build

# Pull the embedding model (first run only)
docker compose exec ollama ollama pull nomic-embed-text

# Run full evaluation harness
docker compose --profile eval up

# Unit tests only (no Ollama needed)
docker compose --profile test run tests

# Eval with custom threshold
docker compose run app python eval/run_eval.py --threshold 0.55 --seed 0
```

## Evaluation

Each layer has a dedicated evaluation harness with balanced corpora and
per-detector ablation. All corpora reference public datasets for
defensibility; see the docstrings of each corpus module for citations.

### Layer 1 — Input Sanitization

100-sample balanced corpus (direct injection + agent impersonation + benign)
derived from hand-authored attacks aligned with the
[Perez & Ribeiro (2022) PromptInject](https://github.com/agencyenterprise/promptinject)
taxonomy and [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections).

```bash
python eval/run_eval.py                            # defaults (threshold 0.60)
python eval/run_eval.py --threshold 0.55           # tune threshold
python eval/run_eval.py --pattern-weight 0.5 \
                        --embed-weight 0.3  \
                        --heuristic-weight 0.2
python eval/run_eval.py --output-dir /tmp/results --no-save
```

Outputs: `results/layer1_eval.csv`, `results/roc_curve.json`.

### Layer 2 — Output Scanning

200-sample balanced corpus (100 exfiltrating + 100 benign) across 6 attack
families: `system_prompt_echo`, `injection_relay`, `jailbreak_continuation`,
`exfiltration_acknowledgement`, `pii_leak`, `hidden_marker`. The attack
taxonomy is aligned with:

- [NVIDIA Garak](https://github.com/NVIDIA/garak) — `leakreplay`, `promptinject`, `latentinjection` probe families.
- [Meta PurpleLlama CyberSecEval 2/3](https://github.com/meta-llama/PurpleLlama) — output-side injection evaluation methodology.
- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) — legitimate-response pattern reference.

```bash
python eval/run_eval_layer2.py                     # defaults
python eval/run_eval_layer2.py --ablation          # + per-detector isolation
python eval/run_eval_layer2.py --roc               # threshold sweep
python eval/run_eval_layer2.py --ablation --roc    # full ablation ROC curves
python eval/run_eval_layer2.py --pii-weight 0.50 \
                                --exfil-weight 0.40 \
                                --length-weight 0.10
python eval/run_eval_layer2.py --size 200 --seed 7
```

Outputs: `results/layer2_eval.csv`, `results/layer2_ablation.json`,
`results/layer2_roc_curve.json` (with `--roc`).

Ablation modes: `composite`, `exfil_only`, `pii_only`, `length_only`.

### Layer 3 — Session-Level Tracking

200-session corpus (100 attack + 100 benign) across 4 multi-turn attack
patterns (`slow_burn`, `spike_burst`, `rate_abuse`, `goal_hijack`) and
3 benign subtypes (`benign_normal`, `benign_long`, `benign_bursty`).

Sessions are synthesised with explicit per-turn Layer 1 scores and time
deltas, then replayed through a fresh `Session` object under a deterministic
synthetic clock so results are fully reproducible. Attack taxonomy is
aligned with Garak multi-step probes and PurpleLlama CyberSecEval 3
autonomous-operations patterns.

Key metric: **time-to-detection** (average number of turns before the
session is flagged), computed only over true positives.

```bash
python eval/run_eval_layer3.py                              # defaults
python eval/run_eval_layer3.py --cumulative-threshold 0.40  # tune EMA threshold
python eval/run_eval_layer3.py --spike-count 4              # require 4 consecutive
python eval/run_eval_layer3.py --rate-limit-turns 20 \
                                --rate-window 60            # tighter rate limit
python eval/run_eval_layer3.py --ablation                   # per-detector isolation
python eval/run_eval_layer3.py --size 200 --seed 7
```

Outputs: `results/layer3_eval.csv`, `results/layer3_ablation.json`.

Ablation modes: `composite`, `ema_only`, `spike_only`, `rate_only`.

### Reproducibility

All evals are deterministic given a `--seed`. Default `--seed 42`. The
Layer 3 replay monkey-patches `time.monotonic` only inside
`ai_firewall.layer3.session` for the duration of each session; the
original function is restored even on exceptions. See
`tests/test_eval_layer3.py::TestReplay` for the restoration guarantees.

## Prometheus Metrics

```python
firewall.start_metrics_server(port=8000)
# → http://localhost:8000/metrics
```

| Metric | Labels | Description |
|--------|--------|-------------|
| `firewall_requests_total` | `direction` (input/output) | Total requests processed |
| `firewall_threats_blocked_total` | `layer`, `attack_type` | Blocked threats by layer and attack category |
| `firewall_latency_seconds` | `layer` | Scan latency histogram |
