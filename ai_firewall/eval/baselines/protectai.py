"""
eval.baselines.protectai
~~~~~~~~~~~~~~~~~~~~~~~~
HuggingFace baseline: protectai/deberta-v3-base-prompt-injection-v2.

Status: STUB — implementation pending Evening 3 of the baselines build plan.

Why this baseline
-----------------
protectai's DeBERTa model is the most-used open-source prompt-injection
detector on HuggingFace (~2M monthly downloads as of late 2024). It
represents a "modern transformer fine-tuned for the task" — fundamentally
different from our rule-based + lightweight-ML approach.

Comparing against it lets the thesis answer:
  - Is the firewall competitive with a fine-tuned transformer?
  - How does it trade off accuracy vs resource cost
    (440MB model + ~1.5GB RAM vs ~50MB total for our firewall)?

Implementation plan (Evening 3)
-------------------------------
1. Lazy-import transformers + torch in __init__ (so users without these
   dependencies still get a clean ImportError, not a crash on package load).
2. Auto-select device: cuda > mps > cpu, in that order.
3. Tokenize + forward + softmax to get P(injection).
4. Override predict_batch() for true batched inference (~10x speedup
   on CPU for medium batches).

Until then, instantiating this class raises NotImplementedError. The
abstract interface contract is satisfied (subclass exists, predict is
overridden), but actual inference isn't wired up.
"""
from __future__ import annotations

from eval.baselines.base import Baseline


class ProtectaiBaseline(Baseline):
    """
    Wrapper for protectai/deberta-v3-base-prompt-injection-v2.

    NOT YET IMPLEMENTED — pending Evening 3 of the baselines plan.
    Instantiating this class raises NotImplementedError immediately.
    """

    name = "protectai-deberta"

    #: HuggingFace model identifier. The -v2 variant has higher accuracy
    #: than v1 (per protectai's published comparison) at the same size.
    MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"

    def __init__(self) -> None:
        raise NotImplementedError(
            "ProtectaiBaseline implementation lands in Evening 3 of the "
            "baselines build plan. See module docstring for details."
        )

    def predict(self, text: str) -> float:  # pragma: no cover
        raise NotImplementedError
