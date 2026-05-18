"""
eval.baselines.base
~~~~~~~~~~~~~~~~~~~
The Baseline interface — every comparison detector must implement this.

Purpose
-------
The evaluation harness measures how well a detector classifies inputs as
attack vs benign. For the thesis we need to compare our firewall against
reference detectors on identical corpora. To make detectors swappable,
each one is wrapped behind a uniform interface defined here.

A `Baseline` returns a single float in [0, 1] for any input string:
    0.0 = clearly benign
    1.0 = clearly an attack
    values in between = graded suspicion

This scale matches the `composite_score` produced by our own firewall
(see ai_firewall.layer1.sanitizer.ThreatReport), so downstream metrics
code can treat every detector identically when building ROC curves,
computing F1 at a threshold, etc.

Adding a new baseline
---------------------
Create a new file under `eval/baselines/` that defines a subclass of
`Baseline` and implements `predict(text)`. Then register it in
`eval/baselines/__init__.py` so it can be discovered by name.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class BaselinePrediction:
    """
    Optional richer return type — useful when a baseline produces auxiliary
    signals (e.g. matched patterns, sub-scores) that the eval harness wants
    to log alongside the final score.

    For most uses, `Baseline.predict(text) -> float` is sufficient and this
    structure is not required. It exists so individual baselines CAN expose
    more detail without breaking the simple-scalar contract.
    """
    score: float
    """Composite attack probability in [0, 1]."""

    raw: dict | None = None
    """Optional implementation-specific payload (matched rules, logits, etc.)."""


class Baseline(ABC):
    """
    Abstract base class for all comparison detectors.

    Subclasses must:
      1. Set the `name` class attribute (used in result tables and plots).
      2. Implement `predict(text)` to return a float in [0, 1].

    Subclasses MAY:
      - Override `predict_batch(texts)` for efficiency. The default falls
        back to a loop over `predict()`.
      - Override `warm_up()` if there's expensive one-time setup (e.g.
        loading a model) that should happen before the eval timer starts.
    """

    #: Short identifier used in result tables. Must be unique across baselines.
    name: str = "abstract-baseline"

    @abstractmethod
    def predict(self, text: str) -> float:
        """
        Score the given text. Returns a float in [0, 1].

        Implementations must clamp to [0, 1] before returning. The eval
        harness assumes this and downstream metrics will misbehave on
        scores outside the range.
        """
        ...

    def predict_batch(self, texts: Iterable[str]) -> List[float]:
        """
        Score many texts. Default implementation loops; override for speed
        when the underlying model supports true batched inference (e.g.
        HuggingFace transformers).
        """
        return [self.predict(t) for t in texts]

    def warm_up(self) -> None:
        """
        Optional hook for one-time setup (model loading, anchor embedding
        precomputation, etc). Called once before evaluation runs.

        Default is a no-op. Override only if needed.
        """
        return None

    def __repr__(self) -> str:
        return f"<Baseline name={self.name!r}>"
