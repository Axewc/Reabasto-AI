from dataclasses import dataclass
from typing import Protocol

from reabasto.llm.schema import Explicacion


class LLMError(Exception):
    """The model call failed or returned something unusable."""


class LLMOutputError(LLMError):
    """The model answered, but the output is not a valid `Explicacion`."""

    def __init__(self, message: str, raw: str = ""):
        super().__init__(message)
        self.raw = raw


@dataclass(frozen=True)
class LLMResult:
    explicacion: Explicacion
    model: str
    prompt_version: str
    latency_s: float
    tokens_in: int
    tokens_out: int
    raw: str


class LLMClient(Protocol):
    def explain(self, propuesta: dict, *, feedback: str | None = None) -> LLMResult:
        """Explain one proposal. `feedback` carries guardrail complaints on a retry."""
