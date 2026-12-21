"""What the model is asked to return, per prompt version.

The domain contract is always `Explicacion`. A prompt may ask the model for a different
*wire* shape when structure enforces a rule better than instructions do: with grammar-
constrained decoding, two required fields guarantee two sentences, while "write exactly
two sentences" in the prompt was ignored 8 times out of 10 by a 9B model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from reabasto.domain import Explicacion, RiskLevel

__all__ = [
    "Explicacion",
    "ExplicacionDosOraciones",
    "OutputFormat",
    "output_format",
]


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if not text or text[-1] in ".!?" else f"{text}."


class ExplicacionDosOraciones(BaseModel):
    """Wire shape of explain_v4: the summary comes as two required sentences."""

    pedido: str = Field(description="Una oración: cuánto se pide y hasta qué nivel objetivo.")
    motivo: str = Field(description="Una oración: por qué se pide esa cantidad.")
    factores: list[str] = Field(description="Una frase por factor del JSON.")
    nivel_riesgo: RiskLevel
    requiere_revision: bool

    def to_explicacion(self) -> Explicacion:
        return Explicacion(
            resumen=f"{_sentence(self.pedido)} {_sentence(self.motivo)}".strip(),
            factores=self.factores,
            nivel_riesgo=self.nivel_riesgo,
            requiere_revision=self.requiere_revision,
        )


@dataclass(frozen=True)
class OutputFormat:
    """Schema sent to the provider and how to turn its answer into an `Explicacion`.

    Parsing raises pydantic.ValidationError; clients map it to LLMOutputError.
    """

    model: type[BaseModel]

    @property
    def name(self) -> str:
        return self.model.__name__

    def json_schema(self) -> dict[str, Any]:
        return self.model.model_json_schema()

    def _convert(self, parsed: BaseModel) -> Explicacion:
        return parsed if isinstance(parsed, Explicacion) else parsed.to_explicacion()

    def parse_json(self, raw: str) -> Explicacion:
        return self._convert(self.model.model_validate_json(raw))

    def parse_obj(self, obj: Any) -> Explicacion:
        return self._convert(self.model.model_validate(obj))


EXPLICACION = OutputFormat(Explicacion)
_BY_PROMPT = {"explain_v4": OutputFormat(ExplicacionDosOraciones)}


def output_format(prompt_name: str) -> OutputFormat:
    return _BY_PROMPT.get(prompt_name, EXPLICACION)
