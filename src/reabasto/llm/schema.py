from typing import Literal

from pydantic import BaseModel, Field


class Explicacion(BaseModel):
    """Structured business explanation of one replenishment proposal."""

    resumen: str = Field(description="Two sentences in Spanish for a purchasing analyst.")
    factores: list[str] = Field(description="Main drivers of the order, in business language.")
    nivel_riesgo: Literal["bajo", "medio", "alto"]
    requiere_revision: bool
