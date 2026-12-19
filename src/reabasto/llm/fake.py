from reabasto.llm.base import LLMResult
from reabasto.llm.prompts import load_prompt
from reabasto.llm.schema import Explicacion


class FakeLLMClient:
    """Fixed answers, no network. Records calls so tests can assert on them."""

    model = "fake"

    def __init__(self, explicaciones: list[Explicacion] | None = None):
        self._queue = list(explicaciones or [])
        self.calls: list[tuple[dict, str | None]] = []
        self.prompt_version = load_prompt("explain_v1")[1]

    def explain(self, propuesta: dict, *, feedback: str | None = None) -> LLMResult:
        self.calls.append((propuesta, feedback))
        # Queued answers are consumed in order; the last one repeats.
        if len(self._queue) > 1:
            explicacion = self._queue.pop(0)
        elif self._queue:
            explicacion = self._queue[0]
        else:
            explicacion = Explicacion(
                resumen="Pedido de prueba. Sin datos reales.",
                factores=[],
                nivel_riesgo="bajo",
                requiere_revision=False,
            )
        return LLMResult(
            explicacion=explicacion,
            model=self.model,
            prompt_version=self.prompt_version,
            latency_s=0.0,
            tokens_in=0,
            tokens_out=0,
            raw=explicacion.model_dump_json(),
        )
