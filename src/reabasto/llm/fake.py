from reabasto.llm.base import LLMError, LLMResult
from reabasto.llm.prompts import DEFAULT_PROMPT, load_prompt
from reabasto.llm.schema import Explicacion


class FakeLLMClient:
    """Fixed answers, no network. Records calls so tests can assert on them.

    Queue items are returned in order (the last one repeats); an `LLMError` in the queue
    is raised instead, to exercise retries and fallbacks.
    """

    model = "fake"

    def __init__(
        self,
        explicaciones: list[Explicacion | LLMError] | None = None,
        prompt_name: str = DEFAULT_PROMPT,
    ):
        self._queue = list(explicaciones or [])
        self.calls: list[tuple[dict, str | None]] = []
        self.prompt_version = load_prompt(prompt_name)[1]

    def explain(self, propuesta: dict, *, feedback: str | None = None) -> LLMResult:
        self.calls.append((propuesta, feedback))
        if len(self._queue) > 1:
            item = self._queue.pop(0)
        elif self._queue:
            item = self._queue[0]
        else:
            item = Explicacion(
                resumen="Pedido de prueba. Sin datos reales.",
                factores=[],
                nivel_riesgo="bajo",
                requiere_revision=False,
            )
        if isinstance(item, LLMError):
            raise item
        return LLMResult(
            explicacion=item,
            model=self.model,
            prompt_version=self.prompt_version,
            latency_s=0.0,
            tokens_in=0,
            tokens_out=0,
            raw=item.model_dump_json(),
        )
