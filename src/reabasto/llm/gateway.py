import time

import httpx
from pydantic import ValidationError

from reabasto.llm.base import LLMError, LLMOutputError, LLMResult
from reabasto.llm.prompts import DEFAULT_PROMPT, build_user_message, load_prompt
from reabasto.llm.schema import output_format


class GatewayClient:
    """OpenAI-compatible chat client; used with Ollama (qwen3.5:9b) in development.

    Asks for JSON constrained by the `Explicacion` schema and validates it with Pydantic.
    Qwen 3.5 is a reasoning model: with thinking on, it can burn the whole token budget
    and return an empty `content`, so reasoning is off by default (`reasoning_effort`).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        *,
        reasoning_effort: str = "none",
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
        prompt_name: str = DEFAULT_PROMPT,
        http: httpx.Client | None = None,
    ):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self._system, self.prompt_version = load_prompt(prompt_name)
        self.output = output_format(prompt_name)
        self._http = http or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )

    def explain(self, propuesta: dict, *, feedback: str | None = None) -> LLMResult:
        user = build_user_message(propuesta, feedback)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": self.output.name, "schema": self.output.json_schema()},
            },
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort

        start = time.perf_counter()
        try:
            resp = self._http.post("/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise LLMError(f"gateway call failed: {e}") from e
        latency = time.perf_counter() - start

        raw = choice["message"].get("content") or ""
        if choice.get("finish_reason") == "length":
            raise LLMOutputError("output cut off by max_tokens", raw)
        try:
            explicacion = self.output.parse_json(raw)
        except ValidationError as e:
            raise LLMOutputError(
                f"invalid {self.output.name}: {e.error_count()} error(s)", raw
            ) from e

        usage = data.get("usage", {})
        return LLMResult(
            explicacion=explicacion,
            model=self.model,
            prompt_version=self.prompt_version,
            latency_s=latency,
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_out=usage.get("completion_tokens", 0),
            raw=raw,
        )
