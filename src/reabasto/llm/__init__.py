from reabasto.config import Settings
from reabasto.llm.base import LLMClient, LLMError, LLMOutputError, LLMResult
from reabasto.llm.fake import FakeLLMClient
from reabasto.llm.gateway import GatewayClient
from reabasto.llm.schema import Explicacion

__all__ = [
    "Explicacion",
    "FakeLLMClient",
    "GatewayClient",
    "LLMClient",
    "LLMError",
    "LLMOutputError",
    "LLMResult",
    "get_client",
]


def get_client(settings: Settings | None = None) -> LLMClient:
    s = settings or Settings()
    if s.llm_provider == "fake":
        return FakeLLMClient()
    if s.llm_provider == "gateway":
        return GatewayClient(
            s.gateway_base_url,
            s.llm_model,
            s.gateway_api_key,
            reasoning_effort=s.llm_reasoning_effort,
            timeout_s=s.llm_timeout_s,
        )
    raise ValueError(f"unknown LLM_PROVIDER {s.llm_provider!r} (use 'gateway' or 'fake')")
