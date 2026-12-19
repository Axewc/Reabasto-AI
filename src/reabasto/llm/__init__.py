from reabasto.config import Settings
from reabasto.llm.base import LLMClient, LLMError, LLMOutputError, LLMResult
from reabasto.llm.bedrock import BedrockClient
from reabasto.llm.explainer import ExplanationService, fallback_explanation
from reabasto.llm.fake import FakeLLMClient
from reabasto.llm.gateway import GatewayClient
from reabasto.llm.guardrail import GuardrailResult, check_explanation, expected_risk
from reabasto.llm.prompts import DEFAULT_PROMPT
from reabasto.llm.schema import Explicacion

__all__ = [
    "BedrockClient",
    "DEFAULT_PROMPT",
    "Explicacion",
    "ExplanationService",
    "FakeLLMClient",
    "GatewayClient",
    "GuardrailResult",
    "LLMClient",
    "LLMError",
    "LLMOutputError",
    "LLMResult",
    "check_explanation",
    "expected_risk",
    "fallback_explanation",
    "get_client",
    "get_explainer",
]


def get_client(settings: Settings | None = None, *, prompt: str | None = None) -> LLMClient:
    s = settings or Settings()
    prompt = prompt or s.llm_prompt
    if s.llm_provider == "fake":
        return FakeLLMClient(prompt_name=prompt)
    if s.llm_provider == "gateway":
        return GatewayClient(
            s.gateway_base_url,
            s.llm_model,
            s.gateway_api_key,
            reasoning_effort=s.llm_reasoning_effort,
            timeout_s=s.llm_timeout_s,
            prompt_name=prompt,
        )
    if s.llm_provider == "bedrock":
        if not s.bedrock_model_id:
            raise ValueError(
                "LLM_PROVIDER=bedrock needs BEDROCK_MODEL_ID (e.g. a Bedrock model or "
                "inference profile id); credentials come from the AWS default chain"
            )
        return BedrockClient(
            s.bedrock_model_id,
            region=s.bedrock_region,
            profile=s.aws_profile,
            timeout_s=s.llm_timeout_s,
            prompt_name=prompt,
        )
    raise ValueError(
        f"unknown LLM_PROVIDER {s.llm_provider!r} (use 'gateway', 'bedrock' or 'fake')"
    )


def get_explainer(
    settings: Settings | None = None, *, prompt: str | None = None
) -> ExplanationService:
    """The `domain.Explainer` the API should use."""
    return ExplanationService(get_client(settings, prompt=prompt))
