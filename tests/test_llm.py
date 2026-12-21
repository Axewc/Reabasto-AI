import json

import httpx
import pytest

from reabasto.config import Settings
from reabasto.llm import (
    Explicacion,
    FakeLLMClient,
    GatewayClient,
    LLMError,
    LLMOutputError,
    get_client,
)
from reabasto.llm.prompts import DEFAULT_PROMPT, available_prompts, load_prompt

PROPUESTA = {"sku": "A1", "tienda": 7, "cantidad": 120, "p50": 90.0, "p90": 130.0}
GOOD = {
    "resumen": "Se pide 120 unidades. Cubre el P90 de 130 con lo existente.",
    "factores": ["Promoción activa: sube el pedido"],
    "nivel_riesgo": "bajo",
    "requiere_revision": False,
}


GOOD_EXPLICACION = Explicacion(**GOOD)


def make_client(handler, **kwargs) -> GatewayClient:
    """Client mechanics use the classic `Explicacion` shape (prompts v1-v3)."""
    http = httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler))
    kwargs.setdefault("prompt_name", "explain_v3")
    return GatewayClient("http://test/v1", "qwen-test", http=http, **kwargs)


def reply(content: str, finish: str = "stop"):
    body = {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    }
    return lambda request: httpx.Response(200, json=body)


def test_gateway_parses_valid_json_and_reports_usage():
    result = make_client(reply(json.dumps(GOOD))).explain(PROPUESTA)
    assert result.explicacion.nivel_riesgo == "bajo"
    assert (result.tokens_in, result.tokens_out) == (50, 20)
    assert result.model == "qwen-test"
    assert result.prompt_version.startswith("explain_v3@")


def test_gateway_prompt_version_is_configurable_and_v1_stays_loadable():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return reply(json.dumps(GOOD))(request)

    result = make_client(handler, prompt_name="explain_v1").explain(PROPUESTA)
    assert result.prompt_version.startswith("explain_v1@")
    assert seen["messages"][0]["content"] == load_prompt("explain_v1")[0]


def test_gateway_request_has_schema_no_thinking_and_feedback():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return reply(json.dumps(GOOD))(request)

    make_client(handler).explain(PROPUESTA, feedback="el número 999 no existe")
    assert seen["response_format"]["json_schema"]["name"] == "Explicacion"
    assert seen["reasoning_effort"] == "none"
    assert seen["temperature"] == 0
    assert json.loads(seen["messages"][1]["content"].split("\n")[0]) == PROPUESTA
    assert "999" in seen["messages"][1]["content"]


def test_gateway_invalid_json_is_an_output_error():
    with pytest.raises(LLMOutputError) as e:
        make_client(reply("not json")).explain(PROPUESTA)
    assert e.value.raw == "not json"


def test_gateway_wrong_schema_is_an_output_error():
    bad = json.dumps({**GOOD, "nivel_riesgo": "critico"})
    with pytest.raises(LLMOutputError):
        make_client(reply(bad)).explain(PROPUESTA)


def test_gateway_truncated_output_is_an_output_error():
    with pytest.raises(LLMOutputError):
        make_client(reply("", finish="length")).explain(PROPUESTA)


def test_gateway_http_error_is_an_llm_error():
    client = make_client(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError):
        client.explain(PROPUESTA)


def test_fake_client_replays_queue_and_records_calls():
    a = Explicacion(resumen="a", factores=[], nivel_riesgo="alto", requiere_revision=True)
    b = Explicacion(resumen="b", factores=[], nivel_riesgo="bajo", requiere_revision=False)
    fake = FakeLLMClient([a, b])
    assert [fake.explain(PROPUESTA).explicacion for _ in range(3)] == [a, b, b]
    assert len(fake.calls) == 3


def test_fake_client_raises_queued_errors():
    fake = FakeLLMClient([LLMError("down"), GOOD_EXPLICACION])
    with pytest.raises(LLMError):
        fake.explain(PROPUESTA)
    assert fake.explain(PROPUESTA).explicacion == GOOD_EXPLICACION


def test_get_client_selects_provider():
    assert isinstance(get_client(Settings(llm_provider="fake", _env_file=None)), FakeLLMClient)
    gateway = get_client(Settings(llm_provider="gateway", _env_file=None))
    assert isinstance(gateway, GatewayClient)
    assert gateway.model == "qwen3.5:9b"
    with pytest.raises(ValueError):
        get_client(Settings(llm_provider="anthropic", _env_file=None))


def test_prompt_version_changes_with_content():
    text, version = load_prompt("explain_v1")
    assert text and len(version.split("@")[1]) == 8
    assert load_prompt("explain_v2")[1] != version


def test_released_prompts_are_listed_and_default_exists():
    assert {"explain_v1", "explain_v2", "explain_v3"} <= set(available_prompts())
    assert DEFAULT_PROMPT in available_prompts()


def test_v4_asks_for_two_required_sentences_and_joins_them():
    from reabasto.llm.schema import output_format

    seen = {}
    two = {
        "pedido": "Se piden 40 piezas hasta 55",
        "motivo": "El colchón de seguridad es de 15 unidades.",
        "factores": [],
        "nivel_riesgo": "bajo",
        "requiere_revision": False,
    }

    def handler(request):
        seen.update(json.loads(request.content))
        return reply(json.dumps(two))(request)

    http = httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler))
    client = GatewayClient("http://test/v1", "qwen-test", http=http, prompt_name="explain_v4")
    result = client.explain(PROPUESTA)
    schema = seen["response_format"]["json_schema"]["schema"]
    assert {"pedido", "motivo"} <= set(schema["required"])
    assert result.explicacion.resumen == (
        "Se piden 40 piezas hasta 55. El colchón de seguridad es de 15 unidades."
    )
    assert output_format("explain_v3").name == "Explicacion"
    with pytest.raises(LLMOutputError):
        make_v4 = GatewayClient(
            "http://test/v1",
            "q",
            http=httpx.Client(
                base_url="http://test/v1", transport=httpx.MockTransport(reply(json.dumps(GOOD)))
            ),
            prompt_name="explain_v4",
        )
        make_v4.explain(PROPUESTA)  # a v3-shaped answer is invalid for v4
