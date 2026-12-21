import json

import boto3
import pytest
from botocore.stub import ANY, Stubber

from reabasto.config import Settings
from reabasto.llm import BedrockClient, LLMError, LLMOutputError, get_client
from reabasto.llm.bedrock import TOOL_NAME, extract_json_text

MODEL = "us.anthropic.claude-test-v1:0"
PROPUESTA = {"sku": 105574, "tienda": 45, "cantidad": 43, "p50": 40.0, "p90": 55.0}
GOOD = {
    "resumen": "Se piden 43 piezas. La posición no cubre el P50 de 40.",
    "factores": ["Venta de hace una semana: sube 3.2 unidades"],
    "nivel_riesgo": "alto",
    "requiere_revision": False,
}
USAGE = {"inputTokens": 310, "outputTokens": 72, "totalTokens": 382}


# Client mechanics are tested with the classic `Explicacion` shape (prompts v1-v3);
# the two-sentence wire shape of v4 has its own test.
CLASSIC = "explain_v3"


def converse_response(content: list[dict], stop: str = "tool_use") -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": USAGE,
        "metrics": {"latencyMs": 900},
    }


def tool_block(payload: dict) -> dict:
    return {"toolUse": {"toolUseId": "t1", "name": TOOL_NAME, "input": payload}}


@pytest.fixture
def stubbed():
    # Dummy credentials: the Stubber answers before any request is signed or sent.
    raw = boto3.client(
        "bedrock-runtime",
        region_name="us-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    with Stubber(raw) as stub:
        yield BedrockClient(MODEL, client=raw, prompt_name=CLASSIC), stub
        stub.assert_no_pending_responses()


def test_forced_tool_happy_path_reports_usage(stubbed):
    client, stub = stubbed
    expected = {
        "modelId": MODEL,
        "system": ANY,
        "messages": ANY,
        "inferenceConfig": {"maxTokens": 1024, "temperature": 0},
        "toolConfig": ANY,
    }
    stub.add_response("converse", converse_response([tool_block(GOOD)]), expected)
    result = client.explain(PROPUESTA)
    assert result.explicacion.nivel_riesgo == "alto"
    assert (result.tokens_in, result.tokens_out) == (310, 72)
    assert result.model == MODEL
    assert json.loads(result.raw) == GOOD


def test_request_forces_the_explicacion_tool_and_carries_feedback():
    client = BedrockClient(MODEL, client=object(), prompt_name=CLASSIC)
    req = client.request(PROPUESTA, feedback="el número 999 no existe")
    tool = req["toolConfig"]["tools"][0]["toolSpec"]
    assert tool["name"] == TOOL_NAME
    assert set(tool["inputSchema"]["json"]["required"]) == set(GOOD)
    assert req["toolConfig"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    user = req["messages"][0]["content"][0]["text"]
    assert json.loads(user.split("\n")[0]) == PROPUESTA and "999" in user
    assert (
        "toolChoice" not in BedrockClient(MODEL, force_tool=False).request(PROPUESTA)["toolConfig"]
    )


def test_text_answer_falls_back_to_json_parsing(stubbed):
    client, stub = stubbed
    text = f"Aquí está:\n```json\n{json.dumps(GOOD, ensure_ascii=False)}\n```"
    stub.add_response("converse", converse_response([{"text": text}], stop="end_turn"))
    result = client.explain(PROPUESTA)
    assert result.explicacion.resumen == GOOD["resumen"]
    assert result.raw == text


def test_invalid_tool_input_is_an_output_error(stubbed):
    client, stub = stubbed
    stub.add_response("converse", converse_response([tool_block({**GOOD, "nivel_riesgo": "x"})]))
    with pytest.raises(LLMOutputError) as e:
        client.explain(PROPUESTA)
    assert '"x"' in e.value.raw


def test_unparseable_text_is_an_output_error(stubbed):
    client, stub = stubbed
    stub.add_response("converse", converse_response([{"text": "no sé"}], stop="end_turn"))
    with pytest.raises(LLMOutputError) as e:
        client.explain(PROPUESTA)
    assert e.value.raw == "no sé"


def test_max_tokens_is_an_output_error(stubbed):
    client, stub = stubbed
    stub.add_response("converse", converse_response([{"text": '{"resumen": "Se'}], "max_tokens"))
    with pytest.raises(LLMOutputError, match="maxTokens"):
        client.explain(PROPUESTA)


@pytest.mark.parametrize(
    ("code", "status"),
    [("ThrottlingException", 429), ("AccessDeniedException", 403), ("ValidationException", 400)],
)
def test_client_errors_are_llm_errors(stubbed, code, status):
    client, stub = stubbed
    stub.add_client_error("converse", service_error_code=code, http_status_code=status)
    with pytest.raises(LLMError, match=code) as e:
        client.explain(PROPUESTA)
    assert not isinstance(e.value, LLMOutputError)


def test_boto_client_is_created_lazily(monkeypatch):
    created = []
    monkeypatch.setattr(boto3, "Session", lambda **kw: created.append(kw) or _FakeSession())
    client = BedrockClient(MODEL, region="eu-central-1", profile="reabasto")
    assert created == []
    assert client.client == "bedrock-runtime-client"
    assert created == [{"profile_name": "reabasto", "region_name": "eu-central-1"}]


class _FakeSession:
    def client(self, service, config=None):
        return f"{service}-client"


def test_empty_profile_uses_the_default_chain(monkeypatch):
    created = []
    monkeypatch.setattr(boto3, "Session", lambda **kw: created.append(kw) or _FakeSession())
    _ = BedrockClient(MODEL).client
    assert created[0]["profile_name"] is None


def test_extract_json_text_handles_prose_and_fences():
    assert extract_json_text('ok {"a": 1} fin') == '{"a": 1}'
    assert extract_json_text('```\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json_text("nada") == "nada"


def test_get_client_bedrock_requires_model_id():
    with pytest.raises(ValueError, match="BEDROCK_MODEL_ID"):
        get_client(Settings(llm_provider="bedrock", bedrock_model_id="", _env_file=None))
    client = get_client(
        Settings(
            llm_provider="bedrock",
            bedrock_model_id=MODEL,
            bedrock_region="us-east-1",
            aws_profile="dev",
            _env_file=None,
        )
    )
    assert isinstance(client, BedrockClient)
    assert (client.model, client.region, client.profile) == (MODEL, "us-east-1", "dev")
    assert client._client is None  # nothing touched AWS


def test_v4_tool_schema_and_parse_join_two_sentences():
    from reabasto.llm.bedrock import parse_converse_output, tool_config
    from reabasto.llm.schema import output_format

    fmt = output_format("explain_v4")
    schema = tool_config(True, fmt)["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert {"pedido", "motivo"} <= set(schema["required"])
    response = {
        "stopReason": "tool_use",
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "registrar_explicacion",
                            "input": {
                                "pedido": "Se piden 40 piezas",
                                "motivo": "Cubre el P90",
                                "factores": [],
                                "nivel_riesgo": "bajo",
                                "requiere_revision": False,
                            },
                        }
                    }
                ]
            }
        },
    }
    explicacion, _ = parse_converse_output(response, fmt)
    assert explicacion.resumen == "Se piden 40 piezas. Cubre el P90."
