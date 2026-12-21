"""AWS Bedrock client (future deployment target) through the Converse API.

Structured output is forced with a single tool whose ``inputSchema`` is the
``Explicacion`` JSON schema and ``toolChoice`` pointing at it. Some Bedrock models do not
support a forced tool choice; for those pass ``force_tool=False`` (the tool stays
available and the model may answer in text, which is parsed as JSON).

Credentials always come from the boto3 default chain or a named profile, never from
``.env`` keys. The boto3 client is created lazily so importing or constructing this class
never touches AWS; tests inject a client wrapped in ``botocore.stub.Stubber``.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from pydantic import ValidationError

from reabasto.llm.base import LLMError, LLMOutputError, LLMResult
from reabasto.llm.prompts import DEFAULT_PROMPT, build_user_message, load_prompt
from reabasto.llm.schema import EXPLICACION, Explicacion, OutputFormat, output_format

TOOL_NAME = "registrar_explicacion"
TOOL_DESCRIPTION = "Registra la explicación estructurada de la propuesta de reabasto."


def tool_config(force_tool: bool = True, output: OutputFormat = EXPLICACION) -> dict:
    spec = {
        "toolSpec": {
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "inputSchema": {"json": output.json_schema()},
        }
    }
    config: dict[str, Any] = {"tools": [spec]}
    if force_tool:
        config["toolChoice"] = {"tool": {"name": TOOL_NAME}}
    return config


def extract_json_text(text: str) -> str:
    """Strip markdown fences / prose around the first JSON object of a text answer."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def parse_converse_output(
    response: dict, output: OutputFormat = EXPLICACION
) -> tuple[Explicacion, str]:
    """(explanation, raw) from a Converse response; tool input first, then text JSON."""
    content = response.get("output", {}).get("message", {}).get("content", [])
    tool_inputs = [
        block["toolUse"]["input"]
        for block in content
        if "toolUse" in block and block["toolUse"].get("name") == TOOL_NAME
    ]
    text = "".join(block.get("text", "") for block in content)
    if response.get("stopReason") == "max_tokens":
        raw = json.dumps(tool_inputs[0], ensure_ascii=False) if tool_inputs else text
        raise LLMOutputError("output cut off by maxTokens", raw)
    try:
        if tool_inputs:
            raw = json.dumps(tool_inputs[0], ensure_ascii=False)
            return output.parse_obj(tool_inputs[0]), raw
        raw = text
        return output.parse_json(extract_json_text(text)), raw
    except ValidationError as e:
        raise LLMOutputError(f"invalid {output.name}: {e.error_count()} error(s)", raw) from e


class BedrockClient:
    def __init__(
        self,
        model_id: str,
        *,
        region: str = "us-west-2",
        profile: str = "",
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
        force_tool: bool = True,
        prompt_name: str = DEFAULT_PROMPT,
        client: Any = None,
    ):
        if not model_id:
            raise ValueError("BedrockClient needs a model id (BEDROCK_MODEL_ID)")
        self.model = model_id
        self.region = region
        self.profile = profile
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.force_tool = force_tool
        self._system, self.prompt_version = load_prompt(prompt_name)
        self.output = output_format(prompt_name)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            from botocore.config import Config

            session = boto3.Session(profile_name=self.profile or None, region_name=self.region)
            self._client = session.client(
                "bedrock-runtime",
                config=Config(read_timeout=self.timeout_s, retries={"mode": "standard"}),
            )
        return self._client

    def request(self, propuesta: dict, feedback: str | None = None) -> dict:
        return {
            "modelId": self.model,
            "system": [{"text": self._system}],
            "messages": [
                {"role": "user", "content": [{"text": build_user_message(propuesta, feedback)}]}
            ],
            "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": 0},
            "toolConfig": tool_config(self.force_tool, self.output),
        }

    def explain(self, propuesta: dict, *, feedback: str | None = None) -> LLMResult:
        from botocore.exceptions import BotoCoreError, ClientError

        start = time.perf_counter()
        try:
            response = self.client.converse(**self.request(propuesta, feedback))
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "ClientError")
            raise LLMError(f"bedrock call failed ({code}): {e}") from e
        except BotoCoreError as e:
            raise LLMError(f"bedrock call failed: {e}") from e
        latency = time.perf_counter() - start

        explicacion, raw = parse_converse_output(response, self.output)
        usage = response.get("usage", {})
        return LLMResult(
            explicacion=explicacion,
            model=self.model,
            prompt_version=self.prompt_version,
            latency_s=latency,
            tokens_in=usage.get("inputTokens", 0),
            tokens_out=usage.get("outputTokens", 0),
            raw=raw,
        )
