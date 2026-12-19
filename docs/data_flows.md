# Data flows to LLM providers

The LLM only explains a proposal that the model and the policy already computed. This
page lists what leaves the process towards each provider and what stays on disk.

## What is sent

One request per attempt (at most two per proposal: the first call and one retry). Each
request carries exactly:

1. **System prompt**: the versioned file `src/reabasto/llm/prompts/explain_vN.md`.
2. **User turn**: `Proposal.llm_payload()` as JSON, built by
   `reabasto.llm.prompts.build_user_message`. Fields:
   `fecha`, `tienda` (WERKS), `sku` (MATNR), `familia`, `uom`, `existencia`,
   `en_transito`, `posicion`, `lead_time_dias`, `horizonte_dias`, `p50`, `p90`,
   `nivel_objetivo`, `cantidad`, `dias_cobertura`, `diferencia_vs_p50`,
   `factores[]` (`feature`, `nombre`, `direccion`, `unidades`) and `modelo_version`.
3. **Retry feedback** (second attempt only): the guardrail's issues, such as numbers that
   are not in the payload or the expected `nivel_riesgo`. They are derived from the same
   payload and from the model's previous answer, so they add no new data.
4. **Output schema**: the `Explicacion` JSON schema (as `response_format` for the gateway
   or as the input schema of a single tool for Bedrock).

**Never sent:** user names, API keys, the `X-API-Key` user, approval decisions and
comments, raw sales history, costs, or anything from `.env`. There is no personal data in
the payload.

**Still confidential:** stock levels, forecasts and order quantities per store and SKU are
commercially sensitive. That is why the default provider keeps them on the machine.

## Per provider

| Provider | `LLM_PROVIDER` | Where the payload goes | Credentials |
| --- | --- | --- | --- |
| Local Qwen through Ollama (default) | `gateway` | `GATEWAY_BASE_URL`, by default `http://localhost:11434/v1`. **Nothing leaves the machine.** | Placeholder key (`ollama`); Ollama ignores it |
| Other OpenAI-compatible endpoint | `gateway` | Whatever host `GATEWAY_BASE_URL` points to. Review that host's data policy before pointing it outside localhost | `GATEWAY_API_KEY` in `.env` |
| AWS Bedrock (future deployment) | `bedrock` | `bedrock-runtime` in `BEDROCK_REGION` over TLS, `Converse` API | boto3 default chain or `AWS_PROFILE` (SSO, instance role); never keys in `.env` |
| Fake | `fake` | Nowhere (tests) | None |

### Gateway / Ollama

- The request goes to the local Ollama server. Ollama keeps its own server log
  (`~/.ollama/logs/server.log` on macOS); it records request metadata, and prompt content
  only if debug logging (`OLLAMA_DEBUG`) is on.
- No cost per call, no network egress.

### AWS Bedrock

Not active yet: no AWS account is configured and the tests use `botocore.stub.Stubber`.
When enabled:

- The payload is processed by Bedrock in `BEDROCK_REGION`. A **cross-region inference
  profile** (model ids starting with `us.`, `eu.`, ...) may route the call to another
  region in the same geography; use a regional model id if the data must stay in one
  region.
- Per AWS's Bedrock data-protection documentation, prompts and completions are not used to
  train models and are not shared with the model provider. Confirm this against the current
  AWS documentation and the account's agreements before going live.
- **Model invocation logging** is off by default. If someone enables it in the account, the
  full prompts and answers are written to the account's CloudWatch Logs or S3. CloudTrail
  records the API call (who, when, which model), not the content.
- IAM needs only `bedrock:InvokeModel` (which also covers `Converse`) on the chosen model.

## What is logged locally

| Where | What | Written by |
| --- | --- | --- |
| SQLite `llm_calls` (`SQLITE_PATH`) | One `LLMCallRecord` per attempt: attempt, model, prompt version, latency, tokens in/out, raw output, error, guardrail result and issues | store layer, from `ExplanationOutcome.calls` |
| SQLite `proposals` | The proposal and the accepted explanation (`status` ok / retried / fallback) | store layer |
| `$DATA_DIR/llm_eval/<timestamp>_<model>.jsonl` | Evaluation runs: each proposal payload and its full outcome, raw outputs included | `scripts/llm_eval.py` |
| `$DATA_DIR/llm_eval/<timestamp>_<model>.md` / `.summary.json` | Aggregated metrics and guardrail issues | `scripts/llm_eval.py` |

Everything under `data/` and `*.sqlite` is git-ignored: none of it is committed to this
public repository.
