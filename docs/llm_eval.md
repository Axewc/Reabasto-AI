# LLM evaluation

How the explanation layer is measured: automated metrics from the guardrail on every run,
plus a manual review with a 3-criterion rubric.

## Pipeline under test

`ExplanationService` (`src/reabasto/llm/explainer.py`):

1. Call the client with `Proposal.llm_payload()`.
2. Validate the output with Pydantic (`LLMOutputError` on failure) and check it with the
   numeric guardrail (`src/reabasto/llm/guardrail.py`): every quoted number must be in the
   payload within rounding, dates must equal `fecha`, and `nivel_riesgo` must match the rule
   (alto if `posicion < p50`, medio if `posicion < p90`, else bajo).
3. On a format or guardrail failure, retry **once** with feedback naming the invalid numbers
   or the problem. A transport error is retried once without feedback.
4. If the retry also fails, use the deterministic Spanish template (`status="fallback"`,
   `requiere_revision=True`, risk from the rule). The template passes the guardrail by
   construction; a property test checks it over 700 random proposals.

A wrong `nivel_riesgo` counts as a failure and is not corrected in code: a model that gets
the risk wrong probably misread the position against the P50/P90, and its text may say the
same wrong thing.

## Running it

```bash
export DATA_DIR=/path/to/data
LLM_PROVIDER=gateway make llm-eval N=10                    # synthetic proposals, seed 42
LLM_PROVIDER=gateway make llm-eval N=30 PROMPT=explain_v1  # same proposals, old prompt
make llm-eval N=30 PROPOSALS=$DATA_DIR/proposals.jsonl     # real proposals (JSONL of Proposal)
```

By default the harness uses a seeded synthetic generator
(`reabasto.llm.evaluation.synthetic_proposals`) that follows the domain formulas
(S = calibrated P90, `cantidad = max(0, S - posicion)`, coverage = `(posicion + cantidad) / (p50 / H)`)
and covers the three risk levels.

Each run writes to `$DATA_DIR/llm_eval/`:

- `<timestamp>_<model>.jsonl`: one line per proposal with the payload and the full outcome
  (every attempt, raw output, guardrail issues).
- `<timestamp>_<model>.md`: metrics table plus every guardrail issue.
- `<timestamp>_<model>.summary.json`: the same metrics, machine-readable.

## Automated metrics

| Metric | Definition |
| --- | --- |
| Guardrail first-pass rate | Proposals whose first attempt was valid and passed the guardrail |
| Retry rate | Proposals that needed a second attempt (and how many the retry fixed) |
| Fallback rate | Proposals that ended in the template |
| Format-failure rate | Attempts that raised `LLMOutputError`, over all attempts |
| Transport-failure rate | Attempts that raised a plain `LLMError` (timeout, HTTP, throttling) |
| Guardrail rejection rate | Valid outputs rejected by the guardrail |
| Risk-mismatch rate | Valid outputs with the wrong `nivel_riesgo` |
| Latency p50 / p95 | Per proposal, all attempts summed; also p50 per call |
| Tokens | Input and output totals, from the provider's `usage` field |

## Manual rubric

Review 20 to 30 proposals from one run's JSONL. Score each criterion from 1 to 5.

| Criterion | 1 | 3 | 5 |
| --- | --- | --- | --- |
| **Fiel a los datos** | Contradicts the payload (wrong direction, wrong risk, claims the stock covers the P90 when it does not) | Numbers right, but an imprecise or misleading statement | Every statement follows from the payload |
| **Útil para decidir** | Repeats numbers without saying why the order is that size | Gives the reason but misses the main factor or the risk | An analyst can approve, adjust or reject from the text alone |
| **Clara para compras** | Statistical jargon, wrong language, or not 2 sentences | Understandable but awkward or too long | Plain Spanish a purchasing analyst would write |

A fallback explanation is scored like any other: it is faithful by construction but
usually less useful.

### Results (fill in by hand)

| Run (file) | Model | Prompt | Proposals | Fiel (avg) | Útil (avg) | Clara (avg) | First pass | Fallback | Format failures | Latency p50 / p95 | Reviewer | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | | | | |

## Comparing models

1. Use the **same proposals**: the same `--proposals` file, or the same `--n` and `--seed`.
2. Use the **same guardrail** and the same prompt version. A new prompt is a new file
   (`explain_vN.md`, never edit a released one); compare prompts on the same model first.
3. Change only `LLM_PROVIDER` / `LLM_MODEL` (for example `LLM_MODEL=llama3.1` on the
   gateway, or a `BEDROCK_MODEL_ID`).
4. Compare the automated metrics first, then score the same 20 to 30 proposals with the
   rubric, blind to the model if possible.

## Smoke runs

Automated metrics only, no rubric scores. Local `qwen3.5:9b` on Ollama
(`LLM_REASONING_EFFORT=none`), the same 10 synthetic proposals (seed 42). `explain_v1` to
`explain_v3` ran on 2026-12-18 and `explain_v4` on 2026-12-20.

| Prompt | First pass | Retry (fixed) | Fallback | Format failures | Risk mismatch (per valid output) | Latency p50 / p95 per proposal | Call p50 | Tokens in / out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `explain_v1` | 40% | 60% (83%) | 10% | 0% | 38% | 19.3 s / 24.0 s | 10.3 s | 9,047 / 2,674 |
| `explain_v2` | 60% | 40% (100%) | 0% | 0% | 29% | 12.7 s / 40.6 s | 8.7 s | 11,946 / 2,163 |
| `explain_v3` | 100% | 0% | 0% | 0% | 0% | 12.0 s / 18.8 s | 12.0 s | 8,677 / 1,418 |
| `explain_v4` | 100% | 0% | 0% | 0% | 0% | 10.2 s / 14.3 s | 10.2 s | 8,917 / 1,796 |

- Nearly every rejection was a wrong `nivel_riesgo` (usually "bajo" when the position was
  under the P90). The model quoted numbers faithfully: the only invented number in 30
  attempts was a "50%".
- `explain_v3` stops asking the model to derive the risk: `Proposal` now carries
  `nivel_riesgo` computed in code (`domain.risk_level`) and the prompt says to copy it. That
  removed the main failure and every retry. The guardrail still checks it.
- `explain_v2` spells out each field and the risk rule. It costs about 50%
  more input tokens per call and makes fewer mistakes.
- The v2 p95 includes a 54 s first call while the model loaded. A warm call takes 7 to 14 s
  on this machine, slower than the 1.7 s measured earlier for a short prompt.
- Half of the v2 summaries (5 of 10) had one sentence instead of two; v1 had 2 of 10. The
  guardrail does not count sentences, so the rubric's "Clara" criterion catches it.
  `explain_v3` asks more explicitly and still gets 8 of 10 single-sentence summaries: a
  prompt alone does not fix it.
- `explain_v4` (the default) fixes it with structure: the model returns two required
  fields, `pedido` and `motivo`, and the client joins them into `resumen`
  (`llm/schema.py`, one output format per prompt). With grammar-constrained decoding the
  fields cannot be skipped: 10 of 10 summaries have two sentences, still with no retries.
  The domain contract (`Explicacion`) did not change.
