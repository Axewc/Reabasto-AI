"""Run proposals through the explanation service and report guardrail / latency metrics.

    uv run python scripts/llm_eval.py --n 10                      # synthetic, seed 42
    uv run python scripts/llm_eval.py --proposals props.jsonl     # real proposals
    LLM_PROVIDER=gateway uv run python scripts/llm_eval.py --prompt explain_v1

Outputs go to $DATA_DIR/llm_eval/<timestamp>_<model>.{jsonl,md,summary.json}.
"""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from reabasto.config import Settings
from reabasto.llm import DEFAULT_PROMPT, ExplanationService, get_client
from reabasto.llm.evaluation import (
    load_proposals,
    run_evaluation,
    run_name,
    summarize,
    synthetic_proposals,
    write_outputs,
)
from reabasto.llm.prompts import available_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10, help="number of proposals")
    parser.add_argument("--seed", type=int, default=42, help="seed for synthetic proposals")
    parser.add_argument("--proposals", type=Path, help="JSONL of Proposal (default: synthetic)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, choices=available_prompts())
    parser.add_argument("--out", type=Path, help="output dir (default: $DATA_DIR/llm_eval)")
    args = parser.parse_args()

    settings = Settings()
    if args.proposals:
        proposals = load_proposals(args.proposals)[: args.n]
        source = str(args.proposals)
    else:
        proposals = synthetic_proposals(args.n, args.seed)
        source = f"synthetic(seed={args.seed})"

    service = ExplanationService(get_client(settings, prompt=args.prompt))
    print(f"{len(proposals)} proposals, provider={settings.llm_provider}, model={service.model}")

    def progress(i, record):
        o = record.outcome
        latency = sum(c.latency_s for c in o.calls)
        print(f"  [{i + 1}/{len(proposals)}] {o.status:<8} {latency:5.1f}s  {len(o.calls)} call(s)")

    records = run_evaluation(service, proposals, on_record=progress)
    summary = summarize(records)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    meta = {
        "model": service.model,
        "provider": settings.llm_provider,
        "prompt_version": service.prompt_version,
        "source": source,
        "timestamp": timestamp,
    }
    out_dir = args.out or settings.data_dir / "llm_eval"
    jsonl, md = write_outputs(records, summary, meta, out_dir, run_name(service.model, timestamp))
    for key, value in asdict(summary).items():
        print(f"{key:>24}: {value:.3f}" if isinstance(value, float) else f"{key:>24}: {value}")
    print(f"wrote {jsonl}\nwrote {md}")


if __name__ == "__main__":
    main()
