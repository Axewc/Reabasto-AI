# Reabasto AI

A grocery replenishment MVP that goes from a daily sales export to an approved purchase
order. A quantile model forecasts demand, an order-up-to policy turns the forecast into a
quantity, a local LLM explains each order in Spanish, and a person approves, adjusts or
rejects it. Every step leaves a record. A 12-week simulation against a moving-average
baseline puts a number in MXN on the result.

The project is a study of how a set of common tools fit together in one flow: what each
one receives, what it returns and which contract connects it to the next. The design and
the reasoning behind it are in [docs/PLAN.md](docs/PLAN.md) (Spanish). The module-level
architecture is in [docs/architecture.md](docs/architecture.md) (Spanish).

## The problem

A store has to decide every day how much of each item to order. Order too little and the
shelf is empty before the next delivery; order too much and money sits in stock (and dairy
expires). A common rule of thumb is "average daily sales times the days to cover, plus a
few extra days". It ignores promotions, paydays, holidays and how noisy each item is.

This project replaces the rule with a probabilistic forecast of the demand over the
replenishment horizon and orders up to its 90th percentile. A model alone is not enough
for a purchasing analyst, so each proposal comes with a short explanation that may only
quote numbers the system computed, and no order leaves without a human decision.

## Architecture

```mermaid
flowchart LR
  subgraph OFF["Offline (once)"]
    K["Kaggle CSV (.7z)"] -->|"stream + slice (pyarrow, Polars)"| P[("clean Parquet")]
    P -->|"features.sql, BigQuery dialect<br/>SQLGlot → DuckDB (or BigQuery)"| F[("feature table")]
    F -->|"XGBoost quantile models<br/>backtest + calibration"| ML["MLflow registry<br/>reabasto-demand-pNN @champion"]
    ML -->|"frozen forecasts"| SIM["12-week simulation<br/>model vs MA28 baseline"]
    SIM --> MXN["−28.2% inventory (MXN)<br/>at the same fill rate"]
  end
  subgraph DAY["Daily flow (FastAPI)"]
    E["SAP-style export<br/>FKDAT WERKS MATNR FKIMG MEINS LABST"] -->|"POST /ingest"| Q{"quality rules<br/>Q01–Q10"}
    Q -- "rejected: reasons" --> DB[("SQLite<br/>state + audit_log")]
    Q -- "accepted: LABST" --> DB
    R["POST /plan/run"] --> FC["features for the day<br/>+ @champion P50/P90"]
    FC --> POL["order-up-to policy<br/>S = calibrated P90"]
    POL --> LLM["LLM explanation<br/>numeric guardrail, retry, template"]
    LLM --> UI["Streamlit UI"]
    UI -->|"POST /proposals/{id}/decision"| DB
    DB -->|"GET /orders/export"| OUT["SAP-style order CSV<br/>EBELN EBELP MATNR WERKS MENGE MEINS EINDT"]
  end
  ML -.-> FC
```

| Step | Module | Tool | Output |
| --- | --- | --- | --- |
| Slice and clean | `reabasto.ingest.slice`, `reabasto.ingest.clean` | pyarrow, Polars | `data/clean/{sales,items,stores}.parquet` |
| Daily export | `reabasto.ingest.sap_export` | Polars | `inbox/ventas_YYYY-MM-DD.csv` |
| Quality rules | `reabasto.quality.rules` | Polars | score, accepted or rejected, reasons |
| Features | `reabasto/features/sql/features.sql`, `reabasto.features.engine` | SQLGlot, DuckDB, BigQuery | one row per series and day, target `y_h` |
| Model | `reabasto.models` | XGBoost, MLflow | `reabasto-demand-p50` … `-p95`, alias `champion` |
| Policy and simulation | `reabasto.policy` | NumPy | proposals; `data/results/summary.json` |
| Explanation | `reabasto.llm` | httpx (Ollama), boto3 (Bedrock), Pydantic | `Explicacion` plus one `llm_calls` row per attempt |
| API and state | `reabasto.api`, `reabasto.store` | FastAPI, SQLite | proposals, decisions, append-only audit log |
| UI | Streamlit app (`make app`) | Streamlit | decisions, sent through the API |

The LLM never decides anything. It receives a proposal whose numbers are already computed
and returns a two-sentence summary, the main drivers, the risk level and a review flag.
A guardrail extracts every number in that text and checks it against the proposal. If a
number is not there, the model gets one retry with the list of offending numbers. If that
also fails, a deterministic template is used and the proposal is flagged for review.

## Results

All numbers below come from `data/results/summary.json` and from the MLflow run that
produced the current `@champion` models (version 2 of `reabasto-demand-p50` … `-p95`).

### Data

[Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting)
(Kaggle), at item level. The slice used here:

| | Value |
| --- | --- |
| Stores | 5 (45, 44, 47, 46, 3): open every day of the training window except national closures, highest volume |
| Families | GROCERY I (non-perishable) and DAIRY (perishable) |
| Items | top 100 per family by training-window sales, sold in all 5 stores |
| Series | 1,000 (500 per family) |
| Rows | 589,660 daily rows, 20,050 of them rebuilt zero-sale days |
| Train | 2016-01-01 to 2017-03-28 |
| Validation | 2017-03-29 to 2017-05-23 (8 weekly folds) |
| Simulation | 2017-05-24 to 2017-08-15 (84 days), never used for training or tuning |

### Forecast backtest (validation window)

Rolling origin with one fold per week and an H-day gap, 50,000 scored forecasts. The
target is total demand over the horizon (H = 4 days for DAIRY, 8 for GROCERY I). The
model column is the calibrated model scored out of sample: each fold uses calibration
factors fitted on the other seven. The baseline is the 28-day moving average × H for the
median, plus a normal safety term (z × std28 × √H) for upper quantiles.

| Metric (all series) | Model | Baseline |
| --- | --- | --- |
| WAPE of the P50 | 0.218 | 0.268 |
| Pinball loss, P50 | 18.81 | 23.19 |
| Pinball loss, P90 | 13.02 | 15.52 |
| P90 coverage (share of cases with demand ≤ P90) | 89.6% | 84.7% |

| Family | WAPE P50 model / baseline | Pinball P90 model / baseline | P90 coverage model / baseline |
| --- | --- | --- | --- |
| DAIRY | 0.222 / 0.280 | 3.91 / 4.94 | 89.3% / 84.6% |
| GROCERY I | 0.217 / 0.265 | 22.89 / 26.98 | 89.8% / 84.8% |

The `champion` alias only moves when the model beats the baseline on pinball loss (P50
and P90) and its P90 coverage is within ±3 points of 90%. This run passed.

### Simulation: inventory against fill rate

The simulation replays the 84 reserved days, series by series, with the timing convention
of the live system: each morning the orders placed L days earlier arrive, the day's
historical sales are served from stock, unmet demand is lost, and at the end of the day
the policy orders up to its target. The models are frozen at the end of validation and
the features of each day use sales up to that day only.

Both policies are swept to draw a curve of average inventory value against fill rate
(units sold / demand): the model at quantiles 0.80, 0.85, 0.90 and 0.95, the baseline
`S = MA28 × (H + k)` at k = 0 to 6 extra days. The headline compares the model's P90
point against the baseline curve interpolated at the same fill rate.

![Average inventory in MXN against fill rate, model vs baseline](docs/img/frontier.png)

**−28.2% average inventory in MXN at the same fill rate (95.3%).**

| Scope | Fill rate (model P90) | Model inventory (MXN) | Baseline at that fill rate (MXN) | Change |
| --- | --- | --- | --- | --- |
| Total | 95.3% | 1,916,269 | 2,668,932 | −28.2% |
| DAIRY | 97.3% | 405,949 | 546,306 | −25.7% |
| GROCERY I | 94.5% | 1,510,321 | 2,075,841 | −27.2% |

Average inventory is the sum over series of the mean end-of-day stock value. Each row is
compared on its own curve, so the total does not have to fall between the two families.
At the other model points the total change is −29.5% (P80, fill rate 92.6%), −27.4%
(P85, 93.9%) and −33.4% (P95, 97.0%).

The figure depends on the assumptions below. The dataset has no costs, lead times or
stock, so all of them are declared assumptions.

### LLM explanations

Local `qwen3.5:9b` through Ollama, prompt `explain_v4`, 10 synthetic proposals (seed 42):
10 of 10 passed the guardrail on the first attempt, with no retries and no fallbacks.
Median latency was 10.2 s per explanation (p95 14.3 s). Earlier prompts and the full
method are in [docs/llm_eval.md](docs/llm_eval.md). The manual rubric review is still to
be done.

## Assumptions

From [`config/assumptions.yaml`](config/assumptions.yaml). Change them there; every
command reads that file.

| Assumption | GROCERY I | DAIRY |
| --- | --- | --- |
| Perishable | no | yes |
| Lead time L | 7 days | 3 days |
| Review period R | 1 day (daily) | 1 day (daily) |
| Horizon H = L + R | 8 days | 4 days |
| Unit cost | 25.0 MXN | 30.0 MXN |
| Holding cost per day | 0.05% of unit cost | 0.2% of unit cost |
| Lost margin per unit not sold | 6.0 MXN | 8.0 MXN |

| Assumption | Value |
| --- | --- |
| Service level | 0.90, so the order-up-to level is the calibrated P90 of horizon demand |
| Initial inventory in the simulation | each policy's own target at the end of 2017-05-23, nothing in transit |
| Order rounding | up to a whole unit (KG items to one decimal) |
| Demand in the simulation | historical sales of the period |

## Running it from a clean clone

### Prerequisites

- macOS with Homebrew (the commands were run on a Mac). `libomp` is needed by XGBoost on
  macOS, and `7zz` (from `sevenzip`) reads the Kaggle archives:

  ```bash
  brew install uv sevenzip libomp
  ```

- [Ollama](https://ollama.com) for the local LLM:

  ```bash
  ollama pull qwen3.5:9b
  ```

- The Kaggle data, downloaded by hand. Accept the competition rules on the
  [competition page](https://www.kaggle.com/c/favorita-grocery-sales-forecasting), then
  download the files (from the web, or with the Kaggle CLI:
  `kaggle competitions download -c favorita-grocery-sales-forecasting`). Put these
  archives in `data/raw/`: `train.csv.7z`, `items.csv.7z`, `stores.csv.7z`,
  `holidays_events.csv.7z`, `oil.csv.7z`, `transactions.csv.7z`. The data is not in this
  repository and must not be committed.

- Optional, only for `ENGINE=bigquery`: Google Cloud CLI and
  `gcloud auth application-default login`.

### Steps

```bash
cp .env.example .env      # then set API_KEYS, e.g. API_KEYS=ana:<a long random key>
make setup                # uv sync
make check                # ruff + pytest
```

The offline pipeline, in order. Each target writes a file the next one reads.

| Command | What it does | Writes |
| --- | --- | --- |
| `make data` | unpacks the small CSVs, streams `train.csv.7z` through a pipe and keeps the slice, then cleans it | `data/clean/{sales,items,stores}.parquet`, `selection.json` |
| `make features` | renders `features.sql` for the engine in `ENGINE` and runs it | `data/features/features.parquet` (DuckDB) or `<dataset>.features` (BigQuery) |
| `make train` | weekly backtest, calibration, refit on train + validation, logs to MLflow, registers one model per quantile and moves `@champion` if the gate passes | `mlflow.db`, `mlruns/` |
| `make forecast-sim` | forecasts every simulation day with the `@champion` models | `data/forecasts/sim_forecasts.parquet` |
| `make simulate` | runs both policies over 84 days and compares them at the same fill rate | `data/results/{summary.json,frontier.parquet,frontier.png}` |
| `make load-bq` | optional: loads the clean tables into BigQuery with load jobs | `<project>.<dataset>.*` |

To browse the MLflow runs: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

The daily flow runs through the API. Start it in one terminal:

```bash
make api                  # uvicorn on http://127.0.0.1:8000, docs at /docs
```

In another terminal, write two exports and send them. The first is clean; the second has
injected errors and is rejected.

```bash
make export-demo          # inbox/ventas_2017-05-24.csv and inbox/ventas_2017-05-25.csv
export API_KEY=<one of the keys in API_KEYS>
make send-export FILE=inbox/ventas_2017-05-24.csv
make send-export FILE=inbox/ventas_2017-05-25.csv
```

Sending the same file again returns the stored result (HTTP 200, `"duplicate": true`).
Then plan the day, list the proposals and decide one:

```bash
curl -s -X POST http://127.0.0.1:8000/plan/run \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"fecha": "2017-05-24"}'
curl -s "http://127.0.0.1:8000/proposals?fecha=2017-05-24&status=pending" -H "X-API-Key: $API_KEY"
curl -s -X POST http://127.0.0.1:8000/proposals/<id>/decision \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"action": "adjust", "cantidad": 120, "comentario": "promoción terminó"}'
curl -s "http://127.0.0.1:8000/orders/export?fecha=2017-05-24" -H "X-API-Key: $API_KEY"
```

`adjust` and `reject` require a comment. The order export is also written to
`outbox/orders_20170524.csv`. A dry run of these steps against the real data (with
`LLM_PROVIDER=fake`) gave: the 2017-05-24 load accepted with score 0.962 (921 rows, one
return warning); the 2017-05-25 load rejected with score 0.538 (unknown plant, duplicate
key, fractional quantity under PC, negative stock); 1,000 proposals for 2017-05-24, 657
of them with an order.

`/plan/run` explains at most `PLAN_EXPLAIN_LIMIT` proposals (default 20), riskiest first.
At about 10 s per explanation, all 657 would take almost 2 hours, so the rest are
explained on demand with `POST /plan/explain` (next batch) or
`POST /proposals/{id}/explain` (one proposal).

### Streamlit UI

```bash
REABASTO_API_URL=http://127.0.0.1:8000 REABASTO_API_KEY=<a key from API_KEYS> make app
```

The UI talks only to the API, with its own key, so every decision goes through the same
validation and lands in the audit log. Give it a different user in `API_KEYS` than the
one used by scripts, so the log shows who decided.

### API endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /health` | liveness and schema version (no key needed) |
| `POST /ingest` | upload an export; returns score, status and reasons; idempotent by SHA-256 |
| `GET /loads` | load history |
| `POST /plan/run` | forecasts, policy and proposals for one day, plus a bounded batch of explanations |
| `POST /plan/explain` | explain the next batch of pending proposals of a day |
| `GET /proposals`, `GET /proposals/{id}` | proposals with their explanation and decision |
| `POST /proposals/{id}/decision` | approve, adjust or reject |
| `POST /proposals/{id}/explain` | explain or re-explain one proposal |
| `GET /orders/export?fecha=` | approved and adjusted orders as SAP-style CSV |
| `GET /llm/stats` | guardrail pass rate, retries, fallbacks, latency and tokens |
| `GET /impact` | the simulation summary and frontier |

Every endpoint except `/health` needs an `X-API-Key` header. Each key maps to a user name,
which is what the audit log records.

## Configuration

Settings are read from the environment or `.env` (see [`.env.example`](.env.example)).
`.env` is git-ignored and is the only place for keys.

| Key | Default in `.env.example` | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `<repo>/data` | where raw and clean data, features, forecasts, results and the SQLite database live; useful to share one copy between git worktrees. `make unpack` reads it from the environment, not from `.env` |
| `LLM_PROVIDER` | `gateway` | `gateway`, `bedrock` or `fake`. Without a `.env` the code default is `fake` |
| `LLM_MODEL` | `qwen3.5:9b` | model name sent to the gateway |
| `LLM_REASONING_EFFORT` | `none` | turns Qwen's thinking off; with it on, the model can spend the whole token budget and return nothing |
| `LLM_PROMPT` | `explain_v4` | prompt file in `src/reabasto/llm/prompts/` |
| `LLM_TIMEOUT_S` | `120` | per-call timeout |
| `GATEWAY_BASE_URL` | `http://localhost:11434/v1` | any OpenAI-compatible endpoint; Ollama by default |
| `GATEWAY_API_KEY` | `ollama` | Ollama ignores it, but the client sends one |
| `BEDROCK_REGION`, `BEDROCK_MODEL_ID`, `AWS_PROFILE` | `us-west-2`, empty, empty | only for `LLM_PROVIDER=bedrock`; credentials come from the boto3 default chain, never from `.env` |
| `ENGINE` | `duckdb` | `duckdb` runs the feature SQL locally on Parquet; `bigquery` runs it in BigQuery |
| `GCP_PROJECT`, `BQ_DATASET` | empty, `reabasto` | only for `ENGINE=bigquery` and `make load-bq`; auth through Application Default Credentials |
| `API_KEYS` | empty | `user:key` pairs separated by commas |
| `PLAN_EXPLAIN_LIMIT` | `20` | explanations inside `/plan/run`; `-1` explains all |
| `SQLITE_PATH` | `$DATA_DIR/reabasto.sqlite` | operational database; a relative path is resolved from the repo root |
| `OUTBOX_DIR` | `<repo>/outbox` | where order CSVs are written |
| `MLFLOW_TRACKING_URI` | `sqlite:///<repo>/mlflow.db` | MLflow backend; artifacts go to `mlruns/` next to it |

The Streamlit app reads `REABASTO_API_URL` and `REABASTO_API_KEY`.

Three LLM providers implement the same client interface:

| `LLM_PROVIDER` | Client | Where the proposal goes | Status |
| --- | --- | --- | --- |
| `gateway` | `GatewayClient` | `GATEWAY_BASE_URL` (local Ollama by default; nothing leaves the machine) | used for every number in this README |
| `bedrock` | `BedrockClient` | AWS Bedrock Converse API in `BEDROCK_REGION` | tested only with `botocore` stubs |
| `fake` | `FakeLLMClient` | nowhere | tests |

What is sent to a provider and what is logged is listed in
[docs/data_flows.md](docs/data_flows.md).

## Limitations

| Limitation | What it means here |
| --- | --- |
| Censored demand | The dataset records sales. On a day without stock there is no sale, so the model learns sales and the simulation replays sales. Both policies are scored on the same history, and true lost sales stay invisible. |
| Simulated stock | The dataset has no stock. `LABST` in the export is a seeded number of days of cover, uniform between 1 and 12, of the series' 28-day average sales (plus 0 to 3 units). It drives the live proposals and their risk level: for 2017-05-24, 657 of the 1,000 proposals have an order, and the risk mix is 45% alto, 20% medio and 34% bajo. The simulation does not use it; it starts each policy at its own target. |
| Assumed costs and lead times | Unit cost, holding cost, lost margin and lead times are declared in `config/assumptions.yaml`. The MXN figure moves with them. |
| The forecaster reads the clean history | `/plan/run` builds features from `data/clean/sales.parquet`. Accepted loads store their stock in SQLite and a copy of their rows in `data/ingested/`, but those sales are not appended to the history the model reads. Planning only works for dates inside the clean data (up to 2017-08-15). |
| No items sold by weight in the slice | All 200 selected items are `PC`. The `KG` paths (rounding to 0.1, quality rule Q07) are covered by unit tests only. |
| BigQuery and Bedrock tested with stubs | The BigQuery engine, the load jobs and the Bedrock client have unit tests with injected or stubbed clients. The reported results were produced with `ENGINE=duckdb` and the local Ollama model. |
| Local LLM latency | About 10 s per explanation on the development machine, so a full day is explained in batches and on demand. |
| LLM quality measured on 10 synthetic proposals | The guardrail checks numbers, dates and the risk level. It cannot judge whether the reasoning is sound. The manual rubric in [docs/llm_eval.md](docs/llm_eval.md) is not filled in yet. |
| Single machine | SQLite, API keys in `.env` and no real authentication. Cloud deployment, OAuth and multi-echelon inventory are out of scope. |

## Repository layout

```
.
├── config/assumptions.yaml     # declared assumptions (lead times, costs, service level, splits)
├── docs/
│   ├── PLAN.md                 # design and reasoning (Spanish)
│   ├── architecture.md         # layers, contracts, ports, schema (Spanish)
│   ├── data_flows.md           # what goes to each LLM provider
│   ├── llm_eval.md             # explanation metrics and rubric
│   ├── sap_mapping.md          # SAP field mapping and quality rules
│   └── img/frontier.png        # simulation chart
├── scripts/
│   ├── run_slice.py, run_clean.py   # called by `make data`
│   ├── llm_eval.py             # `make llm-eval`
│   └── send_export.sh          # curl to POST /ingest (`make send-export`)
├── src/reabasto/
│   ├── domain.py               # contracts shared by every layer, timing convention, ports
│   ├── config.py               # Settings (.env) and assumptions loader
│   ├── ingest/                 # Kaggle slice, cleaning, SAP-style export, BigQuery load
│   ├── quality/                # ingest quality rules and score
│   ├── features/               # features.sql (BigQuery dialect), renderer, engines, glossary
│   ├── models/                 # quantile XGBoost, backtest, calibration, MLflow registry, forecaster
│   ├── policy/                 # order-up-to policy, simulation, baseline, frontier, chart
│   ├── llm/                    # clients, versioned prompts, guardrail, explanation service, eval
│   ├── store/                  # SQLite schema, repositories, inventory source
│   └── api/                    # FastAPI app, composition root (deps.py), routers, services
├── tests/                      # pytest; no network, no real data
├── .env.example
├── Makefile
└── pyproject.toml / uv.lock
```

`data/`, `inbox/`, `outbox/`, `mlflow.db`, `mlruns/`, `*.sqlite` and `.env` are
git-ignored.
