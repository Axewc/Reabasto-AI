.PHONY: setup check lint test fmt unpack slice clean-data data export-demo \
	simulate api send-export llm-eval load-bq features train forecast-sim app

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -q

check: lint test

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# --- data pipeline (run in this order, or just `make data`) ---
# DATA_DIR from the environment (as the Python settings read it); default ./data
DATA_DIR ?= data

unpack:
	@mkdir -p $(DATA_DIR)/csv
	@for f in items stores holidays_events oil transactions; do \
		7zz e -y -bso0 -bsp0 -o$(DATA_DIR)/csv $(DATA_DIR)/raw/$$f.csv.7z; done

slice:
	uv run python scripts/run_slice.py

clean-data:
	uv run python scripts/run_clean.py

data: unpack slice clean-data

export-demo:
	uv run python -m reabasto.ingest.sap_export --date 2017-05-24
	uv run python -m reabasto.ingest.sap_export --date 2017-05-25 --inject-errors

# --- policy and simulation ---
simulate:
	uv run python -m reabasto.policy.simulate

# --- api and state (SQLite) ---
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

api:
	uv run uvicorn reabasto.api.app:create_app --factory --host $(API_HOST) --port $(API_PORT)

# usage: make send-export FILE=inbox/ventas_2017-05-24.csv (needs API_KEY in the environment)
send-export:
	API_URL=http://$(API_HOST):$(API_PORT) scripts/send_export.sh $(FILE)

# --- llm ---
# Explain N proposals with the configured LLM_PROVIDER and write metrics to $DATA_DIR/llm_eval.
# make llm-eval N=10 [PROMPT=explain_v3] [PROPOSALS=path.jsonl]  (default prompt: LLM_PROMPT)
N ?= 10
llm-eval:
	uv run python scripts/llm_eval.py --n $(N) $(if $(PROMPT),--prompt $(PROMPT),) $(if $(PROPOSALS),--proposals $(PROPOSALS),)

# --- features and model ---
# ENGINE=duckdb (default) writes $(DATA_DIR)/features/features.parquet; ENGINE=bigquery
# materialises <dataset>.features. MLflow uses Settings.mlflow_tracking_uri (<repo>/mlflow.db).
load-bq:
	uv run python -m reabasto.ingest.load_bq

features:
	uv run python -m reabasto.features.build

train:
	uv run python -m reabasto.models.train

forecast-sim:
	uv run python -m reabasto.models.forecast_sim

# --- app ---
# Streamlit approval UI; talks only to the API (start it with `make api`).
# Needs REABASTO_API_KEY (a key from the API's API_KEYS); REABASTO_API_URL defaults to
# http://$(API_HOST):$(API_PORT).
APP_PORT ?= 8501

app:
	REABASTO_API_URL=$${REABASTO_API_URL:-http://$(API_HOST):$(API_PORT)} \
	uv run streamlit run app/streamlit_app.py --server.port $(APP_PORT) --server.headless true
