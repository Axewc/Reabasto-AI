from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings read from the environment / .env (secrets live here only)."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Where data/ lives (raw, clean, features, forecasts). Override to share one copy
    # between git worktrees.
    data_dir: Path = ROOT / "data"

    # gateway = OpenAI-compatible endpoint (Ollama + Qwen locally)
    # bedrock = AWS Bedrock Converse API (credentials from the boto3 default chain)
    # fake    = tests, no network
    llm_provider: str = "fake"
    llm_model: str = "qwen3.5:9b"
    llm_reasoning_effort: str = "none"
    llm_prompt: str = "explain_v4"  # file in llm/prompts; never edit a released prompt
    llm_timeout_s: float = 120.0
    gateway_base_url: str = "http://localhost:11434/v1"
    gateway_api_key: str = "ollama"
    bedrock_region: str = "us-west-2"
    bedrock_model_id: str = ""
    aws_profile: str = ""  # empty = default credential chain (env, SSO, instance role)

    gcp_project: str = ""
    bq_dataset: str = "reabasto"
    engine: str = "duckdb"  # duckdb | bigquery

    # "user:key,user2:key2". Each key maps to a user so the audit log knows who decided.
    api_keys: str = ""
    # Proposals explained inside /plan/run (riskiest first); -1 = all. The rest are
    # explained on demand, because a local model takes ~10 s per proposal.
    plan_explain_limit: int = 20
    sqlite_path: Path | None = None  # default: $DATA_DIR/reabasto.sqlite
    outbox_dir: Path = ROOT / "outbox"  # SAP-style order files for the ERP
    # Absolute by default so the API, scripts and worktrees share one registry.
    mlflow_tracking_uri: str = f"sqlite:///{ROOT / 'mlflow.db'}"

    def api_users(self) -> dict[str, str]:
        """key -> user, parsed from API_KEYS."""
        pairs = (p.split(":", 1) for p in self.api_keys.split(",") if ":" in p)
        return {key.strip(): user.strip() for user, key in pairs if key.strip()}


class FamilyAssumptions(BaseModel):
    perishable: bool
    unit_cost_mxn: float
    holding_cost_daily_pct: float
    stockout_margin_mxn: float


class Split(BaseModel):
    train_start: date
    train_end: date
    valid_start: date
    valid_end: date
    sim_start: date
    sim_end: date


class Assumptions(BaseModel):
    horizon: dict
    service_level: float
    families: dict[str, FamilyAssumptions]
    simulation: dict
    split: Split

    def lead_time(self, perishable: bool) -> int:
        key = "perishable" if perishable else "non_perishable"
        return int(self.horizon["lead_time_days"][key])

    def horizon_days(self, perishable: bool) -> int:
        """H = L + R, the window whose total demand the model forecasts."""
        return self.lead_time(perishable) + int(self.horizon["review_days"])


def load_assumptions(path: Path | None = None) -> Assumptions:
    path = path or ROOT / "config" / "assumptions.yaml"
    return Assumptions.model_validate(yaml.safe_load(path.read_text()))
