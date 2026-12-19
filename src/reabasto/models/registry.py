"""MLflow conventions: experiment, registered model names, alias gate and loading.

Serving code resolves `models:/<name>@champion`, never a file path, so moving the alias
is how a new model goes live (and how it is rolled back).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from reabasto.domain import quantile_column

EXPERIMENT = "reabasto-demand"
CHAMPION = "champion"
COVERAGE_TOLERANCE = 0.03


def model_name(alpha: float) -> str:
    """0.5 -> reabasto-demand-p50, 0.85 -> reabasto-demand-p85 (one name per quantile)."""
    return f"reabasto-demand-p{quantile_column(alpha)[1:]}"


def artifact_location_for(tracking_uri: str) -> str | None:
    """Keep artifacts next to a SQLite backend (<db dir>/mlruns), not in the cwd."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    db = Path(tracking_uri[len(prefix) :]).expanduser()
    return (db.resolve().parent / "mlruns").as_uri()


def connect(tracking_uri: str) -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)


def ensure_experiment(client: MlflowClient, artifact_location: str | None = None) -> str:
    existing = client.get_experiment_by_name(EXPERIMENT)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(EXPERIMENT, artifact_location=artifact_location)


def champion_gate(
    model: Mapping[str, float], baseline: Mapping[str, float], target_alpha: float = 0.9
) -> tuple[bool, list[str]]:
    """Alias moves only if the model beats the baseline on pinball loss (P50 and the
    service-level quantile) and that quantile's coverage is within +-3 pts of nominal."""
    col = quantile_column(target_alpha)
    reasons = []
    for metric in ("pinball_q50", f"pinball_{col}"):
        if not model[metric] < baseline[metric]:
            reasons.append(f"{metric} {model[metric]:.3f} >= baseline {baseline[metric]:.3f}")
    gap = model[f"coverage_{col}"] - target_alpha
    if abs(gap) > COVERAGE_TOLERANCE:
        reasons.append(f"coverage_{col} {model[f'coverage_{col}']:.3f} off by {gap:+.3f}")
    return not reasons, reasons


@dataclass
class LoadedModels:
    models: dict[float, object]
    factors: dict[float, float]
    versions: dict[float, str]

    @property
    def version(self) -> str:
        return ",".join(f"{model_name(a)}:v{v}" for a, v in sorted(self.versions.items()))


def load_registered(
    client: MlflowClient,
    quantiles: Sequence[float],
    alias: str = CHAMPION,
    fallback_to_latest: bool = False,
) -> LoadedModels:
    """Load each quantile model by alias (or, if allowed, its latest version) with the
    calibration factor stored as a tag on that model version."""
    import mlflow.xgboost

    models, factors, versions = {}, {}, {}
    for alpha in quantiles:
        name = model_name(alpha)
        try:
            mv = client.get_model_version_by_alias(name, alias)
        except mlflow.exceptions.MlflowException:
            if not fallback_to_latest:
                raise
            candidates = client.search_model_versions(f"name = '{name}'")
            mv = max(candidates, key=lambda v: int(v.version))
        models[alpha] = mlflow.xgboost.load_model(f"models:/{name}/{mv.version}")
        factors[alpha] = float(mv.tags.get("calibration_factor", 1.0))
        versions[alpha] = str(mv.version)
    return LoadedModels(models, factors, versions)
