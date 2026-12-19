"""API test fixtures: a tmp SQLite per test and the fakes from api_support."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from api_support import (
    ANA,
    DAY,
    MASTER,
    NOW,
    FakeExplainer,
    FakeForecaster,
    fake_propose,
    forecast,
    upload,
    valid_export,
)
from fastapi.testclient import TestClient

from reabasto.api.app import create_app
from reabasto.config import Settings

# --- app ------------------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        api_keys="ana:key-ana,beto:key-beto",
        data_dir=tmp_path / "data",
        sqlite_path=str(tmp_path / "state.sqlite"),
    )


@pytest.fixture
def forecaster() -> FakeForecaster:
    return FakeForecaster(
        {
            DAY: [
                forecast(1, 100, p50=20.0, p90=40.0),  # stock from export is low -> order
                forecast(1, 200, p50=0.5, p90=1.0),  # stock covers it -> cantidad 0
                forecast(2, 100, p50=10.0, p90=30.0),
                forecast(2, 200, p50=4.0, p90=9.0),
            ]
        }
    )


@pytest.fixture
def explainer() -> FakeExplainer:
    return FakeExplainer()


@pytest.fixture
def make_app(settings, forecaster, explainer, tmp_path) -> Callable[..., TestClient]:
    def build(**overrides) -> TestClient:
        kwargs = {
            "master_data": MASTER,
            "forecaster": forecaster,
            "propose": fake_propose,
            "explainer": explainer,
            "outbox_dir": tmp_path / "outbox",
            "clock": lambda: NOW,
        }
        kwargs.update(overrides)
        return TestClient(create_app(settings, **kwargs))

    return build


@pytest.fixture
def client(make_app) -> TestClient:
    return make_app()


@pytest.fixture
def planned(client: TestClient) -> TestClient:
    """Stock loaded for DAY and the plan already run."""
    assert upload(client, valid_export(), "ventas_2017-05-24.csv").status_code == 201
    assert client.post("/plan/run", json={"fecha": DAY.isoformat()}, headers=ANA).status_code == 200
    return client
