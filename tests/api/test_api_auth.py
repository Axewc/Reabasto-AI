import pytest
from api_support import ANA


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "schema_version": 1}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/loads"),
        ("get", "/proposals"),
        ("get", "/proposals/1"),
        ("post", "/plan/run"),
        ("post", "/proposals/1/decision"),
        ("get", "/orders/export?fecha=2017-05-24"),
        ("get", "/llm/stats"),
        ("get", "/impact"),
        ("post", "/ingest"),
    ],
)
def test_every_other_endpoint_requires_a_key(client, method, path):
    r = getattr(client, method)(path)
    assert r.status_code == 401
    assert r.json()["detail"] == "Falta el header X-API-Key."


def test_unknown_key_is_rejected(client):
    r = client.get("/loads", headers={"X-API-Key": "nope"})
    assert r.status_code == 401
    assert "no reconocida" in r.json()["detail"]


def test_known_key_is_accepted(client):
    assert client.get("/loads", headers=ANA).status_code == 200


def test_auth_runs_before_unavailable_ports(make_app, monkeypatch):
    # e.g. no @champion model registered yet: 401 first, then 503 with the reason
    from reabasto.api import deps
    from reabasto.api.services.errors import IntegrationUnavailableError

    def unavailable(settings):
        raise IntegrationUnavailableError("No hay modelos con alias champion en MLflow.")

    monkeypatch.setattr(deps, "build_forecaster", unavailable)
    client = make_app(forecaster=None)
    assert client.post("/plan/run", json={"fecha": "2017-05-24"}).status_code == 401
    r = client.post("/plan/run", json={"fecha": "2017-05-24"}, headers=ANA)
    assert r.status_code == 503
    assert "champion" in r.json()["detail"]
