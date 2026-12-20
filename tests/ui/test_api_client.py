import json
from datetime import date

import httpx
import pytest
from api_client import (
    ApiAuthError,
    ApiError,
    ApiUnavailableError,
    ReabastoClient,
    error_detail,
)
from fake_api import KEY, FakeApi

DAY = date(2017, 5, 24)


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


@pytest.fixture
def client(api: FakeApi) -> ReabastoClient:
    return ReabastoClient("http://api.test/", KEY, transport=api.transport())


def last(api: FakeApi) -> httpx.Request:
    return api.requests[-1]


def test_sends_api_key_and_base_url(client, api):
    assert client.base_url == "http://api.test"
    client.health()
    req = last(api)
    assert req.headers["X-API-Key"] == KEY
    assert str(req.url) == "http://api.test/health"


def test_from_env(monkeypatch, api):
    monkeypatch.setenv("REABASTO_API_URL", "http://other:9000")
    monkeypatch.setenv("REABASTO_API_KEY", KEY)
    with ReabastoClient.from_env(transport=api.transport()) as c:
        assert c.base_url == "http://other:9000"
        c.loads()
    assert last(api).headers["X-API-Key"] == KEY
    assert last(api).url.host == "other"


def test_list_proposals_query_params(client, api):
    client.list_proposals(DAY, "pending")
    assert last(api).url.path == "/proposals"
    assert dict(last(api).url.params) == {"fecha": "2017-05-24", "status": "pending"}
    client.list_proposals()
    assert dict(last(api).url.params) == {}


def test_decide_body(client, api):
    view = client.decide(2, "adjust", cantidad=12.0, comentario="promo")
    req = last(api)
    assert (req.method, req.url.path) == ("POST", "/proposals/2/decision")
    assert json.loads(req.content) == {"action": "adjust", "cantidad": 12.0, "comentario": "promo"}
    assert view["status"] == "adjusted"


def test_plan_and_explain_bodies(client, api):
    client.run_plan(DAY, explain_limit=2)
    assert last(api).url.path == "/plan/run"
    assert json.loads(last(api).content) == {"fecha": "2017-05-24", "explain_limit": 2}
    client.explain_batch(DAY, 5)
    assert json.loads(last(api).content) == {"fecha": "2017-05-24", "limit": 5}
    client.explain_proposal(2)
    assert (last(api).method, last(api).url.path) == ("POST", "/proposals/2/explain")


def test_slow_endpoints_use_long_timeout(client, api):
    client.run_plan(DAY)
    assert last(api).extensions["timeout"]["read"] == client.slow_timeout
    client.loads()
    assert last(api).extensions["timeout"]["read"] == 30.0


def test_export_orders(client, api):
    export = client.export_orders(DAY)
    assert dict(last(api).url.params) == {"fecha": "2017-05-24"}
    assert export.filename == "orders_20170524.csv"
    assert export.lines == 1
    assert export.content.startswith(b"EBELN")


def test_ingest_multipart(client, api):
    result = client.ingest("ventas.csv", b"a,b\n1,2\n")
    req = last(api)
    assert (req.method, req.url.path) == ("POST", "/ingest")
    assert req.headers["Content-Type"].startswith("multipart/form-data")
    assert b'filename="ventas.csv"' in req.content and b"a,b\n1,2\n" in req.content
    assert result["duplicate"] is False


def test_reports(client, api):
    client.llm_stats(DAY)
    assert dict(last(api).url.params) == {"fecha": "2017-05-24"}
    client.loads(limit=5)
    assert dict(last(api).url.params) == {"limit": "5"}
    assert client.impact()["summary"]["comparison_point"] == "q90"


def test_401_maps_to_auth_error(api):
    client = ReabastoClient("http://api.test", "wrong", transport=api.transport())
    with pytest.raises(ApiAuthError) as info:
        client.loads()
    assert info.value.status_code == 401
    assert "REABASTO_API_KEY" in info.value.message
    assert "X-API-Key no reconocida." in info.value.message


def test_503_keeps_api_detail(client, api):
    api.fail["/plan/run"] = (503, "No hay modelos con alias champion en MLflow.")
    with pytest.raises(ApiError) as info:
        client.run_plan(DAY)
    assert info.value.status_code == 503
    assert "No hay modelos con alias champion" in info.value.message
    assert not isinstance(info.value, ApiAuthError | ApiUnavailableError)


def test_409_and_422_carry_api_detail(client):
    client.decide(2, "approve")
    with pytest.raises(ApiError) as info:
        client.decide(2, "approve")
    assert (info.value.status_code, info.value.message) == (409, "La propuesta 2 ya fue decidida.")
    with pytest.raises(ApiError) as info:
        client.decide(1, "reject")
    assert info.value.status_code == 422
    assert info.value.message == "Ajustar o rechazar exige un comentario."


def test_404_impact(client, api):
    api.impact = None
    with pytest.raises(ApiError) as info:
        client.impact()
    assert (info.value.status_code, info.value.message) == (404, "Todavía no hay resultados.")


def test_validation_error_list_is_flattened():
    response = httpx.Response(
        422,
        json={"detail": [{"loc": ["body", "fecha"], "msg": "Field required", "type": "x"}]},
    )
    assert error_detail(response) == "fecha: Field required"


def test_non_json_error_uses_text():
    assert error_detail(httpx.Response(500, text="boom")) == "boom"


def test_connection_error_is_friendly():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client = ReabastoClient("http://api.test", KEY, transport=httpx.MockTransport(refuse))
    with pytest.raises(ApiUnavailableError) as info:
        client.health()
    assert "No se pudo conectar con la API en http://api.test" in info.value.message
    assert info.value.status_code is None


def test_timeout_is_friendly():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    client = ReabastoClient("http://api.test", KEY, transport=httpx.MockTransport(slow))
    with pytest.raises(ApiUnavailableError, match="no respondió a tiempo"):
        client.explain_proposal(1)
