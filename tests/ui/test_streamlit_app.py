"""Smoke tests of the Streamlit app with AppTest against the in-memory FakeApi."""

from pathlib import Path

import api_client
import httpx
import pytest
from fake_api import KEY, FakeApi
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


def use_transport(monkeypatch, transport: httpx.BaseTransport, key: str = KEY) -> None:
    def from_env(cls, transport_=None):
        return cls("http://api.test", key, transport=transport)

    monkeypatch.setattr(api_client.ReabastoClient, "from_env", classmethod(from_env))


@pytest.fixture
def api(monkeypatch) -> FakeApi:
    fake = FakeApi()
    use_transport(monkeypatch, fake.transport())
    return fake


def run_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def test_renders_all_tabs(api):
    at = run_app()
    assert [t.label for t in at.tabs] == ["Propuestas", "Impacto", "Calidad", "LLM"]
    assert not at.error
    # riskiest proposal with an order is selected first; proposal 3 (no order) is hidden
    assert at.selectbox(key="sel").options[0].startswith("#2 ")
    assert len(at.selectbox(key="sel").options) == 2
    assert "−28.2% inventario" in texts(at.header)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Guardrail al primer intento"] == "50.0%"
    assert metrics["Latencia p95"] == "12.00 s"
    assert metrics["Cargas"] == "1"


def test_approve_from_the_ui(api):
    at = run_app()
    approve = next(b for b in at.button if b.label == "Aprobar")
    approve.click().run()
    assert not at.exception
    assert api.proposals[2]["status"] == "approved"
    decision = [r for r in api.requests if r.url.path == "/proposals/2/decision"]
    assert len(decision) == 1 and decision[0].headers["X-API-Key"] == KEY
    assert "Propuesta #2 aprobada" in texts(at.success)


def test_reject_needs_a_comment(api):
    at = run_app()
    next(b for b in at.button if b.label == "Rechazar").click().run()
    assert "exige un comentario" in texts(at.error)
    assert api.proposals[2]["status"] == "pending"
    assert not [r for r in api.requests if r.url.path.endswith("/decision")]


def test_explain_on_demand(api):
    at = run_app()
    at.button(key="explain_2").click().run()
    assert not at.exception
    assert api.proposals[2]["explanation"] is not None
    assert "Resumen de la propuesta 2" in texts(at.markdown)


def test_api_down_shows_one_message(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    use_transport(monkeypatch, httpx.MockTransport(refuse))
    at = run_app()
    assert len(at.error) == 1
    assert "No se pudo conectar con la API" in at.error[0].value
    assert not at.tabs


def test_bad_key_asks_for_reabasto_api_key(monkeypatch):
    use_transport(monkeypatch, FakeApi().transport(), key="wrong")
    at = run_app()
    assert len(at.error) == 1
    assert "REABASTO_API_KEY" in at.error[0].value


def test_503_and_404_show_api_detail(api):
    api.fail["/llm/stats"] = (503, "El proveedor LLM no está configurado.")
    api.impact = None
    at = run_app()
    assert "El proveedor LLM no está configurado." in texts(at.warning)
    assert "Todavía no hay resultados." in texts(at.info)
