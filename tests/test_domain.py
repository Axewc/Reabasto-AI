from datetime import date

from reabasto.config import Settings
from reabasto.domain import Factor, Proposal, quantile_column


def test_quantile_column_names():
    assert [quantile_column(a) for a in (0.5, 0.85, 0.9, 0.95)] == ["q50", "q85", "q90", "q95"]


def test_proposal_payload_is_json_ready():
    p = Proposal(
        fecha=date(2017, 5, 24),
        tienda=45,
        sku=105574,
        familia="GROCERY I",
        existencia=10,
        en_transito=5,
        posicion=15,
        lead_time_dias=7,
        horizonte_dias=8,
        p50=40,
        p90=55,
        nivel_objetivo=55,
        cantidad=40,
        dias_cobertura=11,
        diferencia_vs_p50=15,
        factores=[
            Factor(
                feature="lag_7", nombre="venta de hace una semana", direccion="sube", unidades=3.2
            )
        ],
    )
    payload = p.llm_payload()
    assert payload["fecha"] == "2017-05-24"
    assert payload["factores"][0]["direccion"] == "sube"


def test_api_users_parses_pairs():
    s = Settings(api_keys="ana:k1, luis:k2,broken", _env_file=None)
    assert s.api_users() == {"k1": "ana", "k2": "luis"}


def test_risk_level_rule_and_payload():
    from reabasto.domain import risk_level

    assert risk_level(10, p50=40, p90=60) == "alto"
    assert risk_level(40, p50=40, p90=60) == "medio"
    assert risk_level(60, p50=40, p90=60) == "bajo"
    base = dict(
        fecha=date(2017, 5, 24),
        tienda=45,
        sku=1,
        familia="DAIRY",
        existencia=5,
        en_transito=0,
        posicion=5,
        lead_time_dias=3,
        horizonte_dias=4,
        p50=20,
        p90=30,
        nivel_objetivo=30,
        cantidad=25,
        dias_cobertura=6,
        diferencia_vs_p50=10,
    )
    p = Proposal(**base)
    assert p.llm_payload()["nivel_riesgo"] == "alto"
    # round-trips through storage: the computed field is ignored on input
    assert Proposal.model_validate(p.llm_payload()) == p
