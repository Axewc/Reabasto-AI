from datetime import date

import pytest

from reabasto.domain import Factor, Forecast
from reabasto.policy import (
    build_proposal,
    coverage_days,
    inventory_position,
    order_quantity,
    round_quantity,
)
from reabasto.policy.order_up_to import MAX_COVERAGE_DAYS


def test_inventory_position_adds_in_transit():
    assert inventory_position(10, 5) == 15


@pytest.mark.parametrize(
    ("qty", "uom", "expected"),
    [
        (7.2, "PC", 8.0),
        (7.0, "PC", 7.0),
        (7.000000000001, "PC", 7.0),  # float noise does not buy a whole unit
        (0.31, "KG", 0.4),
        (0.1 + 0.2, "KG", 0.3),  # 0.30000000000000004
        (2.0, "KG", 2.0),
    ],
)
def test_round_quantity_ceil_by_uom(qty, uom, expected):
    assert round_quantity(qty, uom) == pytest.approx(expected)


def test_round_quantity_rejects_unknown_inputs():
    with pytest.raises(ValueError):
        round_quantity(1.0, "LT")
    with pytest.raises(ValueError):
        round_quantity(1.0, "PC", mode="floor")


def test_order_quantity_is_never_negative():
    assert order_quantity(target=10, position=25, uom="PC") == 0.0
    assert order_quantity(target=10.2, position=3, uom="PC") == 8.0
    assert order_quantity(target=1.25, position=0.5, uom="KG") == pytest.approx(0.8)


def test_coverage_days_guards_zero_demand():
    assert coverage_days(40, p50=40, horizon_days=8) == 8.0
    assert coverage_days(10, p50=0, horizon_days=8) == MAX_COVERAGE_DAYS
    assert coverage_days(0, p50=0, horizon_days=8) == 0.0


def _forecast(p50=40.0, p90=55.04, horizon=8):
    return Forecast(
        fecha=date(2017, 5, 24),
        tienda=45,
        sku=105574,
        horizonte_dias=horizon,
        p50=p50,
        p90=p90,
        factores=[Factor(feature="lag_7", nombre="venta", direccion="sube", unidades=3.0)],
        modelo_version="v1",
    )


def test_build_proposal_derives_every_number():
    p = build_proposal(
        _forecast(), on_hand=10.04, in_transit=5, familia="GROCERY I", uom="PC", lead_time=7
    )
    assert (p.existencia, p.en_transito, p.posicion) == (10.0, 5.0, 15.0)
    assert p.nivel_objetivo == 55.0
    assert p.cantidad == 40.0  # ceil(55.0 - 15.0)
    assert p.dias_cobertura == 11.0  # (15 + 40) / (40 / 8)
    assert p.diferencia_vs_p50 == 15.0
    assert (p.lead_time_dias, p.horizonte_dias, p.uom) == (7, 8, "PC")
    assert p.factores[0].feature == "lag_7" and p.modelo_version == "v1"


def test_build_proposal_numbers_are_self_consistent_after_rounding():
    p = build_proposal(
        _forecast(p50=12.345, p90=20.06),
        on_hand=3.14,
        in_transit=0.07,
        familia="DAIRY",
        uom="KG",
        lead_time=3,
        calibration=1.1,
    )
    assert p.posicion == pytest.approx(p.existencia + p.en_transito)
    assert p.nivel_objetivo == 22.1  # 20.06 x 1.1 = 22.066
    assert p.cantidad == pytest.approx(round_quantity(p.nivel_objetivo - p.posicion, "KG"))
    assert p.diferencia_vs_p50 == pytest.approx(p.nivel_objetivo - p.p50)
    assert p.p90 == 20.1  # raw P90 is shown; the calibrated one is nivel_objetivo


def test_build_proposal_no_order_when_overstocked_and_zero_demand():
    p = build_proposal(
        _forecast(p50=0, p90=0), on_hand=12, in_transit=0, familia="DAIRY", uom="PC", lead_time=3
    )
    assert p.cantidad == 0.0
    assert p.dias_cobertura == MAX_COVERAGE_DAYS


def test_build_proposal_target_never_below_p50():
    p = build_proposal(
        _forecast(p50=40, p90=42),
        on_hand=0,
        in_transit=0,
        familia="GROCERY I",
        uom="PC",
        lead_time=7,
        calibration=0.5,
    )
    assert p.nivel_objetivo == 40.0
