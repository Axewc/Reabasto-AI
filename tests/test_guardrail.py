from datetime import date

import pytest

from reabasto.domain import Explicacion, Factor, Proposal
from reabasto.llm.guardrail import (
    allowed_values,
    check_explanation,
    expected_risk,
    extract_dates,
    extract_numbers,
    is_supported,
)


def make_proposal(**overrides) -> Proposal:
    base = dict(
        fecha=date(2017, 5, 24),
        tienda=45,
        sku=105574,
        familia="GROCERY I",
        existencia=10,
        en_transito=5,
        posicion=15,
        lead_time_dias=7,
        horizonte_dias=8,
        p50=37.46,
        p90=55.2,
        nivel_objetivo=1234.5,
        cantidad=40,
        dias_cobertura=11.43,
        diferencia_vs_p50=17.74,
        factores=[
            Factor(
                feature="lag_7", nombre="venta de hace una semana", direccion="sube", unidades=3.2
            ),
            Factor(
                feature="rolling_mean_28",
                nombre="promedio de las últimas 4 semanas",
                direccion="baja",
                unidades=2.5,
            ),
        ],
    )
    return Proposal(**{**base, **overrides})


def explain(resumen: str, factores=(), riesgo="alto") -> Explicacion:
    return Explicacion(
        resumen=resumen, factores=list(factores), nivel_riesgo=riesgo, requiere_revision=False
    )


def values(text: str) -> list[tuple[tuple[float, ...], ...]]:
    return [m.readings for m in extract_numbers(text)]


# --- risk rule ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("posicion", "expected"),
    [(10, "alto"), (39.99, "alto"), (40, "medio"), (59.9, "medio"), (60, "bajo"), (99, "bajo")],
)
def test_expected_risk_rule_and_boundaries(posicion, expected):
    assert expected_risk(posicion, p50=40, p90=60) == expected


# --- extraction -----------------------------------------------------------------------


def test_extracts_integers_decimals_and_thousands():
    assert values("pide 40 piezas, P50 de 37.46 y objetivo 1,234.5") == [
        ((40.0,),),
        ((37.46,),),
        ((1234.5,),),
    ]


def test_space_thousands_is_ambiguous_merged_or_split():
    assert values("objetivo de 1 234 kg") == [((1234.0,), (1.0, 234.0))]
    assert values("objetivo de 1\u202f234 kg") == [((1234.0,), (1.0, 234.0))]


def test_decimal_comma_percent_and_signs():
    mentions = extract_numbers("baja -3,2 unidades, sube +5 y −4; cubre 12 %")
    assert [m.readings[0][0] for m in mentions] == [3.2, 5.0, 4.0, 12.0]
    assert [m.text for m in mentions] == ["-3,2", "+5", "−4", "12 %"]
    assert mentions[-1].percent


def test_quantile_labels_ordinals_and_glued_tokens_are_not_numbers():
    text = "El P50 y el P90, el q90, el percentil 90, el 1er y 3° factor, lag_7, SKU123"
    assert extract_numbers(text) == []


def test_list_markers_are_skipped_only_at_the_start():
    assert values("1. Promoción activa") == []
    assert values("2) Feriado") == []
    assert values("Pedir 40. Listo") == [((40.0,),)]


def test_ranges_do_not_produce_negative_numbers():
    mentions = extract_numbers("entre 3-5 días")
    assert [m.text for m in mentions] == ["3", "5"]


def test_dates_are_extracted_and_masked_from_numbers():
    text = "Para el 2017-05-24 (24/05/2017) se piden 40"
    assert extract_dates(text) == [
        ("2017-05-24", date(2017, 5, 24)),
        ("24/05/2017", date(2017, 5, 24)),
    ]
    assert values(text) == [((40.0,),)]


# --- allowed values and tolerance -----------------------------------------------------


def test_allowed_values_flatten_nested_factors_strings_and_date():
    p = make_proposal()
    allowed = allowed_values(p.llm_payload(), p.fecha)
    assert {3.2, 2.5, 105574.0, 37.46, 2017.0, 5.0, 24.0} <= allowed
    assert 7.0 in allowed and 28.0 in allowed and 4.0 in allowed  # from lag_7, names
    assert 2.0 in allowed  # number of factors


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("37.46", True),
        ("37.5", True),
        ("37", True),
        ("38", False),
        ("37.4", False),
        ("37,5", True),
        ("1,234.5", True),
        ("1,235", True),
        ("1 234", True),
        ("-3.2", True),
        ("99", False),
    ],
)
def test_rounding_tolerance(text, ok):
    allowed = {37.46, 1234.5, 3.2}
    (mention,) = extract_numbers(text)
    assert is_supported(mention, allowed) is ok


def test_space_grouped_parts_are_accepted_individually():
    (mention,) = extract_numbers("tienda 45 120 unidades")
    assert is_supported(mention, {45.0, 120.0})
    assert not is_supported(mention, {45.0})


def test_percent_matches_value_or_fraction():
    (mention,) = extract_numbers("12%")
    assert is_supported(mention, {12.0})
    assert is_supported(mention, {0.12})
    assert not is_supported(mention, {13.0})


# --- full check -----------------------------------------------------------------------


def test_faithful_explanation_passes():
    p = make_proposal()
    e = explain(
        "Se piden 40 piezas para la tienda 45 el 2017-05-24. La posición de 15 no cubre "
        "el P50 de 37.5 en 8 días.",
        ["Venta de hace una semana: sube 3.2 unidades", "1. Promedio de 4 semanas: baja 2.5"],
    )
    result = check_explanation(e, p)
    assert result.ok, result.issues
    assert result.expected_risk == "alto"


def test_invented_and_computed_numbers_are_named():
    p = make_proposal()
    e = explain("Se piden 40 piezas, un 267% más que hoy.", ["Sube 999 unidades"])
    result = check_explanation(e, p)
    assert not result.ok
    assert result.invalid_numbers == ("267%", "999")
    assert "267%" in result.feedback() and "999" in result.feedback()


def test_wrong_date_is_flagged():
    result = check_explanation(explain("Pedido del 2017-05-25 por 40."), make_proposal())
    assert result.invalid_dates == ("2017-05-25",)
    assert not result.ok


def test_wrong_risk_level_is_flagged_with_expected_value():
    result = check_explanation(explain("Se piden 40.", riesgo="bajo"), make_proposal())
    assert not result.risk_ok and not result.ok
    assert result.invalid_numbers == ()
    assert '"alto"' in result.feedback()


def test_model_version_digits_do_not_whitelist_numbers():
    from reabasto.llm.guardrail import allowed_values

    values = allowed_values({"cantidad": 7.0, "modelo_version": "reabasto-demand-p50:v2"})
    assert 50.0 not in values and 2.0 not in values and 7.0 in values
