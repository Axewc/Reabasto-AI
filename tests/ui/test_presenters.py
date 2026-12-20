import presenters as pr
from fake_api import IMPACT, LOAD, proposal


def items():
    return [
        proposal(1, cantidad=4.0, posicion=10.0),  # medio
        proposal(2, tienda=2, familia="GROCERY I", cantidad=30.0, posicion=1.0),  # alto
        proposal(3, cantidad=0.0, posicion=20.0),  # bajo
        proposal(4, cantidad=50.0, posicion=2.0),  # alto, larger order
    ]


def test_sort_riskiest_then_largest_order():
    assert [p["id"] for p in pr.sort_riskiest_first(items())] == [4, 2, 1, 3]


def test_filters_are_and_and_empty_means_all():
    assert len(pr.filter_proposals(items())) == 4
    assert [p["id"] for p in pr.filter_proposals(items(), riesgos=["alto"])] == [2, 4]
    assert [p["id"] for p in pr.filter_proposals(items(), familias=["GROCERY I"])] == [2]
    assert [p["id"] for p in pr.filter_proposals(items(), tiendas=[1], riesgos=["alto"])] == [4]
    assert [p["id"] for p in pr.filter_proposals(items(), solo_con_pedido=True)] == [1, 2, 4]


def test_proposal_rows_and_label():
    row = pr.proposal_rows([proposal(2, posicion=1.0, explained=True)])[0]
    assert row["riesgo"] == "alto" and row["estado"] == "pendiente" and row["explicada"]
    assert pr.proposal_label(proposal(7, cantidad=12.0)).startswith("#7 · tienda 1 · SKU 100")


def test_loads():
    rejected = {**LOAD, "id": 2, "status": "rejected", "fecha": "2017-05-25", "reasons": ["a"]}
    rows = pr.load_rows([LOAD, rejected])
    assert [r["estado"] for r in rows] == ["aceptada", "rechazada"]
    assert pr.latest_load_date([LOAD, rejected]) == "2017-05-24"  # only accepted loads count
    assert pr.latest_load_date([rejected]) is None


def test_frontier_points_highlight_comparison_point():
    points = pr.frontier_points(IMPACT["frontier"], "total", "q90")
    assert len(points) == 4
    assert [p["label"] for p in points if p["destacado"]] == ["q90"]
    assert {p["politica"] for p in points} == {"modelo", "baseline"}
    assert pr.family_rows(IMPACT["summary"])[0]["familia"] == "DAIRY"


def test_formatters():
    assert pr.pct(0.9532) == "95.3%" and pr.pct(None) == "—"
    assert pr.seconds(8.5) == "8.50 s"
    assert pr.mxn(1_900_000.4) == "$1,900,000"
