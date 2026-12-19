import sqlite3

import pytest
from api_support import ANA, BETO, proposal_id


def decide(client, pid, headers=ANA, **body):
    return client.post(f"/proposals/{pid}/decision", json=body, headers=headers)


def test_approve_keeps_the_proposed_quantity(planned):
    pid = proposal_id(planned, 1, 100)
    proposed = planned.get(f"/proposals/{pid}", headers=ANA).json()["cantidad"]
    r = decide(planned, pid, action="approve")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "approved"
    assert body["decision"]["cantidad_final"] == proposed
    assert body["decision"]["user"] == "ana"


def test_adjust_uses_the_new_quantity(planned):
    pid = proposal_id(planned, 2, 100)
    r = decide(planned, pid, action="adjust", cantidad=7, comentario="  promoción local  ")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "adjusted"
    assert body["decision"]["cantidad_final"] == 7
    assert body["decision"]["comentario"] == "promoción local"


def test_reject_orders_nothing(planned):
    pid = proposal_id(planned, 2, 200)
    body = decide(planned, pid, headers=BETO, action="reject", comentario="sin espacio").json()
    assert body["status"] == "rejected" and body["decision"]["cantidad_final"] == 0
    assert body["decision"]["user"] == "beto"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"action": "adjust", "cantidad": 5}, "comentario"),
        ({"action": "adjust", "cantidad": 5, "comentario": "   "}, "comentario"),
        ({"action": "reject"}, "comentario"),
        ({"action": "reject", "comentario": ""}, "comentario"),
        ({"action": "adjust", "comentario": "ok"}, "cantidad"),
        ({"action": "adjust", "cantidad": -1, "comentario": "ok"}, "cantidad"),
    ],
)
def test_decision_rules(planned, body, message):
    pid = proposal_id(planned, 1, 100)
    r = decide(planned, pid, **body)
    assert r.status_code == 422
    assert message in r.json()["detail"]
    assert planned.get(f"/proposals/{pid}", headers=ANA).json()["status"] == "pending"


def test_unknown_action_is_a_validation_error(planned):
    assert decide(planned, proposal_id(planned, 1, 100), action="maybe").status_code == 422


def test_deciding_twice_is_a_conflict(planned):
    pid = proposal_id(planned, 1, 100)
    assert decide(planned, pid, action="approve").status_code == 200
    r = decide(planned, pid, headers=BETO, action="reject", comentario="tarde")
    assert r.status_code == 409
    after = planned.get(f"/proposals/{pid}", headers=ANA).json()
    assert after["status"] == "approved" and after["decision"]["user"] == "ana"


def test_unknown_proposal_is_404(planned):
    r = decide(planned, 9999, action="approve")
    assert r.status_code == 404
    assert planned.get("/proposals/9999", headers=ANA).status_code == 404


def test_every_decision_is_audited_with_its_user(planned, settings):
    decide(planned, proposal_id(planned, 1, 100), action="approve")
    decide(
        planned,
        proposal_id(planned, 2, 100),
        headers=BETO,
        action="adjust",
        cantidad=3,
        comentario="menos",
    )
    conn = sqlite3.connect(settings.sqlite_path)
    rows = conn.execute(
        "SELECT user, action, entity FROM audit_log WHERE entity = 'proposal' ORDER BY id"
    ).fetchall()
    assert rows == [
        ("ana", "proposal.approve", "proposal"),
        ("beto", "proposal.adjust", "proposal"),
    ]


def test_filter_proposals_by_status(planned):
    decide(planned, proposal_id(planned, 1, 100), action="approve")
    approved = planned.get("/proposals", params={"status": "approved"}, headers=ANA).json()
    assert [(p["tienda"], p["sku"]) for p in approved] == [(1, 100)]
    pending = planned.get("/proposals", params={"status": "pending"}, headers=ANA).json()
    assert len(pending) == 3
    assert planned.get("/proposals", params={"status": "otro"}, headers=ANA).status_code == 422
