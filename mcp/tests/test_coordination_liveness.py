"""Session liveness for the coordination queue (#546 S1): heartbeat, stale claims, takeover.

Hermetic: every manifest lives under tmp_path, and the clock is injected through
``coordination_liveness._clock`` (a dependency of the queue tools, not the unit).
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

import coordination_liveness as cl
import server

T0 = datetime(2030, 1, 1, tzinfo=timezone.utc)


def _iso(dt):
    return dt.isoformat()


def _j(out):
    return json.loads(out)


@pytest.fixture
def clock(monkeypatch):
    now = {"t": T0}
    monkeypatch.setattr(cl, "_clock", lambda: now["t"])
    return now


@pytest.fixture
def inv(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    server._manifest_cache.clear()
    inv_id = "q-liveness"
    assert _j(server.investigation_start(investigation_id=inv_id, title="liveness"))["status"] == "created"
    yield inv_id
    server._manifest_cache.clear()


def _manifest(items, sessions=None):
    coordination = {"version": 1, "items": items}
    if sessions is not None:
        coordination["sessions"] = sessions
    return {"coordination": coordination}


def _claimed(item_id, owner, lease):
    return {"id": item_id, "state": "claimed", "owner_session": owner, "lease_expires_at": lease}


# ---------------------------------------------------------------- pure functions

def test_record_heartbeat_renews_every_lease_of_that_session_and_no_other():
    m = _manifest([
        _claimed("a1", "A", _iso(T0 + timedelta(seconds=10))),
        _claimed("b1", "B", _iso(T0 + timedelta(seconds=10))),
        _claimed("a2", "A", _iso(T0 - timedelta(seconds=5))),  # lapsed but still A's
        {"id": "a3", "state": "done", "owner_session": "A", "lease_expires_at": None},
    ])
    now = T0 + timedelta(seconds=7)
    out = cl.record_heartbeat(m, "A", now=now, ttl_seconds=90)
    expires = _iso(now + timedelta(seconds=90))
    assert out == {
        "owner_session": "A",
        "last_seen": _iso(now),
        "ttl_seconds": 90.0,
        "lease_expires_at": expires,
        "renewed": ["a1", "a2"],
    }
    items = {i["id"]: i for i in m["coordination"]["items"]}
    assert items["a1"]["lease_expires_at"] == expires
    assert items["a2"]["lease_expires_at"] == expires
    assert items["b1"]["lease_expires_at"] == _iso(T0 + timedelta(seconds=10))
    assert items["a3"]["lease_expires_at"] is None
    assert m["coordination"]["sessions"] == {"A": {"last_seen": _iso(now), "ttl_seconds": 90.0}}


def test_record_heartbeat_rejects_an_empty_session():
    m = _manifest([])
    with pytest.raises(ValueError, match="owner_session is required"):
        cl.record_heartbeat(m, "  ", now=T0)
    assert "sessions" not in m["coordination"]


def test_stale_claims_lists_a_quiet_owner_and_not_a_live_one():
    # A heartbeated at T0 with ttl 60 but holds a 4 h lease (the crashed-coordinator case).
    long_lease = _iso(T0 + timedelta(hours=4))
    m = _manifest(
        [_claimed("crashed", "A", long_lease), _claimed("alive", "C", long_lease)],
        sessions={
            "A": {"last_seen": _iso(T0), "ttl_seconds": 60.0},
            "C": {"last_seen": _iso(T0 + timedelta(seconds=30)), "ttl_seconds": 60.0},
        },
    )
    # At exactly the TTL boundary A is still live.
    assert cl.stale_claims(m, now=T0 + timedelta(seconds=60)) == []
    assert cl.stale_claims(m, now=T0 + timedelta(seconds=61)) == [{
        "item_id": "crashed",
        "owner_session": "A",
        "reason": "owner_quiet",
        "last_seen": _iso(T0),
        "lease_expires_at": long_lease,
    }]


def test_stale_claims_without_heartbeats_follows_the_lease_only():
    # Legacy callers never heartbeat: no sessions record, the lease alone decides.
    m = _manifest([
        _claimed("live", "A", _iso(T0 + timedelta(hours=4))),
        _claimed("lapsed", "B", _iso(T0 - timedelta(seconds=1))),
        {"id": "q", "state": "queued", "owner_session": None, "lease_expires_at": None},
    ])
    assert cl.stale_claims(m, now=T0 + timedelta(hours=3)) == [{
        "item_id": "lapsed",
        "owner_session": "B",
        "reason": "lease_expired",
        "last_seen": None,
        "lease_expires_at": _iso(T0 - timedelta(seconds=1)),
    }]


def test_stale_after_seconds_overrides_the_recorded_ttl():
    m = _manifest(
        [_claimed("x", "A", _iso(T0 + timedelta(hours=1)))],
        sessions={"A": {"last_seen": _iso(T0), "ttl_seconds": 600.0}},
    )
    now = T0 + timedelta(seconds=120)
    assert cl.stale_claims(m, now=now) == []
    assert [c["item_id"] for c in cl.stale_claims(m, now=now, stale_after_seconds=60)] == ["x"]


def test_blocked_item_of_a_quiet_owner_is_listed_and_of_a_live_owner_is_not():
    # Blocked items carry no lease; only the owner's heartbeat age can mark them stale.
    def blocked(item_id, owner):
        return {"id": item_id, "state": "blocked", "owner_session": owner, "lease_expires_at": None}

    m = _manifest(
        [blocked("b-live", "C"), blocked("b-quiet", "A"), blocked("b-legacy", "D")],
        sessions={
            "A": {"last_seen": _iso(T0), "ttl_seconds": 60.0},
            "C": {"last_seen": _iso(T0 + timedelta(seconds=50)), "ttl_seconds": 60.0},
        },
    )
    assert cl.stale_claims(m, now=T0 + timedelta(seconds=60)) == []
    assert cl.stale_claims(m, now=T0 + timedelta(seconds=100)) == [{
        "item_id": "b-quiet",
        "owner_session": "A",
        "reason": "owner_quiet",
        "last_seen": _iso(T0),
        "lease_expires_at": None,
    }]


# ---------------------------------------------------------------- queue tools

def test_heartbeat_tool_renews_claims_and_persists_last_seen(inv, clock, tmp_path):
    server.investigation_queue_enqueue(investigation_id=inv, item_id="w1")
    server.investigation_queue_enqueue(investigation_id=inv, item_id="w2")
    server.investigation_queue_claim(investigation_id=inv, item_id="w1", owner_session="A", lease_seconds=30)
    server.investigation_queue_claim(investigation_id=inv, item_id="w2", owner_session="B", lease_seconds=30)
    clock["t"] = T0 + timedelta(seconds=20)
    out = _j(server.investigation_queue_heartbeat(investigation_id=inv, owner_session="A", lease_seconds=120))
    assert out == {
        "heartbeat": True,
        "owner_session": "A",
        "last_seen": _iso(T0 + timedelta(seconds=20)),
        "ttl_seconds": 120.0,
        "lease_expires_at": _iso(T0 + timedelta(seconds=140)),
        "renewed": ["w1"],
    }
    stored = json.loads((tmp_path / inv / "manifest.json").read_text())
    leases = {i["id"]: i["lease_expires_at"] for i in stored["coordination"]["items"]}
    assert leases == {"w1": _iso(T0 + timedelta(seconds=140)), "w2": _iso(T0 + timedelta(seconds=30))}
    assert stored["coordination"]["sessions"] == {
        "A": {"last_seen": _iso(T0 + timedelta(seconds=20)), "ttl_seconds": 120.0},
    }


def test_takeover_refused_while_owner_live_and_allowed_once_quiet(inv, clock):
    server.investigation_queue_enqueue(investigation_id=inv, item_id="run", notes="probe C")
    server.investigation_queue_claim(investigation_id=inv, item_id="run", owner_session="A", lease_seconds=14400)
    server.investigation_queue_heartbeat(investigation_id=inv, owner_session="A", lease_seconds=60)
    # Heartbeat shortened A's lease to its TTL; reclaim the long lease as the crashed coordinator did.
    server.investigation_queue_claim(investigation_id=inv, item_id="run", owner_session="A", lease_seconds=14400)

    clock["t"] = T0 + timedelta(seconds=59)
    refused = _j(server.investigation_queue_claim(
        investigation_id=inv, item_id="run", owner_session="B", lease_seconds=300, takeover=True))
    assert refused == {"error": "Queue item 'run' is held by live session 'A'; takeover refused."}
    status = _j(server.investigation_queue_status(investigation_id=inv, item_id="run"))["queue"][0]
    assert (status["owner_session"], status["owner_live"], status["stale"]) == ("A", True, False)
    assert status["notes"] == "probe C"

    clock["t"] = T0 + timedelta(seconds=61)
    taken = _j(server.investigation_queue_claim(
        investigation_id=inv, item_id="run", owner_session="B", lease_seconds=300, takeover=True))
    handoff = f"[handoff {_iso(T0 + timedelta(seconds=61))}] A -> B (owner_quiet)"
    assert taken["claimed"] is True
    assert taken["handoff"] == handoff
    assert taken["item"]["owner_session"] == "B"
    assert taken["item"]["notes"] == "probe C\n" + handoff
    assert taken["item"]["lease_expires_at"] == _iso(T0 + timedelta(seconds=361))


def test_plain_claim_does_not_take_over_a_quiet_owner_with_a_live_lease(inv, clock):
    # Without takeover=True, the pre-#546 lease rule is unchanged: a live lease blocks B.
    server.investigation_queue_enqueue(investigation_id=inv, item_id="run")
    server.investigation_queue_heartbeat(investigation_id=inv, owner_session="A", lease_seconds=60)
    server.investigation_queue_claim(investigation_id=inv, item_id="run", owner_session="A", lease_seconds=14400)
    clock["t"] = T0 + timedelta(seconds=61)
    plain = _j(server.investigation_queue_claim(investigation_id=inv, item_id="run", owner_session="B"))
    assert plain == {"error": "Queue item 'run' is already claimed by session 'A'."}
    explicit = _j(server.investigation_queue_claim(
        investigation_id=inv, item_id="run", owner_session="B", takeover=True))
    assert explicit["item"]["owner_session"] == "B"


def test_never_heartbeating_owner_keeps_plain_lease_semantics(inv, clock):
    server.investigation_queue_enqueue(investigation_id=inv, item_id="legacy")
    server.investigation_queue_claim(investigation_id=inv, item_id="legacy", owner_session="A", lease_seconds=300)

    clock["t"] = T0 + timedelta(seconds=299)
    refused = _j(server.investigation_queue_claim(
        investigation_id=inv, item_id="legacy", owner_session="B", takeover=True))
    assert refused == {"error": "Queue item 'legacy' is held by live session 'A'; takeover refused."}

    clock["t"] = T0 + timedelta(seconds=300)
    taken = _j(server.investigation_queue_claim(
        investigation_id=inv, item_id="legacy", owner_session="B", takeover=True))
    assert taken["handoff"] == f"[handoff {_iso(T0 + timedelta(seconds=300))}] A -> B (lease_expired)"
    assert taken["item"]["notes"] == taken["handoff"]


def test_status_flags_stale_claims_and_stale_only_filters_to_them(inv, clock):
    for item_id in ("quiet", "live", "open", "parked-a", "parked-c"):
        server.investigation_queue_enqueue(investigation_id=inv, item_id=item_id)
    server.investigation_queue_heartbeat(investigation_id=inv, owner_session="A", lease_seconds=60)
    server.investigation_queue_heartbeat(investigation_id=inv, owner_session="C", lease_seconds=600)
    server.investigation_queue_claim(investigation_id=inv, item_id="quiet", owner_session="A", lease_seconds=3600)
    server.investigation_queue_claim(investigation_id=inv, item_id="live", owner_session="C", lease_seconds=3600)
    for item_id, owner in (("parked-a", "A"), ("parked-c", "C")):
        server.investigation_queue_claim(investigation_id=inv, item_id=item_id, owner_session=owner)
        server.investigation_queue_complete(
            investigation_id=inv, item_id=item_id, owner_session=owner, state="blocked")

    clock["t"] = T0 + timedelta(seconds=120)
    full = _j(server.investigation_queue_status(investigation_id=inv))
    flags = {i["id"]: (i["owner_live"], i["stale"], i["lease_expired"]) for i in full["queue"]}
    assert flags == {
        "quiet": (False, True, False),
        "live": (True, False, False),
        "open": (None, False, False),
        "parked-a": (False, True, False),
        "parked-c": (True, False, False),
    }
    stale = _j(server.investigation_queue_status(investigation_id=inv, stale_only=True))
    assert [i["id"] for i in stale["queue"]] == ["quiet", "parked-a"]
    assert stale["item_count"] == 2
