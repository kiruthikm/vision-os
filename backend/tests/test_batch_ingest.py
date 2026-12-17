"""Batch ingest: every event saved exactly once, cheap retries, cameras in parallel, few database round trips."""

import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event as sa_event

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir.parent))

from config import IST
from database import SessionLocal, engine
from main import app
from models import Detection, SequenceAcknowledgment

client = TestClient(app)
EDGE_KEY = os.environ.get("EDGE_API_KEY", "test-edge-api-key")
HEADERS = {"X-API-Key": EDGE_KEY}


def _event(camera_id, device_id, seq, identity="Unknown"):
    return {
        "camera_id": camera_id,
        "identity": identity,
        "confidence": 0.8,
        "bbox": [10, 10, 100, 100],
        "timestamp": datetime.now(IST).isoformat(),
        "event_id": f"evt_batch_{uuid.uuid4().hex}",
        "device_id": device_id,
        "sequence_number": seq,
        "clock_source": "edge_pc",
    }


def _batch(cameras, per_camera, device_id=None):
    device_id = device_id or f"dev_{uuid.uuid4().hex[:8]}"
    cams = [f"cam_{uuid.uuid4().hex[:8]}" for _ in range(cameras)]
    events = []
    for seq in range(1, per_camera + 1):  # interleaved, like the edge's priority/created order
        for cam in cams:
            events.append(_event(cam, device_id, seq))
    return cams, device_id, events


def _stored(event_ids):
    with SessionLocal() as db:
        return {r[0] for r in db.query(Detection.event_id).filter(Detection.event_id.in_(event_ids)).all()}


def test_batch_saves_every_event_once_and_answers_for_all():
    cams, dev, events = _batch(cameras=4, per_camera=3)
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    ids = {e["event_id"] for e in events}
    assert {b["event_id"] for b in body} == ids
    assert all(b["inserted"] is True for b in body)
    assert _stored(ids) == ids
    # every camera's sequence was acknowledged up to its last event
    with SessionLocal() as db:
        acks = {a.camera_id: a.last_acknowledged_sequence for a in db.query(SequenceAcknowledgment).filter(SequenceAcknowledgment.device_id == dev)}
    assert acks == {c: 3 for c in cams}


def test_resent_batch_is_answered_from_storage_without_image_checks(monkeypatch):
    import routers.detections as det

    cams, dev, events = _batch(cameras=3, per_camera=2)
    first = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert first.status_code == 200

    calls = []
    real = det.verify_server_liveness_and_image
    monkeypatch.setattr(det, "verify_server_liveness_and_image", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    second = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert second.status_code == 200
    body = second.json()
    assert {b["event_id"] for b in body} == {e["event_id"] for e in events}
    assert all(b["inserted"] is False for b in body)
    assert calls == [], "a retry of a stored event must not repeat the expensive image checks"
    assert len(_stored({e["event_id"] for e in events})) == len(events)  # nothing was inserted twice


def test_one_failing_event_does_not_poison_the_rest(monkeypatch):
    import routers.detections as det

    cams, dev, events = _batch(cameras=3, per_camera=3)
    bad = events[4]["event_id"]
    real = det._save_detection

    def flaky(req, db, edge_id, ctx=None):
        if req.event_id == bad:
            db.execute(__import__("sqlalchemy").text("select * from table_that_does_not_exist"))
        return real(req, db, edge_id, ctx)

    monkeypatch.setattr(det, "_save_detection", flaky)
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200
    answered = {b["event_id"] for b in resp.json()}
    assert bad not in answered
    assert answered == {e["event_id"] for e in events} - {bad}
    assert _stored({e["event_id"] for e in events}) == answered


def test_each_camera_is_saved_in_sequence_order(monkeypatch):
    import routers.detections as det

    cams, dev, events = _batch(cameras=3, per_camera=5)
    order = {c: [] for c in cams}
    lock = threading.Lock()
    real = det._save_detection

    def recording(req, db, edge_id, ctx=None):
        with lock:
            order[req.camera_id].append(req.sequence_number)
        return real(req, db, edge_id, ctx)

    monkeypatch.setattr(det, "_save_detection", recording)
    assert client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS).status_code == 200
    for cam, seqs in order.items():
        assert seqs == sorted(seqs) == [1, 2, 3, 4, 5], f"{cam} saved out of order: {seqs}"


def test_cameras_are_saved_side_by_side(monkeypatch):
    import routers.detections as det

    cams, dev, events = _batch(cameras=6, per_camera=2)
    real = det._save_detection

    def slow(req, db, edge_id, ctx=None):
        time.sleep(0.25)  # stands in for the database round trips
        return real(req, db, edge_id, ctx)

    monkeypatch.setattr(det, "_save_detection", slow)
    t0 = time.time()
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    took = time.time() - t0
    assert resp.status_code == 200 and len(resp.json()) == 12
    # strictly one after another would take 12 * 0.25 = 3.0 s; six cameras side by side take about 0.5 s
    assert took < 1.8, f"cameras were not saved in parallel ({took:.2f}s)"


def test_database_statements_per_detection_stay_low():
    """About 20 statements per detection before; keep a ceiling so it cannot creep back up."""
    statements = []

    def count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.split()[0].upper())

    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    client.post("/api/detections", json=_event(cam, dev, 1), headers=HEADERS)  # warm up: creates camera, ack row
    sa_event.listen(engine, "before_cursor_execute", count)
    try:
        r = client.post("/api/detections", json=_event(cam, dev, 2), headers=HEADERS)
    finally:
        sa_event.remove(engine, "before_cursor_execute", count)
    assert r.status_code == 200 and r.json()["inserted"] is True
    # SQLite also reports its own PRAGMAs; count the real work only
    work = [s for s in statements if s in ("SELECT", "INSERT", "UPDATE", "DELETE", "COMMIT")]
    assert len(work) <= 12, f"{len(work)} statements for one detection: {work}"


@pytest.fixture
def enforce_foreign_keys():
    """SQLite ignores foreign keys unless asked; Postgres, which production uses, always enforces them."""
    def on_connect(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    sa_event.listen(engine, "connect", on_connect)
    engine.dispose()  # drop pooled connections so the new ones carry the pragma
    try:
        yield
    finally:
        sa_event.remove(engine, "connect", on_connect)
        engine.dispose()


def test_sequence_acknowledgment_follows_the_detection_row(enforce_foreign_keys):
    """sequence_acknowledgments.last_synced_event_id points at the detection: the detection must be written first.

    SQLAlchemy does not order two tables that are linked only by a plain column, so which statement came first used to
    depend on the process; Postgres then refused the UPDATE (ForeignKeyViolation, HTTP 500, event retried forever).
    This pins the order the code relies on, with foreign keys enforced as in production."""
    cams, dev, events = _batch(cameras=3, per_camera=3)
    assert client.post("/api/detections", json=events[0], headers=HEADERS).status_code == 200  # creates the ack row

    seen = []

    def record(conn, cursor, statement, parameters, context, executemany):
        seen.append(" ".join(statement.split()))

    sa_event.listen(engine, "before_cursor_execute", record)
    try:
        resp = client.post("/api/detections/batch", json={"detections": events[1:]}, headers=HEADERS)
    finally:
        sa_event.remove(engine, "before_cursor_execute", record)
    assert resp.status_code == 200, resp.text
    assert {b["event_id"] for b in resp.json()} | {events[0]["event_id"]} == {e["event_id"] for e in events}

    # Cameras run side by side on their own connections, so check the order per camera: take each ack UPDATE that sets
    # last_synced_event_id and require that the detection INSERT for that event came earlier in the recorded stream.
    inserts = [i for i, st in enumerate(seen) if st.upper().startswith("INSERT INTO DETECTIONS")]
    updates = [i for i, st in enumerate(seen) if st.upper().startswith("UPDATE SEQUENCE_ACKNOWLEDGMENTS") and "last_synced_event_id" in st]
    assert inserts and updates
    assert len(updates) == len(cams), "one ack UPDATE per camera"
    for n, u in enumerate(sorted(updates), start=1):
        assert sum(1 for i in inserts if i < u) >= n, f"ack UPDATE #{n} ran before its detection was inserted"
    with SessionLocal() as db:
        acks = {a.camera_id: a.last_synced_event_id for a in db.query(SequenceAcknowledgment).filter(SequenceAcknowledgment.device_id == dev)}
    last = {c: [e for e in events if e["camera_id"] == c][-1]["event_id"] for c in cams}
    assert acks == last


# ---- a camera's events are saved together, in one transaction ---------------------------------------------------

def _count_statements(fn):
    seen = []

    def record(conn, cursor, statement, parameters, context, executemany):
        word = statement.split()[0].upper()
        if word in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            seen.append(word)

    commits = []
    sa_event.listen(engine, "before_cursor_execute", record)
    sa_event.listen(engine, "commit", lambda conn: commits.append(1))
    try:
        fn()
    finally:
        sa_event.remove(engine, "before_cursor_execute", record)
    return len(seen), len(commits)


def test_a_cameras_events_cost_the_same_round_trips_however_many_there_are():
    """Each statement waits a network round trip on a hosted database: ten events must not cost ten times one."""
    def post(n):
        cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
        client.post("/api/detections", json=_event(cam, dev, 1), headers=HEADERS)  # creates camera and ack row
        events = [_event(cam, dev, seq) for seq in range(2, 2 + n)]
        return lambda: client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)

    one, commits_one = _count_statements(post(1))
    ten, commits_ten = _count_statements(post(10))
    assert commits_ten == 1, f"ten events of one camera were committed {commits_ten} times"
    assert ten <= one + 3, f"1 event took {one} statements but 10 events took {ten}"
    assert ten <= 12


def test_group_save_answers_and_stores_everything_with_foreign_keys_enforced(enforce_foreign_keys):
    from models import Alert, EventProvenance

    cams, dev, events = _batch(cameras=2, per_camera=6)
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    ids = {e["event_id"] for e in events}
    assert {b["event_id"] for b in resp.json()} == ids and all(b["inserted"] for b in resp.json())
    with SessionLocal() as db:
        assert {r[0] for r in db.query(EventProvenance.event_id).filter(EventProvenance.event_id.in_(ids))} == ids
        det_ids = [r[0] for r in db.query(Detection.id).filter(Detection.event_id.in_(ids))]
        assert db.query(Alert).filter(Alert.detection_id.in_(det_ids)).count() == len(ids)  # unknown face: one alert each
        acks = {a.camera_id: (a.last_acknowledged_sequence, a.last_synced_event_id) for a in
                db.query(SequenceAcknowledgment).filter(SequenceAcknowledgment.device_id == dev)}
    for cam in cams:
        last = [e for e in events if e["camera_id"] == cam][-1]["event_id"]
        assert acks[cam] == (6, last)


def test_sequence_flags_in_a_group_match_one_at_a_time():
    """Gap, out-of-order and duplicate sequence numbers are judged against the events saved just before them."""
    def run(batched):
        cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
        events = [_event(cam, dev, n) for n in (1, 2, 5, 3, 5, 6)]  # a gap before 5, 3 comes late, 5 repeats
        if batched:
            out = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS).json()
        else:
            out = [client.post("/api/detections", json=e, headers=HEADERS).json() for e in events]
        by_seq = {e["event_id"]: e["sequence_number"] for e in events}
        flags = [(by_seq[o["event_id"]], o["inserted"], o["sync_info"]["is_gap_detected"],
                  o["sync_info"]["is_out_of_order"], o["sync_info"]["is_duplicate"],
                  o["sync_info"]["last_acknowledged_sequence"]) for o in out]
        with SessionLocal() as db:
            ack = db.query(SequenceAcknowledgment).filter(SequenceAcknowledgment.device_id == dev).one()
            return flags, ack.last_acknowledged_sequence
    assert run(batched=True) == run(batched=False)


def test_a_failing_group_is_saved_again_event_by_event_and_leaves_no_half_saved_rows(monkeypatch):
    import routers.detections as det

    cams, dev, events = _batch(cameras=1, per_camera=5)
    bad = events[3]["event_id"]
    # the fourth event blows up when the group is prepared; the careful path then runs and skips only that one
    real_save = det._save_detection

    def patched(req, db, edge_id, ctx=None):
        if req.event_id == bad:
            raise RuntimeError("bad event")
        return real_save(req, db, edge_id, ctx)

    monkeypatch.setattr(det, "_save_detection", patched)
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200
    ids = {e["event_id"] for e in events} - {bad}
    assert {b["event_id"] for b in resp.json()} == ids
    assert _stored({e["event_id"] for e in events}) == ids
    from models import EventProvenance
    with SessionLocal() as db:
        assert db.query(EventProvenance).filter(EventProvenance.event_id.in_(ids)).count() == len(ids)


def test_named_person_first_seen_in_the_middle_of_a_group_saves_cleanly(enforce_foreign_keys):
    """Creating the profile commits; what the group already holds must be saved with its rows, not torn apart."""
    from models import Profile, EventProvenance

    name = f"newcomer_{uuid.uuid4().hex[:6]}"
    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    events = [_event(cam, dev, 1), _event(cam, dev, 2), _event(cam, dev, 3, identity=name),
              _event(cam, dev, 4), _event(cam, dev, 5, identity=name)]
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    ids = {e["event_id"] for e in events}
    assert {b["event_id"] for b in resp.json()} == ids
    with SessionLocal() as db:
        assert db.query(Profile).filter(Profile.name == name).count() == 1
        assert db.query(EventProvenance).filter(EventProvenance.event_id.in_(ids)).count() == 5
        named = db.query(Detection).filter(Detection.event_id.in_([events[2]["event_id"], events[4]["event_id"]])).all()
        assert len(named) == 2 and all(d.profile_id for d in named)


def test_person_moving_between_cameras_gets_one_transition_not_one_per_event():
    from models import CameraTransition, Profile

    name = f"walker_{uuid.uuid4().hex[:6]}"
    dev = f"dev_{uuid.uuid4().hex[:8]}"
    cam_a, cam_b = f"cam_a_{uuid.uuid4().hex[:6]}", f"cam_b_{uuid.uuid4().hex[:6]}"
    first = _event(cam_a, dev, 1, identity=name)
    assert client.post("/api/detections", json=first, headers=HEADERS).status_code == 200
    later = [_event(cam_b, dev, n, identity=name) for n in (1, 2, 3)]
    assert client.post("/api/detections/batch", json={"detections": later}, headers=HEADERS).status_code == 200
    with SessionLocal() as db:
        pid = db.query(Profile.id).filter(Profile.name == name).scalar()
        moves = db.query(CameraTransition).filter(CameraTransition.profile_id == pid).all()
    assert [(m.from_camera_id, m.to_camera_id) for m in moves] == [(cam_a, cam_b)]


def test_stream_skew_alert_is_raised_once_per_camera_in_a_group():
    from models import Alert

    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    old = (datetime.now(IST).replace(microsecond=0) - __import__("datetime").timedelta(minutes=30)).isoformat()
    events = []
    for n in range(1, 5):
        e = _event(cam, dev, n)
        e["timestamp"] = old
        events.append(e)
    assert client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS).status_code == 200
    with SessionLocal() as db:
        skew = db.query(Alert).filter(Alert.camera_id == cam, Alert.reason.like("Stream Timestamp Skew%")).count()
    assert skew == 1


def test_group_failing_after_a_profile_was_created_still_keeps_every_earlier_events_rows(monkeypatch):
    """Creating a profile commits mid-group. If the group then fails, earlier events must not lose their provenance
    and alert rows (they would be stored, then answered 'already stored' by the retry, and never get them)."""
    import routers.detections as det
    from models import EventProvenance, Alert

    name = f"newcomer_{uuid.uuid4().hex[:6]}"
    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    events = [_event(cam, dev, 1), _event(cam, dev, 2), _event(cam, dev, 3, identity=name), _event(cam, dev, 4)]
    bad = events[3]["event_id"]
    real_save = det._save_detection

    def patched(req, db, edge_id, ctx=None):
        if req.event_id == bad:
            raise RuntimeError("bad event")
        return real_save(req, db, edge_id, ctx)

    monkeypatch.setattr(det, "_save_detection", patched)
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200
    good = {e["event_id"] for e in events} - {bad}
    with SessionLocal() as db:
        assert {r[0] for r in db.query(EventProvenance.event_id).filter(EventProvenance.event_id.in_(good))} == good
        det_ids = [r[0] for r in db.query(Detection.id).filter(Detection.event_id.in_(good))]
        assert db.query(Alert).filter(Alert.detection_id.in_(det_ids)).count() >= 2  # the unknown faces' alerts


# ---- the "sequence number already stored?" question must stay cheap on the hosted database ----------------------

def _flags(resp_json, event):
    row = next(r for r in resp_json if r["event_id"] == event["event_id"])
    return row["inserted"], row["sync_info"]["is_duplicate"]


def test_same_sequence_number_near_in_time_is_still_reported_as_a_duplicate():
    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    first = _event(cam, dev, 7)
    again = _event(cam, dev, 7)  # another event_id, same device/camera/sequence, a moment later
    assert client.post("/api/detections", json=first, headers=HEADERS).status_code == 200
    single = client.post("/api/detections", json=again, headers=HEADERS).json()
    assert single["sync_info"]["is_duplicate"] is True

    cam2 = f"cam_{uuid.uuid4().hex[:8]}"
    a, b = _event(cam2, dev, 3), _event(cam2, dev, 3)
    assert client.post("/api/detections/batch", json={"detections": [a]}, headers=HEADERS).status_code == 200
    out = client.post("/api/detections/batch", json={"detections": [b]}, headers=HEADERS).json()
    assert _flags(out, b)[1] is True
    # and inside one group: the second use of a number is a duplicate of the first
    cam3 = f"cam_{uuid.uuid4().hex[:8]}"
    c, d = _event(cam3, dev, 5), _event(cam3, dev, 5)
    out = client.post("/api/detections/batch", json={"detections": [c, d]}, headers=HEADERS).json()
    assert _flags(out, c)[1] is False and _flags(out, d)[1] is True


def test_sequence_number_reused_hours_later_is_a_new_event_not_a_duplicate():
    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    first = _event(cam, dev, 9)
    later = _event(cam, dev, 9)
    later["timestamp"] = (datetime.now(IST) + __import__("datetime").timedelta(hours=3)).isoformat()
    assert client.post("/api/detections", json=first, headers=HEADERS).status_code == 200
    out = client.post("/api/detections/batch", json={"detections": [later]}, headers=HEADERS).json()
    assert _flags(out, later) == (True, False)


def test_sequence_lookups_are_bounded_in_time_so_the_database_need_not_read_the_whole_camera():
    seen = []

    def record(conn, cursor, statement, parameters, context, executemany):
        flat = " ".join(statement.split())
        if flat.upper().startswith("SELECT") and "sequence_number IN" in flat or "detections.sequence_number =" in flat:
            seen.append(flat)

    cam, dev = f"cam_{uuid.uuid4().hex[:8]}", f"dev_{uuid.uuid4().hex[:8]}"
    sa_event.listen(engine, "before_cursor_execute", record)
    try:
        client.post("/api/detections", json=_event(cam, dev, 1), headers=HEADERS)
        client.post("/api/detections/batch", json={"detections": [_event(cam, dev, 2), _event(cam, dev, 3)]}, headers=HEADERS)
    finally:
        sa_event.remove(engine, "before_cursor_execute", record)
    assert len(seen) >= 2, seen
    for statement in seen:
        assert "detections.timestamp >=" in statement and "detections.timestamp <=" in statement, statement
