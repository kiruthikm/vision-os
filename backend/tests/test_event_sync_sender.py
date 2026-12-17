"""The edge's sync loop: a backlog travels in batches, only fresh critical events go alone, one bad event cannot sink a batch."""

import io
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pytest

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir.parent))

from config import IST
from facial_recognition.event_ledger import EventLedger
from facial_recognition.logger import DetectionLogger, _event_age_seconds, _spread_across_cameras


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeServer:
    """Stands in for the dashboard API. `bad_identity` makes the server refuse any request that contains it."""

    def __init__(self, bad_identity=None, batch_delay=0.0, down_for=0):
        self.calls = []  # (kind, [event ids])
        self.bad_identity = bad_identity
        self.batch_delay = batch_delay
        self.down_for = down_for  # the first N /health requests are refused, as while the API is still starting
        self.health_calls = 0
        self.calls_before_up = 0

    def urlopen(self, req, timeout=None):
        url = req.full_url
        if url.endswith("/health"):
            self.health_calls += 1
            if self.health_calls <= self.down_for:
                raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
            return _Resp(b'{"status": "ok"}')
        if self.health_calls <= self.down_for:
            self.calls_before_up += 1  # a sync request made while the API was still down
        body = json.loads(req.data.decode()) if req.data else {}
        if url.endswith("/api/detections/reconcile"):
            return _Resp(b'{"reconciled_cameras": []}')
        if url.endswith("/api/detections/batch"):
            events = body["detections"]
            self.calls.append(("batch", [e["event_id"] for e in events]))
            if self.batch_delay:
                time.sleep(self.batch_delay)
            if self.bad_identity and any(e["identity"] == self.bad_identity for e in events):
                raise urllib.error.HTTPError(url, 422, "Unprocessable Entity", {}, None)
            return _Resp(json.dumps([{"event_id": e["event_id"]} for e in events]).encode())
        if url.endswith("/api/detections"):
            self.calls.append(("single", [body["event_id"]]))
            if self.bad_identity and body["identity"] == self.bad_identity:
                raise urllib.error.HTTPError(url, 422, "Unprocessable Entity", {}, None)
            return _Resp(b"{}")
        raise AssertionError(f"unexpected call {url}")


def _add(ledger, n, priority, age_seconds, identity="Unknown", camera="cam"):
    ids = []
    for i in range(n):
        ts = datetime.now(IST) - timedelta(seconds=age_seconds, milliseconds=i)
        ids.append(ledger.add_event(
            camera_id=camera, identity=identity, confidence=0.95, event_payload={"bbox": [1, 2, 3, 4]},
            capture_timestamp=ts, priority=priority,
        ))
    return ids


def _states(ledger, ids):
    conn = ledger._get_connection()
    rows = conn.execute("SELECT event_id, sync_status FROM recognition_events").fetchall()
    return {r["event_id"]: r["sync_status"] for r in rows if r["event_id"] in set(ids)}


def _run(tmp_path, monkeypatch, server, fill, wait_for="COMPLETED", timeout=30):
    db = str(tmp_path / "ledger.db")
    monkeypatch.setenv("API_URL", "http://backend.test")
    monkeypatch.setenv("EDGE_API_KEY", "k")
    led = EventLedger(db_path=db, enable_wal=True)
    ids = fill(led)
    monkeypatch.setattr(urllib.request, "urlopen", server.urlopen)
    lg = DetectionLogger(log_path=str(tmp_path / "d.csv"), ledger_db_path=db, export_csv=False)
    try:
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = _states(lg.ledger, ids)
            if all(s in ("COMPLETED", "FAILED") for s in st.values()) and len(st) == len(ids):
                break
            time.sleep(0.1)
        return ids, _states(lg.ledger, ids), time.time() - t0
    finally:
        lg._stop_event.set()


def test_event_age_helper():
    assert _event_age_seconds({"capture_timestamp": datetime.now(IST).isoformat()}) < 2
    assert 55 < _event_age_seconds({"capture_timestamp": (datetime.now(IST) - timedelta(seconds=60)).isoformat()}) < 70
    assert _event_age_seconds({"capture_timestamp": "not a time"}) > 1e8
    assert _event_age_seconds({}) > 1e8


def test_backlog_of_critical_events_travels_in_batches_and_only_fresh_ones_go_alone(tmp_path, monkeypatch):
    server = FakeServer()
    groups = {}

    def fill(led):
        groups["old_critical"] = _add(led, 40, priority=100, age_seconds=900)   # a boosted backlog
        groups["fresh_critical"] = _add(led, 2, priority=100, age_seconds=1)    # e.g. a blacklist match
        groups["high"] = _add(led, 6, priority=75, age_seconds=5)               # strong-score unknown faces
        return groups["old_critical"] + groups["fresh_critical"] + groups["high"]

    ids, states, took = _run(tmp_path, monkeypatch, server, fill)
    assert set(states.values()) == {"COMPLETED"}, states
    singles = [e for k, ev in server.calls if k == "single" for e in ev]
    batched = [e for k, ev in server.calls if k == "batch" for e in ev]
    assert set(singles) == set(groups["fresh_critical"]), "only the fresh critical events go out alone"
    assert set(batched) == set(groups["old_critical"]) | set(groups["high"])
    assert max(len(ev) for k, ev in server.calls if k == "batch") >= 40, "the backlog must travel together"
    assert len([1 for k, _ in server.calls if k == "batch"]) <= 3
    assert took < 15


def test_at_most_a_few_events_go_alone_per_cycle(tmp_path, monkeypatch):
    server = FakeServer()
    ids, states, _ = _run(tmp_path, monkeypatch, server, lambda led: _add(led, 12, priority=100, age_seconds=1))
    assert set(states.values()) == {"COMPLETED"}
    first_cycle_singles = 0
    for kind, ev in server.calls:
        if kind != "single":
            break
        first_cycle_singles += 1
    assert first_cycle_singles <= 3


def test_one_malformed_event_does_not_fail_the_rest_of_its_batch(tmp_path, monkeypatch):
    server = FakeServer(bad_identity="BAD")
    holder = {}

    def fill(led):
        good = _add(led, 15, priority=75, age_seconds=400)
        bad = _add(led, 1, priority=75, age_seconds=400, identity="BAD")
        holder["bad"], holder["good"] = bad, good
        return good + bad

    ids, states, _ = _run(tmp_path, monkeypatch, server, fill)
    assert states[holder["bad"][0]] == "FAILED"
    assert all(states[g] == "COMPLETED" for g in holder["good"]), "the good events must not be failed for the bad one"


def test_spread_across_cameras_takes_turns_and_keeps_each_cameras_order():
    events = [{"camera_id": "lab", "n": i} for i in range(30)] + [{"camera_id": "door", "n": i} for i in range(3)] + [{"camera_id": "hall", "n": i} for i in range(2)]
    out = _spread_across_cameras(events, 9)
    assert len(out) == 9
    assert {e["camera_id"] for e in out} == {"lab", "door", "hall"}, "every camera gets a turn"
    for cam in ("lab", "door", "hall"):
        seq = [e["n"] for e in out if e["camera_id"] == cam]
        assert seq == sorted(seq) and seq == list(range(len(seq))), f"{cam}: oldest first, no gaps"
    assert _spread_across_cameras(events[:5], 9) == events[:5]  # nothing to choose between: untouched
    assert _spread_across_cameras([], 9) == []


def test_busy_cameras_backlog_is_mixed_with_the_others_in_one_batch(tmp_path, monkeypatch):
    server = FakeServer()
    holder = {}

    def fill(led):
        holder["lab"] = _add(led, 60, priority=100, age_seconds=900, camera="lab")   # the oldest and the most
        holder["door"] = _add(led, 4, priority=100, age_seconds=800, camera="door")
        holder["hall"] = _add(led, 4, priority=100, age_seconds=700, camera="hall")
        return holder["lab"] + holder["door"] + holder["hall"]

    ids, states, _ = _run(tmp_path, monkeypatch, server, fill)
    assert set(states.values()) == {"COMPLETED"}
    first_batch = next(ev for kind, ev in server.calls if kind == "batch")
    cams = {"lab": 0, "door": 0, "hall": 0}
    for e in first_batch:
        for cam, group in holder.items():
            if e in group:
                cams[cam] += 1
    assert cams["door"] > 0 and cams["hall"] > 0, f"the first batch should span cameras, got {cams}"


def test_sender_waits_for_the_api_before_its_first_sync(tmp_path, monkeypatch):
    server = FakeServer(down_for=3)
    ids, states, _ = _run(tmp_path, monkeypatch, server, lambda led: _add(led, 5, priority=50, age_seconds=60), timeout=30)
    assert set(states.values()) == {"COMPLETED"}
    assert server.health_calls >= 4
    assert server.calls_before_up == 0, "no event may be sent (and fail) while the API is still starting"


def test_backlog_keeps_flowing_while_the_monitor_says_degraded_if_every_cycle_succeeds(tmp_path, monkeypatch):
    """One slow answer leaves the monitor at 'degraded' for twenty requests; the sender then slept five seconds after
    every cycle, however well the server was answering, and the backlog crawled."""
    from facial_recognition import logger as logger_module
    from facial_recognition.network import NetworkMonitor, NetworkState

    monkeypatch.setattr(NetworkMonitor, "get_state", lambda self: NetworkState.DEGRADED)
    server = FakeServer()
    ids, states, took = _run(tmp_path, monkeypatch, server, lambda led: _add(led, 100, priority=25, age_seconds=600), timeout=40)
    assert set(states.values()) == {"COMPLETED"}
    batches = [ev for k, ev in server.calls if k == "batch"]
    assert len(batches) >= 5 and max(len(b) for b in batches) <= 20, "degraded batches are 20 events"
    assert took < 8, f"100 events in {took:.1f}s: the sender paused between successful cycles"
