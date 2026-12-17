"""Forensic search and the movement trajectory: window handling, filters, probe choice, unregistered subjects."""

import json
import os
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir.parent))

from auth import create_access_token
from config import ist_now
from database import SessionLocal
from main import app
from models import (
    Camera, CameraTransition, Detection, DetectionStatus, Embedding, Gender, Profile, ProfileRole, UnregisteredSubject,
)
from routers.forensic import profile_probe_vector

client = TestClient(app)


def _auth():
    return {"Authorization": f"Bearer {create_access_token({'sub': 'admin'})}"}


def _tag():
    return uuid.uuid4().hex[:8]


def _vec(*pairs):
    """512-D vector with the given {index: value} entries."""
    v = [0.0] * 512
    for index, value in pairs:
        v[index] = value
    return v


def _camera(db, tag, name="Cam", zone="Zone A"):
    camera_id = f"cam_{tag}"
    db.add(Camera(id=camera_id, name=f"{name} {tag}", zone=zone))
    return camera_id


def _detection(db, *, camera_id, profile_id=None, when, confidence=0.7, gender=None, unregistered_id=None):
    db.add(Detection(
        id=str(uuid.uuid4()), event_id=f"evt_{uuid.uuid4().hex}", camera_id=camera_id, profile_id=profile_id,
        unregistered_subject_id=unregistered_id, timestamp=when, status=DetectionStatus.recognized,
        confidence=confidence, bbox="[1, 2, 3, 4]", gender=gender,
    ))


def _profile(db, tag, vectors):
    profile_id = f"p_{tag}"
    db.add(Profile(id=profile_id, name=f"Person {tag}", role=ProfileRole.employee, embedding_count=len(vectors)))
    for vector in vectors:
        db.add(Embedding(id=str(uuid.uuid4()), profile_id=profile_id, vector=vector))
    return profile_id


def _trajectory(**params):
    resp = client.get("/api/analytics/trajectory", params=params, headers=_auth())
    assert resp.status_code == 200, resp.text
    return resp.json()


def _fmt(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


# ---- trajectory window ---------------------------------------------------------------------------------------------

def test_trajectory_uses_the_requested_window_oldest_first():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        pid = _profile(db, tag, [_vec((0, 1.0))])
        for hours_ago in (5, 2, 0.5):
            _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(hours=hours_ago))
        db.commit()
    data = _trajectory(profileId=pid, date_from=_fmt(now - timedelta(hours=3)), date_to=_fmt(now))
    assert data["totalSightings"] == 2 and data["truncated"] is False
    times = [node["timestamp"] for node in data["path"]]
    assert len(times) == 2 and times == sorted(times)


def test_an_empty_window_does_not_fall_back_to_the_whole_history():
    """It used to return every sighting ever recorded when the window had none, so the page showed days the operator
    had not asked for."""
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        pid = _profile(db, tag, [_vec((0, 1.0))])
        for days_ago in (3, 4):
            _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(days=days_ago))
        db.commit()
    for params in ({"hours": 24}, {"date_from": _fmt(now - timedelta(hours=6)), "date_to": _fmt(now)}):
        data = _trajectory(profileId=pid, **params)
        assert data["path"] == [] and data["totalSightings"] == 0


def test_default_window_is_the_last_24_hours_of_wall_clock_time():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        pid = _profile(db, tag, [_vec((0, 1.0))])
        _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(hours=23))
        _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(hours=25))
        db.commit()
    assert _trajectory(profileId=pid)["totalSightings"] == 1


def test_trajectory_camera_and_gender_filters_apply():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam_a, cam_b = _camera(db, f"{tag}a"), _camera(db, f"{tag}b")
        pid = _profile(db, tag, [_vec((0, 1.0))])
        _detection(db, camera_id=cam_a, profile_id=pid, when=now - timedelta(hours=1), gender=Gender.male)
        _detection(db, camera_id=cam_b, profile_id=pid, when=now - timedelta(hours=2), gender=Gender.female)
        _detection(db, camera_id=cam_b, profile_id=pid, when=now - timedelta(hours=3), gender=Gender.female)
        db.commit()
    assert _trajectory(profileId=pid)["totalSightings"] == 3
    only_b = _trajectory(profileId=pid, camera_ids=cam_b)
    assert only_b["totalSightings"] == 2 and {n["cameraId"] for n in only_b["path"]} == {cam_b}
    assert _trajectory(profileId=pid, camera_ids=f"{cam_a}, {cam_b}")["totalSightings"] == 3
    assert _trajectory(profileId=pid, gender="male")["totalSightings"] == 1
    assert _trajectory(profileId=pid, gender="all")["totalSightings"] == 3


def test_limit_keeps_the_newest_sightings_and_reports_the_total():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        pid = _profile(db, tag, [_vec((0, 1.0))])
        for minutes_ago in (50, 40, 30, 20, 10):
            _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(minutes=minutes_ago))
        db.commit()
    data = _trajectory(profileId=pid, limit=2)
    assert data["totalSightings"] == 5 and data["truncated"] is True and len(data["path"]) == 2
    kept = [datetime.fromisoformat(n["timestamp"]).replace(tzinfo=None) for n in data["path"]]
    assert kept == sorted(kept) and min(kept) > now - timedelta(minutes=25), "the newest two, oldest first"


def test_trajectory_of_an_unregistered_subject_honours_the_window():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        unreg_id = f"u_{tag}"
        db.add(UnregisteredSubject(id=unreg_id, display_name=f"Visitor {tag}", representative_embedding=_vec((0, 1.0))))
        _detection(db, camera_id=cam, unregistered_id=unreg_id, when=now - timedelta(hours=1))
        _detection(db, camera_id=cam, unregistered_id=unreg_id, when=now - timedelta(days=3))
        db.commit()
    assert _trajectory(profileId=unreg_id, hours=24)["totalSightings"] == 1


def test_movement_network_window_is_wall_clock_time():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam_a, cam_b = _camera(db, f"{tag}a"), _camera(db, f"{tag}b")
        pid = _profile(db, tag, [_vec((0, 1.0))])
        for hours_ago in (23, 26):
            db.add(CameraTransition(
                id=str(uuid.uuid4()), profile_id=pid, from_camera_id=cam_a, to_camera_id=cam_b,
                detected_at=now - timedelta(hours=hours_ago), travel_seconds=30.0,
            ))
        db.commit()
    edges = client.get("/api/analytics/movement-network", params={"hours": 24}, headers=_auth()).json()["edges"]
    mine = [e for e in edges if e["fromCameraId"] == cam_a and e["toCameraId"] == cam_b]
    assert len(mine) == 1 and mine[0]["count"] == 1


# ---- forensic search -----------------------------------------------------------------------------------------------

def test_probe_is_the_normalised_mean_of_the_profile_vectors_whatever_their_order():
    tag = _tag()
    with SessionLocal() as db:
        first = _profile(db, f"{tag}1", [_vec((0, 1.0)), _vec((1, 1.0))])
        second = _profile(db, f"{tag}2", [_vec((1, 1.0)), _vec((0, 1.0))])
        db.commit()
        probe_a = profile_probe_vector(db.get(Profile, first))
        probe_b = profile_probe_vector(db.get(Profile, second))
    assert probe_a == pytest.approx(probe_b)
    assert probe_a[0] == pytest.approx(0.70710678, abs=1e-5) and probe_a[1] == pytest.approx(0.70710678, abs=1e-5)
    assert sum(x * x for x in probe_a) == pytest.approx(1.0, abs=1e-5)


def test_probe_skips_unusable_vectors_and_gives_none_when_nothing_is_usable():
    from types import SimpleNamespace as NS

    def profile(*vectors):
        return NS(embeddings=[NS(vector=v) for v in vectors])

    mixed = profile([0.5] * 10, None, "not json", _vec(), _vec((3, 2.0)))  # wrong size, missing, garbage, all zero, good
    assert profile_probe_vector(mixed)[3] == pytest.approx(1.0)
    assert profile_probe_vector(profile()) is None
    assert profile_probe_vector(profile(None, [0.5] * 10)) is None
    assert profile_probe_vector(profile(_vec((0, 1.0)), _vec((0, -1.0)))) is None, "vectors that cancel out give no direction"
    assert profile_probe_vector(profile(json.dumps(_vec((5, 3.0)))))[5] == pytest.approx(1.0), "sqlite stores vectors as JSON text"


def _search(**data):
    return client.post("/api/forensic/search", headers=_auth(), data=data)


def test_gallery_search_finds_the_profile_itself_with_full_score():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        pid = _profile(db, tag, [_vec((7, 1.0)), _vec((7, 2.0))])
        _detection(db, camera_id=cam, profile_id=pid, when=now - timedelta(minutes=5))
        db.commit()
    resp = _search(profile_id=pid, threshold=0.6)
    assert resp.status_code == 200
    mine = [m for m in resp.json() if m["profile_id"] == pid]
    assert len(mine) == 1 and mine[0]["match_score"] == pytest.approx(1.0, abs=1e-4)


def test_search_by_an_unregistered_subject_finds_that_subject():
    """Every unregistered subject was dropped: the code read `capture_count` and `last_seen`, which the model does not
    have, inside a bare `except` that skipped the subject without a trace."""
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        unreg_id = f"u_{tag}"
        db.add(UnregisteredSubject(id=unreg_id, display_name=f"Visitor {tag}", representative_embedding=_vec((11, 1.0))))
        for minutes_ago in (3, 9):
            _detection(db, camera_id=cam, unregistered_id=unreg_id, when=now - timedelta(minutes=minutes_ago))
        db.commit()
    resp = _search(profile_id=unreg_id, threshold=0.6)
    assert resp.status_code == 200
    mine = [m for m in resp.json() if m["profile_id"] == unreg_id]
    assert len(mine) == 1
    assert mine[0]["role"] == "visitor" and mine[0]["match_score"] == pytest.approx(1.0, abs=1e-4)
    assert mine[0]["embeddings_matched"] == 2, "the number of sightings recorded for this visitor"
    assert mine[0]["camera_name"] == f"Cam {tag}"


def test_unregistered_subject_without_a_sighting_in_the_window_is_not_returned():
    tag, now = _tag(), ist_now()
    with SessionLocal() as db:
        cam = _camera(db, tag)
        unreg_id = f"u_{tag}"
        db.add(UnregisteredSubject(id=unreg_id, display_name=f"Visitor {tag}", representative_embedding=_vec((13, 1.0))))
        _detection(db, camera_id=cam, unregistered_id=unreg_id, when=now - timedelta(days=5))
        db.commit()
    window = dict(date_from=_fmt(now - timedelta(hours=6)), date_to=_fmt(now))
    assert [m for m in _search(profile_id=unreg_id, threshold=0.6, **window).json() if m["profile_id"] == unreg_id] == []
    assert [m for m in _search(profile_id=unreg_id, threshold=0.6).json() if m["profile_id"] == unreg_id], \
        "without a window the subject is still found"
