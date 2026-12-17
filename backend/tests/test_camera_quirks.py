"""A camera that keeps producing grey faces must not raise "presentation attack" alerts on monochrome alone.

Live data: 212 real people over a week met the monochrome rule, 207 of them on the staff-room camera (dim, washed-out
picture), each raising a critical alert. Cameras with normal colour keep the strict rule."""

import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir.parent))

import camera_quirks
from camera_quirks import CameraColourTracker
from config import IST
from database import SessionLocal
from liveness import crop_is_monochrome, spoof_is_corroborated, verify_server_liveness_and_image
from main import app
from models import Alert, Camera

client = TestClient(app)
HEADERS = {"X-API-Key": os.environ.get("EDGE_API_KEY", "test-edge-api-key")}

MONO = "Monochrome or low-saturation paper printout detected"
GLARE = "Specular screen/paper glare reflection detected (5.7% pixels)"
FLAT = "Flat/textureless printed medium detected (variance: 3.0)"
EDGE = "Edge liveness below threshold (0.22 < 0.45)"
MOIRE = "Screen moiré / halftone grid harmonic detected (ratio: 7.0)"


# ---- the corroboration rule with checks left out -----------------------------------------------------------------

def test_monochrome_alone_is_not_evidence_when_that_check_is_ignored():
    assert spoof_is_corroborated(MONO, True) is True                                  # as before
    assert spoof_is_corroborated(MONO, True, ignore_kinds={"monochrome"}) is False


def test_other_evidence_still_counts_when_monochrome_is_ignored():
    ignore = {"monochrome"}
    assert spoof_is_corroborated(f"{MONO}; {FLAT}; {GLARE}", True, ignore) is True   # two other kinds
    assert spoof_is_corroborated(f"{MONO}; {MOIRE}", True, ignore) is True           # screen pattern is strong alone
    assert spoof_is_corroborated(f"{MONO}; {EDGE}", True, ignore) is True            # so is the edge's own score
    assert spoof_is_corroborated(f"{MONO}; {GLARE}", True, ignore) is False          # one weak kind left
    assert spoof_is_corroborated(f"{MONO}; {FLAT}", True, ignore) is False


def test_monochrome_test_is_shared_between_the_check_and_the_learning():
    import cv2

    rng = np.random.default_rng(1)
    grey = np.clip(rng.normal(120, 25, (64, 64)), 0, 255).astype(np.uint8)
    grey_bgr = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    skin = np.zeros((64, 64, 3), np.uint8)
    skin[:] = (90, 120, 200)
    skin = np.clip(skin.astype(np.int16) + rng.integers(-8, 9, skin.shape), 0, 255).astype(np.uint8)
    for image, expected in ((grey_bgr, True), (skin, False)):
        ok, buf = cv2.imencode(".jpg", image)
        import base64

        _, _, reason, _ = verify_server_liveness_and_image(base64.b64encode(buf.tobytes()).decode(), 0.0)
        assert crop_is_monochrome(image) is expected
        assert ("Monochrome" in reason) is expected


# ---- the per-camera memory ----------------------------------------------------------------------------------------

def test_camera_with_many_grey_faces_is_marked_unreliable_only_after_enough_faces():
    t = CameraColourTracker()
    assert t.observe("a", 1.0, True) == frozenset()                       # one grey face proves nothing
    for i in range(2, 60):
        assert t.observe("a", float(i), True) == frozenset()              # all grey, but fewer than MIN_FACES faces
    state = t.snapshot("a")
    assert state["faces"] < camera_quirks.MIN_FACES and not state["unreliable"]


def test_grey_share_decides_and_clear_cameras_stay_strict():
    t = CameraColourTracker()
    # 120 faces, 2 grey (1.7%): a camera with normal colour and the odd dark face stays strict
    result = None
    for i in range(120):
        result = t.observe("clear", 1000.0 + i, monochrome=(i in (10, 90)))
    assert result == frozenset() and not t.snapshot("clear")["unreliable"]
    # 120 faces, 10 grey (8.3%): the camera's picture is the cause
    for i in range(120):
        result = t.observe("dim", 1000.0 + i, monochrome=(i % 12 == 0))
    assert result == frozenset({"monochrome"}) and t.snapshot("dim")["unreliable"]


def test_a_single_printout_burst_on_a_busy_clear_camera_does_not_switch_the_check_off():
    t = CameraColourTracker()
    for i in range(300):
        t.observe("busy", 1000.0 + i, monochrome=False)
    result = None
    for i in range(5):  # someone holds up a printout: five grey faces among 300
        result = t.observe("busy", 1300.0 + i, monochrome=True)
    assert result == frozenset(), "5 of 305 faces (1.6%) must not make monochrome untrusted"


def test_camera_recovers_when_grey_faces_become_rare():
    t = CameraColourTracker()
    for i in range(200):
        t.observe("c", 1000.0 + i, monochrome=(i % 10 == 0))
    assert t.snapshot("c")["unreliable"]
    # six hours later only normal faces: the old grey ones leave the window
    later = 1000.0 + camera_quirks.WINDOW_SECONDS + 500
    result = None
    for i in range(150):
        result = t.observe("c", later + i, monochrome=False)
    assert result == frozenset() and not t.snapshot("c")["unreliable"]


def test_history_from_the_database_is_used_once_and_survives_a_restart():
    calls = []

    def loader(camera):
        calls.append(camera)
        return [(500.0 + i, i % 8 == 0) for i in range(150)]   # 12.5% grey

    t = CameraColourTracker()
    first = t.observe("d", 1000.0, False, loader=loader)
    second = t.observe("d", 1001.0, False, loader=loader)
    assert calls == ["d"], "the history is read once per camera"
    assert first == second == frozenset({"monochrome"})


def test_failed_history_read_is_retried_later_and_meanwhile_the_check_stays_strict(monkeypatch):
    attempts = []

    def broken(camera):
        attempts.append(camera)
        raise RuntimeError("database unreachable")

    t = CameraColourTracker()
    assert t.observe("e", 1.0, True, loader=broken) == frozenset()
    assert t.observe("e", 2.0, True, loader=broken) == frozenset()
    assert attempts == ["e"], "no hammering the database on every face"
    monkeypatch.setattr(camera_quirks, "SEED_RETRY_SECONDS", 0.0)
    t.observe("e", 3.0, True, loader=broken)
    assert len(attempts) == 2


# ---- end to end through the ingest endpoint -----------------------------------------------------------------------

def _post(camera, reason, monkeypatch, identity="Unknown"):
    import routers.detections as det

    monkeypatch.setattr(det, "verify_server_liveness_and_image", lambda *a, **k: (0.28, True, reason, np.zeros((20, 20, 3), np.uint8)))
    monkeypatch.setattr(det, "_recent_colour_history", lambda camera_id: [])
    payload = {
        "camera_id": camera, "identity": identity, "confidence": 0.8, "bbox": [10, 10, 100, 100],
        "timestamp": datetime.now(IST).isoformat(), "event_id": f"evt_cq_{uuid.uuid4().hex}", "clock_source": "edge_pc",
    }
    resp = client.post("/api/detections", json=payload, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _attack_alerts(camera):
    with SessionLocal() as db:
        return [a for a in db.query(Alert).filter(Alert.camera_id == camera).all() if "Presentation Attack" in (a.reason or "")]


def _make_camera(grey_share):
    camera = f"cam_cq_{uuid.uuid4().hex[:6]}"
    with SessionLocal() as db:
        db.add(Camera(id=camera, name="Quirk Cam", status="online"))
        db.commit()
    now = time.time()
    for i in range(150):
        camera_quirks.camera_colour.observe(camera, now - 600 + i, monochrome=(i < int(150 * grey_share)))
    return camera


def test_camera_with_normal_colour_still_flags_a_monochrome_verdict(monkeypatch):
    camera = _make_camera(grey_share=0.0)
    data = _post(camera, MONO, monkeypatch)
    assert data["status"] == "flagged"
    assert len(_attack_alerts(camera)) == 1


def test_camera_that_keeps_producing_grey_faces_no_longer_alerts_on_monochrome_alone(monkeypatch):
    camera = _make_camera(grey_share=0.10)
    data = _post(camera, MONO, monkeypatch, identity="Unknown")
    assert data["status"] != "flagged"
    assert _attack_alerts(camera) == []
    with SessionLocal() as db:
        assert not any(a.severity == "critical" for a in db.query(Alert).filter(Alert.camera_id == camera).all())


def test_other_evidence_still_alerts_on_the_grey_camera(monkeypatch):
    camera = _make_camera(grey_share=0.10)
    data = _post(camera, f"{MONO}; {FLAT}; {GLARE}", monkeypatch)
    assert data["status"] == "flagged"
    assert len(_attack_alerts(camera)) == 1
    data = _post(camera, f"{MONO}; {MOIRE}", monkeypatch)
    assert data["status"] == "flagged"


def test_a_batch_on_the_grey_camera_raises_no_monochrome_alerts_either(monkeypatch):
    import routers.detections as det

    camera = _make_camera(grey_share=0.10)
    monkeypatch.setattr(det, "verify_server_liveness_and_image", lambda *a, **k: (0.28, True, MONO, np.zeros((20, 20, 3), np.uint8)))
    monkeypatch.setattr(det, "_recent_colour_history", lambda camera_id: [])
    device = f"dev_{uuid.uuid4().hex[:6]}"
    events = [{
        "camera_id": camera, "identity": "Unknown", "confidence": 0.8, "bbox": [10, 10, 100, 100],
        "timestamp": datetime.now(IST).isoformat(), "event_id": f"evt_cq_{uuid.uuid4().hex}", "device_id": device,
        "sequence_number": n, "clock_source": "edge_pc",
    } for n in range(1, 5)]
    resp = client.post("/api/detections/batch", json={"detections": events}, headers=HEADERS)
    assert resp.status_code == 200 and len(resp.json()) == 4
    assert all(r["status"] != "flagged" for r in resp.json())
    assert _attack_alerts(camera) == []
