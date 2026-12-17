
from fastapi import APIRouter, Depends
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List
from concurrent.futures import ThreadPoolExecutor
import os
import uuid
import json

import hashlib
import logging

from database import get_db, SessionLocal, engine
from models import *
from schemas import *
from config import settings, IST, ist_now
from dependencies import verify_edge_node, verify_camera_access
from state import continuity_tracker
from websocket import manager
from facial_recognition.version_bundle import ModelConfigVersionBundle
from liveness import (
    verify_server_liveness_and_image,
    compute_server_face_quality,
    spoof_is_corroborated,
    classify_spoof_kinds,
    crop_is_monochrome,
    decode_image_b64,
)
import camera_quirks
from utils import (
    resolve_detection_identity,
    is_pending_unknown_identity,
    parse_gender,
    alert_meta_for_detection,
    build_face_log_payload,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=['Detections'])



@router.post("/api/detections", response_model=DetectionResponse)
def create_detection(
    req: DetectionCreateRequest,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_edge_node)
):
    """
    Endpoint for edge node to push detection logs.

    Idempotency: If event_id is provided, uses it as an idempotency key.
    Retransmitting the same detection with the same event_id returns existing record.

    A plain (sync) function on purpose: FastAPI runs it in a worker thread. Saving one detection takes
    about 20 database round trips; as an async function those ran on the event loop and stalled every
    camera stream, page and WebSocket until the save finished.
    """
    return _save_detection(req, db, api_key)


# "Was this sequence number of this camera already stored?" is asked for every event. The table has no index on the
# sequence number, so asked bare it reads every row of the camera (about 17,000 for one busy camera, nearly ten seconds
# on the hosted database, and it is asked by several cameras at once). A real repeat of an event carries the same
# timestamp, so the question is asked only about rows near the event's own time, which the timestamp index answers in
# a couple of milliseconds. A sequence number reused far from its first use (an edge that lost its counter) is no
# longer reported as a duplicate; it is saved as the new event it is.
SEQUENCE_DUPLICATE_WINDOW = timedelta(seconds=max(1.0, float(os.environ.get("SEQUENCE_DUPLICATE_WINDOW_SECONDS", "600"))))


def _recent_colour_history(camera_id):
    """(capture time, looked monochrome) for the camera's recent live faces, so a restart does not forget its colour."""
    since = ist_now().replace(tzinfo=None) - timedelta(seconds=camera_quirks.WINDOW_SECONDS)
    with SessionLocal() as db:
        rows = db.query(Detection.timestamp, Detection.face_image).filter(
            Detection.source == DataSource.live,
            Detection.camera_id == camera_id,
            Detection.timestamp >= since,
            Detection.face_image.isnot(None),
        ).order_by(Detection.timestamp.desc()).limit(camera_quirks.MIN_FACES * 2).all()
    history = []
    for stamp, image in rows:
        crop = decode_image_b64(image)
        if crop is not None and crop.size:
            history.append((stamp.replace(tzinfo=IST).timestamp(), crop_is_monochrome(crop)))
    return history


def _naive_ist(stamp):
    """The timestamp as the database stores it: IST wall-clock time without a zone."""
    stamp = stamp.replace(tzinfo=IST) if stamp.tzinfo is None else stamp.astimezone(IST)
    return stamp.replace(tzinfo=None)


class _GroupContext:
    """What the events of one camera in one batch have in common, so it is looked up once and not once per event.

    With one of these, _save_detection does not write anything yet: it keeps the detections in the session and the rows
    that point at them aside. _finish_group then saves the lot in a single transaction (see there)."""

    def __init__(self):
        self.acks = {}
        self.cameras = {}
        self.profiles = {}
        self.stored_ids = set()        # event ids already in the database, or saved earlier in this group
        self.stored_sequences = set()  # (device, camera, sequence) of the same
        self.children = []             # provenance, alerts, audit rows: they point at a detection row
        self.pending = []              # (detection, camera, profile, sync_info, inserted) awaiting the commit
        self.answers = []              # answers of events already saved by an earlier _finish_group of this group
        self.ack_event = {}            # id(ack) -> (ack, last event id to record on it)
        self.skew_alert_cameras = set()
        self.spoof_alert_cameras = set()


def _prefetch_stored(db, group, ctx):
    """Which events of the group (and which sequence numbers near them) the database already has: two cheap queries."""
    columns = (Detection.event_id, Detection.device_id, Detection.camera_id, Detection.sequence_number)
    ids = [r.event_id for r in group if r.event_id]
    if ids:
        for row in db.query(*columns).filter(Detection.event_id.in_(ids)).all():
            ctx.stored_ids.add(row.event_id)
            if row.sequence_number is not None:
                ctx.stored_sequences.add((row.device_id, row.camera_id, row.sequence_number))
    first = group[0]
    seqs = [r.sequence_number for r in group if r.sequence_number is not None and r.device_id]
    if seqs:
        stamps = [_naive_ist(r.timestamp) for r in group]
        rows = db.query(*columns).filter(
            Detection.device_id == first.device_id,
            Detection.camera_id == first.camera_id,
            Detection.sequence_number.in_(seqs),
            Detection.timestamp >= min(stamps) - SEQUENCE_DUPLICATE_WINDOW,
            Detection.timestamp <= max(stamps) + SEQUENCE_DUPLICATE_WINDOW,
        ).all()
        for row in rows:
            ctx.stored_sequences.add((row.device_id, row.camera_id, row.sequence_number))
            if row.event_id:
                ctx.stored_ids.add(row.event_id)


def _after_commit(detection, camera, profile, sync_info, inserted, broadcast_kpis=True):
    """What follows a saved detection: group unknown faces, tell the dashboards, build the answer for the edge."""
    # Live unknown faces are grouped into "Unknown Person N" clusters straight away (in a background
    # thread). This used to happen only on the RTSP worker's separate direct DB write, which stored
    # every live detection twice.
    if (
        inserted
        and detection.profile_id is None
        and detection.embedding_vector is not None
        and detection.status == DetectionStatus.unknown
    ):
        from routers.unregistered import schedule_unregistered_clustering
        schedule_unregistered_clustering()

    face_log = build_face_log_payload(detection, camera, profile)

    # Broadcast face log directly (frontend expects detection fields at message.data).
    # broadcast_sync hands the send to the event loop; this function runs in a worker thread.
    manager.broadcast_sync("alerts", face_log)
    if broadcast_kpis:
        manager.broadcast_sync("kpis", {"refresh": True})

    resp = DetectionResponse.model_validate(detection)
    resp.sync_info = sync_info
    resp.inserted = inserted
    return resp


def _finish_group(db, ctx):
    """Save what the group has collected in one transaction; return the answers for the events saved.

    Order matters: the provenance rows and the sequence acknowledgment point at detection rows through a plain column,
    and SQLAlchemy does not order those writes, so the detections are flushed first and the rest added after them."""
    if not ctx.pending:
        return []
    db.flush()
    for row in ctx.children:
        db.add(row)
    ctx.children.clear()
    for ack, event_id in ctx.ack_event.values():
        ack.last_synced_event_id = event_id
    ctx.ack_event.clear()
    db.commit()
    pending, ctx.pending = ctx.pending, []
    answers = []
    for detection, camera, profile, sync_info, inserted in pending:
        try:
            answers.append(_after_commit(detection, camera, profile, sync_info, inserted, broadcast_kpis=False))
        except Exception as e:  # the row is saved; the edge's retry is answered "already stored"
            logger.error(f"Saved detection {detection.event_id} but could not answer it: {e}")
    manager.broadcast_sync("kpis", {"refresh": True})
    return answers


def _save_detection(req, db, api_key, ctx=None):
    """The work of create_detection. With a _GroupContext the writes are held back for _finish_group (see there)."""
    deferred = ctx is not None
    verify_camera_access(api_key, req.camera_id)

    # Every commit would otherwise mark each loaded row stale, and the next attribute read goes back to the
    # database for it: one more round trip (about 66 ms to a hosted database) each time. This function commits once.
    db.expire_on_commit = False

    # Ensure timestamp is explicitly strictly IST naive wall-clock time for TIMESTAMP WITHOUT TIME ZONE
    if req.timestamp.tzinfo is None:
        req_timestamp_ist = req.timestamp.replace(tzinfo=IST)
    else:
        req_timestamp_ist = req.timestamp.astimezone(IST)
    naive_ist_timestamp = req_timestamp_ist.replace(tzinfo=None)

    sync_info = None
    is_duplicate = False
    is_out_of_order = False
    is_gap_detected = False
    ack_to_update = None
    event_already_stored = False

    if req.device_id and req.sequence_number is not None:
        ack = ctx.acks.get((req.device_id, req.camera_id)) if deferred else None
        if ack is None:
            ack = db.query(SequenceAcknowledgment).filter(
                SequenceAcknowledgment.device_id == req.device_id,
                SequenceAcknowledgment.camera_id == req.camera_id
            ).first()

            if not ack:
                ack = SequenceAcknowledgment(
                    id=str(uuid.uuid4()),
                    device_id=req.device_id,
                    camera_id=req.camera_id,
                    last_acknowledged_sequence=0
                )
                db.add(ack)
                db.flush()
            if deferred:
                ctx.acks[(req.device_id, req.camera_id)] = ack

        if deferred:
            # Answered from what _prefetch_stored found, plus the events this group has saved so far.
            event_already_stored = bool(req.event_id) and req.event_id in ctx.stored_ids
            dup_check = event_already_stored or (req.device_id, req.camera_id, req.sequence_number) in ctx.stored_sequences
        else:
            # One light query answers both questions (this sequence number seen before? this very event stored before?)
            # and no longer pulls whole rows, thumbnails included, across the network just to test for existence.
            same_sequence = and_(
                Detection.device_id == req.device_id,
                Detection.camera_id == req.camera_id,
                Detection.sequence_number == req.sequence_number,
                Detection.timestamp >= naive_ist_timestamp - SEQUENCE_DUPLICATE_WINDOW,
                Detection.timestamp <= naive_ist_timestamp + SEQUENCE_DUPLICATE_WINDOW,
            )
            dup_rows = db.query(Detection.id, Detection.event_id).filter(
                or_(same_sequence, Detection.event_id == req.event_id) if req.event_id else same_sequence
            ).limit(2).all()
            dup_check = bool(dup_rows)
            event_already_stored = bool(req.event_id) and any(r.event_id == req.event_id for r in dup_rows)

        if dup_check:
            is_duplicate = True
        elif req.sequence_number <= ack.last_acknowledged_sequence:
            is_out_of_order = True
        elif req.sequence_number > ack.last_acknowledged_sequence + 1:
            is_gap_detected = True
            
        if not is_duplicate and req.sequence_number > ack.last_acknowledged_sequence:
            ack.last_acknowledged_sequence = req.sequence_number
            ack_to_update = ack
            
        sync_info = SequenceSyncInfo(
            device_id=req.device_id,
            camera_id=req.camera_id,
            last_acknowledged_sequence=ack.last_acknowledged_sequence,
            is_duplicate=is_duplicate,
            is_out_of_order=is_out_of_order,
            is_gap_detected=is_gap_detected
        )

    if req.event_id and not (req.device_id and req.sequence_number is not None):
        if deferred:
            event_already_stored = req.event_id in ctx.stored_ids
        else:
            event_already_stored = db.query(Detection.id).filter(Detection.event_id == req.event_id).first() is not None

    if event_already_stored:
        # A retry of an event the server already stored (the edge gave up waiting for the answer, or the answer was
        # lost). Answer from the stored row now: re-running the image checks below would cost a lot of processor time
        # for a row that cannot be inserted again, and the retries of a slow period are what make it slower.
        existing = db.query(Detection).filter(Detection.event_id == req.event_id).first()
        if existing is not None:
            logger.info(f"Detection {req.event_id} already exists (idempotent retry)")
            resp = DetectionResponse.model_validate(existing)
            resp.sync_info = sync_info
            resp.inserted = False
            return resp

    # Clock skew detection between edge node and server (R4)
    server_now = datetime.now(IST)
    clock_skew_seconds = round(abs((server_now - req_timestamp_ist).total_seconds()), 3)
    clock_source = req.clock_source or "edge_pc"
    if clock_skew_seconds > 120.0:
        logger.warning(
            f"[CLOCK SKEW WARNING] Camera {req.camera_id} reported timestamp {req_timestamp_ist.isoformat()} "
            f"skewed from server time {server_now.isoformat()} by {clock_skew_seconds:.1f}s "
            f"(drift exceeds 120s threshold; clock_source={clock_source})"
        )

    # Removed python-level memory check to prevent race condition.
    # Duplicates are now handled atomically at the database level via IntegrityError.

    camera = ctx.cameras.get(req.camera_id) if deferred else None
    if camera is None:
        camera = db.query(Camera).filter(Camera.id == req.camera_id).first()
    if not camera:
        camera = Camera(
            id=req.camera_id,
            name=req.camera_name or req.camera_id,
            zone=req.zone,
            status=CameraStatus.online
        )
        db.add(camera)
        db.commit()
        db.refresh(camera)
    else:
        updated_cam = False
        if req.camera_name and (camera.name == camera.id or not camera.name):
            camera.name = req.camera_name
            updated_cam = True
        if req.zone and not camera.zone:
            camera.zone = req.zone
            updated_cam = True
        if updated_cam:
            db.commit()
            db.refresh(camera)
    if deferred:
        ctx.cameras[req.camera_id] = camera

    profile_id = None
    profile = None
    if deferred and req.identity in ctx.profiles:
        profile, profile_id, status = ctx.profiles[req.identity]
    else:
        if deferred and ctx.pending and not is_pending_unknown_identity(req.identity):
            # Looking up a named identity may create the profile and commit. Save what the group holds first, so that
            # commit never takes the detections without the rows that belong to them.
            ctx.answers.extend(_finish_group(db, ctx))
        profile, profile_id, status = resolve_detection_identity(db, req.identity)
        if deferred:
            ctx.profiles[req.identity] = (profile, profile_id, status)

    if profile_id:
        if deferred and ctx.pending:
            db.flush()  # the lookup below must see this group's earlier detections (autoflush is off); no child rows yet
        previous = db.query(Detection).filter(
            Detection.profile_id == profile_id,
            Detection.timestamp < req_timestamp_ist,
        ).order_by(Detection.timestamp.desc()).first()
        if previous and previous.camera_id and previous.camera_id != req.camera_id:
            previous_timestamp = previous.timestamp
            if previous_timestamp.tzinfo is None and req_timestamp_ist.tzinfo is not None:
                previous_timestamp = previous_timestamp.replace(tzinfo=req_timestamp_ist.tzinfo)
            elif previous_timestamp.tzinfo is not None and req_timestamp_ist.tzinfo is None:
                previous_timestamp = previous_timestamp.replace(tzinfo=None)
            travel_seconds = (req_timestamp_ist - previous_timestamp).total_seconds()
            
            sim = float(req.confidence)
            if previous.embedding_vector is not None and req.embedding:
                try:
                    import numpy as np
                    v_prev = np.array(previous.embedding_vector, dtype=np.float32).flatten()
                    v_curr = np.array(req.embedding, dtype=np.float32).flatten()
                    norm_prev = np.linalg.norm(v_prev)
                    norm_curr = np.linalg.norm(v_curr)
                    if norm_prev >= 1e-6 and norm_curr >= 1e-6:
                        sim = float(np.dot(v_prev, v_curr) / (norm_prev * norm_curr))
                except Exception:
                    sim = float(req.confidence)

            # Cross-Camera continuity evaluation with topology and temporal constraints
            classification, reasoning = continuity_tracker.evaluate_transition(
                from_camera_id=previous.camera_id,
                to_camera_id=req.camera_id,
                elapsed_seconds=max(0.001, travel_seconds),
                embedding_similarity=sim,
            )
            
            db.add(CameraTransition(
                id=str(uuid.uuid4()),
                profile_id=profile_id,
                from_camera_id=previous.camera_id,
                to_camera_id=req.camera_id,
                detected_at=req_timestamp_ist,
                travel_seconds=travel_seconds,
                confidence=req.confidence,
                transition_type=classification.value,
                similarity=sim,
                temporal_score=reasoning.temporal_score,
                reasoning_metadata=json.dumps(reasoning.to_dict()),
            ))

    if profile is not None:
        profile.last_seen = req_timestamp_ist

    # Phase 9 R11: Multi-domain Server-Side Anti-Spoofing & Liveness Verification
    face_img_data = req.thumbnail or req.face_image
    edge_liveness = float(getattr(req, 'liveness_score', 0.0) or 0.0)
    final_liveness, is_spoof, spoof_reason, bgr_decoded = verify_server_liveness_and_image(
        face_img_data, edge_liveness
    )

    # A lone weak heuristic (e.g. low saturation or glare in a bright room) is recorded in liveness_score but does not
    # flag the detection or raise an alert; only corroborated evidence does (see liveness.spoof_is_corroborated).
    # On a camera whose ordinary faces often come out grey, "monochrome" is no evidence of a printout (camera_quirks).
    untrusted_checks = camera_quirks.camera_colour.observe(
        req.camera_id,
        req_timestamp_ist.timestamp(),
        "monochrome" in classify_spoof_kinds(spoof_reason),
        loader=_recent_colour_history,
    ) if bgr_decoded is not None else frozenset()
    spoof_corroborated = spoof_is_corroborated(spoof_reason, is_spoof, untrusted_checks)

    # Status update: if a presentation attack is corroborated, flag detection
    if spoof_corroborated:
        status = DetectionStatus.flagged

    # Quality score resolution (Phase 9 R3): use provided, compute from image, or fallback to confidence
    resolved_quality = getattr(req, 'quality_score', None)
    if resolved_quality is None:
        if bgr_decoded is not None:
            resolved_quality = compute_server_face_quality(bgr_decoded, req.confidence)
        else:
            resolved_quality = round(float(req.confidence or 50.0), 1)

    detection = Detection(
        id=str(uuid.uuid4()),
        event_id=req.event_id,  # Required Idempotency key
        embedding_vector=req.embedding,
        device_id=req.device_id,
        sequence_number=req.sequence_number,
        camera_id=req.camera_id,
        profile_id=profile_id,
        timestamp=naive_ist_timestamp,
        status=status,
        confidence=req.confidence,
        bbox=f"[{int(req.bbox[0])}, {int(req.bbox[1])}, {int(req.bbox[2])}, {int(req.bbox[3])}]",
        face_image=face_img_data,
        liveness_score=final_liveness,
        quality_score=resolved_quality,
        age=req.age,
        gender=parse_gender(req.gender),
        wearing_mask=bool(getattr(req, 'wearing_mask', False)),
        wearing_glasses=bool(getattr(req, 'wearing_glasses', False)),
        # PPE: keep None ("not evaluated") as None; bool(None) would record "missing" / "violation".
        wearing_helmet=req.wearing_helmet,
        wearing_vest=req.wearing_vest,
        ppe_compliant=req.ppe_compliant,
        safety_equipment=json.dumps(req.safety_equipment) if req.safety_equipment else None,
        priority=req.priority.value if hasattr(req.priority, 'value') else req.priority,
        config_version=req.camera_config_version or req.config_version or 1,
        detection_model_version=req.detection_model_version or "scrfd_500m_bnkps_v1",
        embedding_model_version=req.embedding_model_version or "w600k_mbf_v1",
        gallery_version=req.gallery_version or 1,
        threshold_version=req.threshold_version or 1,
        camera_config_version=req.camera_config_version or req.config_version or 1,
        algorithm_version=req.algorithm_version or "temporal_fusion_v2",
        version_bundle_hash=req.version_bundle_hash or ModelConfigVersionBundle(
            detection_model_version=req.detection_model_version or "scrfd_500m_bnkps_v1",
            embedding_model_version=req.embedding_model_version or "w600k_mbf_v1",
            gallery_version=req.gallery_version or 1,
            threshold_version=req.threshold_version or 1,
            camera_config_version=req.camera_config_version or req.config_version or 1,
            algorithm_version=req.algorithm_version or "temporal_fusion_v2",
        ).bundle_hash,
    )
    
    from sqlalchemy.exc import IntegrityError
    # Rows that point at the detection (provenance, alerts, audit): saved with it, or held back until _finish_group
    # has flushed the detections.
    add_child = ctx.children.append if deferred else db.add
    try:
        db.add(detection)
        if deferred:
            if ack_to_update is not None:
                ctx.ack_event[id(ack_to_update)] = (ack_to_update, req.event_id)  # recorded by _finish_group
        else:
            db.flush()  # raises IntegrityError here when another request stored the same event_id first
            if ack_to_update is not None:
                # After the flush, never before: this column is a foreign key to the detection row, which must exist
                # first. (Setting it earlier made the database refuse the UPDATE: SQLAlchemy does not order a plain
                # column that points at another table.)
                ack_to_update.last_synced_event_id = req.event_id
        inserted = True

        # Store Provenance Lineage Record
        if req.provenance:
            prov_dict = req.provenance if isinstance(req.provenance, dict) else (
                req.provenance.model_dump() if hasattr(req.provenance, 'model_dump') else req.provenance.dict()
            )
        else:
            prov_dict = {}

        frame_ref = prov_dict.get("frame_reference", f"frm_{req.camera_id}_{int(req_timestamp_ist.timestamp()*1000)}")
        track_id = prov_dict.get("track_id")
        obs_refs = json.dumps(prov_dict.get("observation_references", [f"obs_{frame_ref}_01"]))
        cand_matches = json.dumps(prov_dict.get("candidate_matches", [{"identity": req.identity or "Unknown", "score": req.confidence, "rank": 1}]))
        emb_fp = prov_dict.get("embedding_fingerprint", hashlib.sha256(f"emb_{req.event_id}".encode()).hexdigest())
        dec_tier = prov_dict.get("decision_tier", "LOCAL_HIGH_CONFIDENCE")
        chain_hash = prov_dict.get("provenance_chain_hash", hashlib.sha256(f"chain_{req.event_id}".encode()).hexdigest())

        prov_record = EventProvenance(
            id=str(uuid.uuid4()),
            event_id=req.event_id,
            camera_id=req.camera_id,
            frame_reference=frame_ref,
            track_id=track_id,
            observation_references=obs_refs,
            detection_model_version=req.detection_model_version or "scrfd_500m_bnkps_v1",
            embedding_model_version=req.embedding_model_version or "w600k_mbf_v1",
            embedding_fingerprint=emb_fp,
            candidate_matches=cand_matches,
            decision_tier=dec_tier,
            selected_identity=req.identity or "Unknown",
            confidence=req.confidence,
            decision_timestamp=naive_ist_timestamp,
            sync_event_id=prov_dict.get("sync_event_id", f"sync_{req.event_id}"),
            provenance_chain_hash=chain_hash,
            clock_source=clock_source,
            clock_skew_seconds=clock_skew_seconds,
        )
        add_child(prov_record)
    except IntegrityError:
        db.rollback()
        # The event_id already exists. This handles concurrent duplicate submissions safely.
        existing = db.query(Detection).filter(Detection.event_id == req.event_id).first()
        if existing:
            logger.info(f"Detection {req.event_id} already exists (idempotent retry)")
            resp = DetectionResponse.model_validate(existing)
            resp.sync_info = sync_info
            resp.inserted = False
            return resp
        raise
    except Exception as e:
        logger.exception(f"Error saving detection {req.event_id}: {e}")
        raise

    # 1. Standard role-based alert evaluation (skip if a corroborated presentation attack is detected)
    if not spoof_corroborated:
        should_alert, severity, reason = alert_meta_for_detection(status, profile, req.identity)
        if should_alert and severity and reason:
            alert = Alert(
                id=str(uuid.uuid4()),
                detection_id=detection.id,
                camera_id=req.camera_id,
                profile_id=profile_id,
                timestamp=req_timestamp_ist,
                severity=severity,
                reason=reason,
                acknowledged=False,
            )
            add_child(alert)

    # 2. Anti-Spoofing / Presentation Attack Alert & Audit Guard (Phase 9 R11)
    if spoof_corroborated:
        # One critical alert per camera per minute; every flagged detection and audit row is still kept.
        if deferred and req.camera_id in ctx.spoof_alert_cameras:
            recent_spoof_alert = True  # this group already raised one for the camera
        else:
            recent_spoof_alert = db.query(Alert.id).filter(
                Alert.camera_id == req.camera_id,
                Alert.reason.ilike("Suspected Presentation Attack%"),
                Alert.timestamp >= ist_now() - timedelta(seconds=60),
            ).first()
        if recent_spoof_alert is None:
            if deferred:
                ctx.spoof_alert_cameras.add(req.camera_id)
            spoof_alert = Alert(
                id=str(uuid.uuid4()),
                detection_id=detection.id,
                camera_id=req.camera_id,
                profile_id=profile_id,
                timestamp=req_timestamp_ist,
                severity="critical",
                reason=f"Suspected Presentation Attack on camera '{req.camera_id}': {spoof_reason} (Liveness: {final_liveness:.2f})",
                acknowledged=False,
            )
            add_child(spoof_alert)

        # Record Security Audit Log warning for SOC / Forensic Review
        audit_entry = AuditLog(
            id=str(uuid.uuid4()),
            timestamp=req_timestamp_ist,
            user_id=None,
            username=f"edge_node:{req.device_id or req.camera_id}",
            role="system",
            action="security.spoof_suspected",
            resource_type="detection",
            resource_id=detection.id,
            client_ip=None,
            details=json.dumps({
                "event_id": req.event_id,
                "camera_id": req.camera_id,
                "edge_liveness": edge_liveness,
                "server_liveness": final_liveness,
                "reason": spoof_reason,
                "status": "flagged",
            }),
        )
        add_child(audit_entry)
    elif not is_spoof and 0.0 < (detection.liveness_score or 0.0) < settings.liveness_alert_threshold:
        live_val = detection.liveness_score or 0.0
        spoof_alert = Alert(
            id=str(uuid.uuid4()),
            detection_id=detection.id,
            camera_id=req.camera_id,
            profile_id=profile_id,
            timestamp=naive_ist_timestamp,
            severity="critical",
            reason=f"Suspected Presentation Attack / Fake Clone on camera '{req.camera_id}' (Liveness: {live_val:.2f} < {settings.liveness_alert_threshold:.2f})",
            acknowledged=False,
        )
        add_child(spoof_alert)

    # 3. Stream Freshness & Anti-Replay Alert Guard (skip idempotent outbox retries; debounce per camera)
    time_diff_seconds = (datetime.now(IST) - req_timestamp_ist).total_seconds()
    is_historical_sync = bool(req.device_id and req.sequence_number is not None and (is_out_of_order or is_duplicate))
    if inserted and time_diff_seconds > settings.max_stream_latency_seconds and not is_historical_sync:
        cooldown_cutoff = ist_now() - timedelta(seconds=300)
        if deferred and req.camera_id in ctx.skew_alert_cameras:
            recent_skew = True  # this group already raised one for the camera
        else:
            recent_skew = db.query(Alert.id).filter(
                Alert.camera_id == req.camera_id,
                Alert.reason.ilike("Stream Timestamp Skew%"),
                Alert.timestamp >= cooldown_cutoff,
            ).first()
        if recent_skew is None:
            if deferred:
                ctx.skew_alert_cameras.add(req.camera_id)
            replay_alert = Alert(
                id=str(uuid.uuid4()),
                detection_id=detection.id,
                camera_id=req.camera_id,
                profile_id=profile_id,
                timestamp=ist_now(),
                severity="warning",
                reason=f"Stream Timestamp Skew / Suspected Replay on camera '{req.camera_id}': timestamp is {int(time_diff_seconds)}s in the past",
                acknowledged=False,
            )
            add_child(replay_alert)

    # PPE violation alert (only when a PPE rule applied and an item was positively missing; with cooldown)
    if inserted and detection.ppe_compliant is False:
        from ppe_alerts import build_ppe_violation_alert
        ppe_alert = build_ppe_violation_alert(detection, req.camera_id, detection.source)
        if ppe_alert is not None:
            add_child(ppe_alert)

    if deferred:
        # Held back: _finish_group saves the whole group in one transaction. Remember that this event is now taken.
        if req.event_id:
            ctx.stored_ids.add(req.event_id)
        if req.device_id and req.sequence_number is not None:
            ctx.stored_sequences.add((req.device_id, req.camera_id, req.sequence_number))
        ctx.pending.append((detection, camera, profile, sync_info, inserted))
        return None

    # One commit for the detection, its provenance record and every alert: this used to be up to five commits, each
    # followed by a re-read of the rows, and about 20 round trips to the database in total for a single detection.
    db.commit()
    return _after_commit(detection, camera, profile, sync_info, inserted)





# Saving one detection costs several round trips to the database, and a hosted database is tens of milliseconds
# away, so a batch saved one event after another takes seconds. Cameras are independent of each other, so a batch is
# split by camera and the cameras are saved side by side, each on a database session of its own. Events of one camera
# stay in order (their sequence numbers must be acknowledged in order). Set INGEST_BATCH_WORKERS=1 to go back to
# strictly one at a time.
_INGEST_WORKERS = max(1, min(16, int(os.environ.get("INGEST_BATCH_WORKERS", "8"))))
_INGEST_POOL = ThreadPoolExecutor(max_workers=_INGEST_WORKERS, thread_name_prefix="ingest-batch")


def _save_events_one_by_one(session, group, edge_id):
    """The careful way: every event is its own transaction, and a failed event is skipped without poisoning the rest."""
    saved = []
    for req in group:
        try:
            saved.append(_save_detection(req, session, edge_id))
        except Exception as e:
            logger.error(f"Failed to process event in batch {req.event_id}: {e}")
            try:
                session.rollback()  # a failed statement leaves the transaction unusable for the next event
            except Exception:
                pass
    return saved


def _ingest_camera_group(group, edge_id):
    """Save one camera's events in order, all in one transaction on one database connection.

    A hosted database is tens of milliseconds away and every statement waits for its answer, so what counts is the
    number of round trips. One transaction per event cost about twelve of them each; the group as a whole needs about
    ten, however many events it holds. If anything in the group fails, nothing of it is kept and the events are saved
    again one by one (the careful way), so one bad event still cannot take the others down with it."""
    with engine.connect() as conn:
        with SessionLocal(bind=conn) as session:
            session.expire_on_commit = False
            ctx = _GroupContext()
            try:
                _prefetch_stored(session, group, ctx)
                saved = []
                for req in group:
                    early = _save_detection(req, session, edge_id, ctx)
                    if early is not None:
                        saved.append(early)  # answered without saving: this event was already stored
                saved.extend(ctx.answers)
                ctx.answers = []
                saved.extend(_finish_group(session, ctx))
                return saved
            except Exception as e:
                logger.warning(f"Saving {len(group)} events of one camera together failed ({e}); saving them one by one")
                try:
                    session.rollback()
                except Exception:
                    pass
            return _save_events_one_by_one(session, group, edge_id)


@router.post("/api/detections/batch", response_model=List[DetectionResponse])
def create_detections_batch(
    reqs: DetectionBatchRequest,
    edge_id: str = Depends(verify_edge_node)
):
    """
    Ingest a batch of detections (in a worker thread, like create_detection).

    The answer lists the events that were saved; the edge retries any event that is missing from it.
    """
    groups = {}
    for req in reqs.detections:
        groups.setdefault((req.device_id, req.camera_id), []).append(req)

    if len(groups) <= 1 or _INGEST_WORKERS == 1:
        responses = []
        for group in groups.values():
            responses.extend(_ingest_camera_group(group, edge_id))
        return responses

    futures = [_INGEST_POOL.submit(_ingest_camera_group, group, edge_id) for group in groups.values()]
    responses = []
    for fut in futures:
        responses.extend(fut.result())
    return responses





@router.post("/api/detections/reconcile", response_model=SyncReconciliationResponse)
def reconcile_sync(
    req: SyncReconciliationRequest,
    db: Session = Depends(get_db),
    edge_id: str = Depends(verify_edge_node)
):
    """
    Reconcile edge sync state with the cloud.
    Finds exact missing sequence ranges.
    """
    reconciled_cameras = []
    
    for cam_meta in req.cameras:
        # Check if backend has SequenceAcknowledgment
        ack = db.query(SequenceAcknowledgment).filter(
            SequenceAcknowledgment.device_id == req.device_id,
            SequenceAcknowledgment.camera_id == cam_meta.camera_id
        ).first()
        
        last_ack = ack.last_acknowledged_sequence if ack else 0
        
        # Determine the start of the window we need to check
        # We start from the earliest known 'completed' state, or 1
        edge_completed = cam_meta.last_completed_sequence or 0
        start_search = min(last_ack, edge_completed)
        if start_search == 0:
            start_search = 1
            
        end_search = cam_meta.highest_local_sequence
        
        if end_search < start_search:
            reconciled_cameras.append(CameraSyncRanges(camera_id=cam_meta.camera_id, missing_ranges=[]))
            continue
            
        # Get present sequences in the range
        present_seqs = db.query(Detection.sequence_number).filter(
            Detection.device_id == req.device_id,
            Detection.camera_id == cam_meta.camera_id,
            Detection.sequence_number >= start_search,
            Detection.sequence_number <= end_search
        ).order_by(Detection.sequence_number.asc()).all()
        
        present_set = {seq[0] for seq in present_seqs if seq[0] is not None}
        
        # Find missing ranges
        missing_ranges = []
        current_range_start = None
        
        for seq in range(start_search, end_search + 1):
            if seq not in present_set:
                if current_range_start is None:
                    current_range_start = seq
            else:
                if current_range_start is not None:
                    missing_ranges.append((current_range_start, seq - 1))
                    current_range_start = None
                    
        if current_range_start is not None:
            missing_ranges.append((current_range_start, end_search))
            
        reconciled_cameras.append(CameraSyncRanges(
            camera_id=cam_meta.camera_id,
            missing_ranges=missing_ranges
        ))
        
    return SyncReconciliationResponse(reconciled_cameras=reconciled_cameras)



