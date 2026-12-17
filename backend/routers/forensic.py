
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile, Form
from sqlalchemy.orm import Session
from sqlalchemy import func, select
from datetime import datetime, timedelta
import json
import logging
import hashlib
import numpy as np

from database import get_db
from models import *
from schemas import *
from config import IST, to_ist
from dependencies import verify_edge_node
from state import ai_models
from utils import snapshot_tone_for, parse_gender, extract_face_embedding

logger = logging.getLogger(__name__)
router = APIRouter(tags=['Forensic'])



# ==================== Recognition Provenance Endpoints ====================

@router.get("/api/detections/{event_id}/provenance", response_model=ProvenanceResponse)
def get_detection_provenance(
    event_id: str,
    db: Session = Depends(get_db),
):
    """
    Retrieve full 7-stage recognition lineage graph and audit provenance for an event.
    (Camera -> Frame -> Track -> Embedding Fingerprint -> Candidates -> Decision -> Cloud Sync)
    """
    det = None
    prov = db.query(EventProvenance).filter(EventProvenance.event_id == event_id).first()
    if not prov:
        # The dashboard may provide either the detection UUID or event_id.
        det = db.query(Detection).filter(Detection.event_id == event_id).first()
        if not det:
            det = db.query(Detection).filter(Detection.id == event_id).first()
        if det:
            prov = db.query(EventProvenance).filter(EventProvenance.event_id == det.event_id).first()

    if not prov:
        # Check if detection exists to synthesize default provenance if legacy
        if not det:
            det = db.query(Detection).filter(Detection.event_id == event_id).first()
        if not det:
            raise HTTPException(status_code=404, detail="Recognition event provenance not found")
        
        # Synthesize fallback provenance
        resolved_identity = (det.profile.name if det.profile else "Unknown")
        frame_ref = f"frm_{det.camera_id}_{int(det.timestamp.timestamp()*1000)}"
        emb_fp = hashlib.sha256(f"emb_{det.event_id}".encode()).hexdigest()
        candidates = [{"identity": resolved_identity, "score": det.confidence or 0.0, "rank": 1}]
        obs_refs = [f"obs_{frame_ref}_01"]
        chain_hash = hashlib.sha256(f"chain_{det.event_id}".encode()).hexdigest()
        
        stages = [
            ProvenanceStageResponse(
                stage_name="1. Camera Ingestion",
                stage_id=f"cam_{det.camera_id}",
                timestamp=det.timestamp.timestamp(),
                metadata={
                    "camera_id": det.camera_id,
                    "clock_source": "edge_pc",
                    "clock_skew_seconds": 0.0,
                }
            ),
            ProvenanceStageResponse(stage_name="2. Frame Acquisition", stage_id=frame_ref, timestamp=det.timestamp.timestamp(), metadata={"frame_reference": frame_ref}),
            ProvenanceStageResponse(stage_name="3. Face Tracking", stage_id="track_untracked", timestamp=det.timestamp.timestamp(), metadata={"track_id": None}),
            ProvenanceStageResponse(stage_name="4. Embedding Extraction", stage_id=f"emb_{emb_fp[:12]}", timestamp=det.timestamp.timestamp(), metadata={"embedding_fingerprint": emb_fp}),
            ProvenanceStageResponse(stage_name="5. Candidate Evaluation", stage_id=f"eval_{det.event_id}", timestamp=det.timestamp.timestamp(), metadata={"candidates": candidates}),
            ProvenanceStageResponse(stage_name="6. Recognition Decision", stage_id=f"dec_{det.event_id}", timestamp=det.timestamp.timestamp(), metadata={"selected_identity": resolved_identity, "confidence": det.confidence}),
            ProvenanceStageResponse(stage_name="7. Cloud Synchronization", stage_id=f"sync_{det.event_id}", timestamp=det.timestamp.timestamp(), metadata={"cloud_detection_id": det.id}),
        ]
        
        return ProvenanceResponse(
            event_id=det.event_id,
            detection_id=det.id,
            camera_id=det.camera_id,
            camera_config_version=det.camera_config_version or det.config_version or 1,
            frame_reference=frame_ref,
            track_id=None,
            observation_references=obs_refs,
            detection_model_version=det.detection_model_version or "scrfd_500m_bnkps_v1",
            embedding_model_version=det.embedding_model_version or "w600k_mbf_v1",
            embedding_fingerprint=emb_fp,
            candidate_matches=[ProvenanceCandidateResponse(**c) for c in candidates],
            decision_tier="LOCAL_HIGH_CONFIDENCE",
            selected_identity=resolved_identity,
            confidence=det.confidence or 0.0,
            decision_timestamp=det.timestamp,
            sync_event_id=f"sync_{det.event_id}",
            cloud_record_id=det.id,
            provenance_chain_hash=chain_hash,
            clock_source="edge_pc",
            clock_skew_seconds=0.0,
            stages=stages,
        )

    # Parse stored JSON fields
    obs_list = json.loads(prov.observation_references) if prov.observation_references else []
    cand_list = json.loads(prov.candidate_matches) if prov.candidate_matches else []
    det = db.query(Detection).filter(Detection.event_id == prov.event_id).first()
    
    clock_src = getattr(prov, "clock_source", None) or "edge_pc"
    clock_skew = float(getattr(prov, "clock_skew_seconds", 0.0) or 0.0)

    stages = [
        ProvenanceStageResponse(
            stage_name="1. Camera Ingestion",
            stage_id=f"cam_{prov.camera_id}",
            timestamp=prov.decision_timestamp.timestamp(),
            metadata={
                "camera_id": prov.camera_id,
                "clock_source": clock_src,
                "clock_skew_seconds": clock_skew,
            }
        ),
        ProvenanceStageResponse(stage_name="2. Frame Acquisition", stage_id=prov.frame_reference, timestamp=prov.decision_timestamp.timestamp(), metadata={"frame_reference": prov.frame_reference, "obs_count": len(obs_list)}),
        ProvenanceStageResponse(stage_name="3. Face Tracking", stage_id=prov.track_id or "untracked", timestamp=prov.decision_timestamp.timestamp(), metadata={"track_id": prov.track_id, "observations": obs_list}),
        ProvenanceStageResponse(stage_name="4. Embedding Extraction", stage_id=f"emb_{prov.embedding_fingerprint[:12]}", timestamp=prov.decision_timestamp.timestamp(), metadata={"embedding_fingerprint": prov.embedding_fingerprint, "model": prov.embedding_model_version}),
        ProvenanceStageResponse(stage_name="5. Candidate Evaluation", stage_id=f"eval_{prov.event_id}", timestamp=prov.decision_timestamp.timestamp(), metadata={"candidates": cand_list}),
        ProvenanceStageResponse(stage_name="6. Recognition Decision", stage_id=f"dec_{prov.event_id}", timestamp=prov.decision_timestamp.timestamp(), metadata={"selected_identity": prov.selected_identity, "confidence": prov.confidence, "tier": prov.decision_tier}),
        ProvenanceStageResponse(stage_name="7. Cloud Synchronization", stage_id=prov.sync_event_id or f"sync_{prov.event_id}", timestamp=prov.decision_timestamp.timestamp(), metadata={"chain_hash": prov.provenance_chain_hash}),
    ]

    return ProvenanceResponse(
        event_id=prov.event_id,
        detection_id=det.id if det else None,
        camera_id=prov.camera_id,
        camera_config_version=(det.camera_config_version or det.config_version or 1) if det else 1,
        frame_reference=prov.frame_reference,
        track_id=prov.track_id,
        observation_references=obs_list,
        detection_model_version=prov.detection_model_version,
        embedding_model_version=prov.embedding_model_version,
        embedding_fingerprint=prov.embedding_fingerprint,
        candidate_matches=[ProvenanceCandidateResponse(**c) for c in cand_list],
        decision_tier=prov.decision_tier,
        selected_identity=prov.selected_identity,
        confidence=prov.confidence,
        decision_timestamp=prov.decision_timestamp,
        sync_event_id=prov.sync_event_id,
        cloud_record_id=det.id if det else None,
        provenance_chain_hash=prov.provenance_chain_hash,
        clock_source=clock_src,
        clock_skew_seconds=clock_skew,
        stages=stages,
    )





@router.post("/api/provenance/retention", response_model=ProvenanceRetentionResponse)
def enforce_provenance_retention(
    req: ProvenanceRetentionRequest,
    db: Session = Depends(get_db),
):
    """
    Enforce data retention policy on intermediate provenance records.
    Purges historical processing lineage older than max_retention_days while retaining the detection.
    """
    cutoff = datetime.now(IST) - timedelta(days=req.max_retention_days)
    
    # Count & delete expired records
    expired_records = db.query(EventProvenance).filter(EventProvenance.created_at < cutoff).all()
    count = len(expired_records)
    for r in expired_records:
        db.delete(r)
    db.commit()
    
    remaining_count = db.query(EventProvenance).count()
    return ProvenanceRetentionResponse(
        purged_records_count=count,
        retained_records_count=remaining_count,
        cutoff_timestamp=cutoff,
    )





@router.post("/api/internal/forensic/search-vector", response_model=list[ForensicMatchResponse])
def run_forensic_vector_search(
    req: ForensicVectorSearchRequest,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_edge_node)
):
    """Run forensic search from a probe embedding generated by an edge node."""
    return run_forensic_vector_query(
        db=db,
        target_embedding=[float(v) for v in req.embedding],
        threshold=req.threshold,
        date_from=req.date_from,
        date_to=req.date_to,
        camera_ids=req.camera_ids,
        gender=req.gender,
        age_min=req.age_min,
        age_max=req.age_max,
        wearing_mask=req.wearing_mask,
        wearing_glasses=req.wearing_glasses,
    )





@router.post("/api/forensic/search", response_model=list[ForensicMatchResponse])
async def run_forensic_search(
    image: UploadFile = File(None),
    profile_id: Optional[str] = Form(None),
    threshold: float = Form(0.60),
    date_from: Optional[datetime] = Form(None),
    date_to: Optional[datetime] = Form(None),
    camera_ids: Optional[str] = Form(None),
    gender: Optional[str] = Form(None),
    age_min: Optional[int] = Form(None),
    age_max: Optional[int] = Form(None),
    wearing_mask: Optional[bool] = Form(None),
    wearing_glasses: Optional[bool] = Form(None),
    db: Session = Depends(get_db)
):
    """Run forensic search using pgvector."""
    if not image and not profile_id:
        raise HTTPException(status_code=400, detail="Upload a probe image or select a known vector to run forensic search.")

    target_embedding = None
    if image:
        if not ai_models.get("detector"):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Forensic image search is not enabled on this backend. "
                    "Run the backend locally, or set ENABLE_FORENSIC_SEARCH=true "
                    "on Render and redeploy."
                ),
            )
        target_embedding_raw = await extract_face_embedding(image)
        if target_embedding_raw is None:
            raise HTTPException(
                status_code=422,
                detail="No face embedding could be extracted from the uploaded image.",
            )
        target_embedding = target_embedding_raw.tolist()
    else:
        # Load embedding from known profile, unregistered subject, or detection vector
        profile = db.query(Profile).filter(
            (Profile.id == profile_id) | (func.lower(Profile.name) == func.lower(profile_id))
        ).first()
        target_embedding = profile_probe_vector(profile) if profile else None
        if target_embedding is None:
            unreg = db.query(UnregisteredSubject).filter(
                (UnregisteredSubject.id == profile_id) | (UnregisteredSubject.display_name == profile_id)
            ).first()
            if unreg and unreg.representative_embedding is not None:
                target_embedding = unreg.representative_embedding
            else:
                det = db.query(Detection).filter(
                    (Detection.id == profile_id) | (Detection.event_id == profile_id)
                ).first()
                if det and det.embedding_vector is not None:
                    target_embedding = det.embedding_vector
                else:
                    raise HTTPException(status_code=404, detail="Selected vector not found or has no embedding.")

    return run_forensic_vector_query(
        db=db,
        target_embedding=list(target_embedding),
        threshold=threshold,
        date_from=date_from,
        date_to=date_to,
        camera_ids=[
            camera_id.strip()
            for camera_id in (camera_ids or "").split(",")
            if camera_id.strip()
        ],
        gender=gender,
        age_min=age_min,
        age_max=age_max,
        wearing_mask=wearing_mask,
        wearing_glasses=wearing_glasses,
    )


def profile_probe_vector(profile) -> Optional[List[float]]:
    """One representative 512-D probe for an enrolled profile: the normalised mean of its stored vectors.

    This used to be `profile.embeddings[0]`, which has no defined order, so the same search could probe with a good
    photo one time and a poor or group-average vector the next.
    """
    total = None
    used = 0
    for emb in (profile.embeddings or []):
        raw = emb.vector
        if raw is None:
            continue
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                continue
        vec = np.asarray(raw, dtype=np.float32).flatten()
        if vec.size != 512:
            continue
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            continue
        vec = vec / norm
        total = vec if total is None else total + vec
        used += 1
    if total is None or used == 0:
        return None
    mean_norm = float(np.linalg.norm(total))
    if mean_norm < 1e-6:
        return None
    return (total / mean_norm).astype(np.float32).tolist()


def run_forensic_vector_query(
    db: Session,
    target_embedding: List[float],
    threshold: float = 0.60,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    camera_ids: Optional[List[str]] = None,
    gender: Optional[str] = None,
    age_min: Optional[int] = None,
    age_max: Optional[int] = None,
    wearing_mask: Optional[bool] = None,
    wearing_glasses: Optional[bool] = None,
) -> list[ForensicMatchResponse]:
    """Search enrolled gallery embeddings and annotate matches from detection history."""
    if len(target_embedding) != 512:
        raise HTTPException(status_code=422, detail="Probe embedding must contain 512 values.")

    max_distance = 1.0 - threshold
    camera_filter = [camera_id.strip() for camera_id in (camera_ids or []) if camera_id.strip()]

    detection_filters = []
    if date_from is not None:
        norm_from = to_ist(date_from).replace(tzinfo=None) if hasattr(date_from, "tzinfo") else date_from
        detection_filters.append(Detection.timestamp >= norm_from)
    if date_to is not None:
        norm_to = to_ist(date_to).replace(tzinfo=None) if hasattr(date_to, "tzinfo") else date_to
        detection_filters.append(Detection.timestamp <= norm_to)
    if camera_filter:
        detection_filters.append(Detection.camera_id.in_(camera_filter))
    if gender and gender.lower() != "all":
        detection_filters.append(Detection.gender == parse_gender(gender))
    if age_min is not None:
        detection_filters.append(Detection.age >= age_min)
    if age_max is not None:
        detection_filters.append(Detection.age <= age_max)
    if wearing_mask is not None:
        detection_filters.append(Detection.wearing_mask.is_(wearing_mask))
    if wearing_glasses is not None:
        detection_filters.append(Detection.wearing_glasses.is_(wearing_glasses))

    is_pgvector = hasattr(Embedding.vector, 'cosine_distance') and getattr(db.bind, 'dialect', None) and db.bind.dialect.name == "postgresql"
    if is_pgvector:
        distance_expr = Embedding.vector.cosine_distance(target_embedding)
        # One row per profile with its closest embedding. Without the grouping a profile with many close embeddings
        # (193 for one staff member) fills the 25-row limit and every other matching profile is cut off.
        query = db.query(
            Profile,
            func.min(distance_expr).label("distance")
        ).join(Embedding, Profile.id == Embedding.profile_id).filter(
            distance_expr <= max_distance
        ).group_by(Profile.id)

        if detection_filters:
            matching_profile_ids = select(Detection.profile_id).filter(
                Detection.profile_id.isnot(None),
                *detection_filters,
            ).distinct()
            query = query.filter(Profile.id.in_(matching_profile_ids))

        results = query.order_by("distance").limit(25).all()
    else:
        # Resilient in-memory vector cosine distance for SQLite / non-pgvector environments
        candidate_profiles = db.query(Profile).join(Embedding, Profile.id == Embedding.profile_id)
        if detection_filters:
            matching_profile_ids = select(Detection.profile_id).filter(
                Detection.profile_id.isnot(None),
                *detection_filters,
            ).distinct()
            candidate_profiles = candidate_profiles.filter(Profile.id.in_(matching_profile_ids))
        all_profiles = candidate_profiles.all()
        target_vec = np.asarray(target_embedding, dtype=np.float32).flatten()
        target_norm = float(np.linalg.norm(target_vec) + 1e-10)

        scored = []
        for p in all_profiles:
            best_dist = 2.0
            for emb in p.embeddings:
                raw_v = emb.vector
                if raw_v is None:
                    continue
                if isinstance(raw_v, str):
                    try:
                        raw_v = json.loads(raw_v)
                    except Exception:
                        continue
                v = np.asarray(raw_v, dtype=np.float32).flatten()
                if v.size != 512:
                    continue
                v_norm = float(np.linalg.norm(v) + 1e-10)
                sim = float(np.dot(target_vec, v) / (target_norm * v_norm))
                dist = 1.0 - sim
                if dist < best_dist:
                    best_dist = dist
            if best_dist <= max_distance:
                scored.append((p, best_dist))
        scored.sort(key=lambda x: x[1])
        results = scored[:25]

    matches = []
    seen = set()
    for profile, distance in results:
        if profile.id in seen:
            continue
        seen.add(profile.id)
        latest_detection_query = db.query(Detection).filter(
            Detection.profile_id == profile.id
        )
        if detection_filters:
            latest_detection_query = latest_detection_query.filter(*detection_filters)
        latest_detection = latest_detection_query.order_by(
            Detection.timestamp.desc()
        ).first()
        matches.append(
            ForensicMatchResponse(
                profile_id=profile.id,
                profile_name=profile.name,
                role=profile.role.value if profile.role else None,
                match_score=1.0 - float(distance),
                embeddings_matched=profile.embedding_count,
                last_seen=(
                    latest_detection.timestamp
                    if latest_detection
                    else profile.last_seen
                ),
                camera_name=(
                    latest_detection.camera.name
                    if latest_detection and latest_detection.camera
                    else None
                ),
                avatarTone=snapshot_tone_for(profile.id),
            )
        )

    # Also search active unregistered subjects in database
    target_vec = np.asarray(target_embedding, dtype=np.float32).flatten()
    target_norm = float(np.linalg.norm(target_vec) + 1e-10)
    unregs = db.query(UnregisteredSubject).filter(
        UnregisteredSubject.status == "active",
        UnregisteredSubject.representative_embedding.isnot(None),
    ).all()
    for u in unregs:
        if u.id in seen:
            continue
        try:
            u_vec = np.asarray(u.representative_embedding, dtype=np.float32).flatten()
            if u_vec.size == 512:
                u_norm = float(np.linalg.norm(u_vec) + 1e-10)
                sim = float(np.dot(target_vec, u_vec) / (target_norm * u_norm))
                dist = 1.0 - sim
                if dist <= max_distance:
                    seen.add(u.id)
                    latest_d_q = db.query(Detection).filter(
                        Detection.unregistered_subject_id == u.id
                    )
                    if detection_filters:
                        latest_d_q = latest_d_q.filter(*detection_filters)
                    latest_d = latest_d_q.order_by(Detection.timestamp.desc()).first()
                    if detection_filters and latest_d is None:
                        continue  # no sighting inside the requested window/cameras (enrolled profiles are skipped the same way)
                    # UnregisteredSubject has no capture_count / last_seen columns. Reading them raised AttributeError, which the
                    # except below swallowed, so no unregistered subject was ever returned. Use the recorded sightings instead.
                    sightings = db.query(func.count(Detection.id)).filter(
                        Detection.unregistered_subject_id == u.id
                    ).scalar() or 0
                    matches.append(
                        ForensicMatchResponse(
                            profile_id=u.id,
                            profile_name=u.display_name,
                            role="visitor",
                            match_score=round(max(0.0, min(1.0, sim)), 4),
                            embeddings_matched=max(1, int(sightings)),
                            last_seen=latest_d.timestamp if latest_d else u.updated_at,
                            camera_name=latest_d.camera.name if (latest_d and latest_d.camera) else "Archive Camera",
                            avatarTone=snapshot_tone_for(u.id),
                        )
                    )
        except Exception:
            logger.warning("Forensic search skipped unregistered subject %s", getattr(u, "id", "?"), exc_info=True)
            continue

    matches.sort(key=lambda m: m.match_score, reverse=True)
    return matches[:15]


