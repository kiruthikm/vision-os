"""SQLAlchemy ORM models for facial recognition system."""
from config import ist_now

from sqlalchemy import Column, String, Integer, Float, DateTime, Boolean, ForeignKey, Text, Enum as SQLEnum, TypeDecorator, Index, LargeBinary
from sqlalchemy.orm import relationship
from database import Base
import enum

import json
import numpy as np

try:
    from pgvector.sqlalchemy import Vector as _PGVector

    def Vector(dim: int):
        return _PGVector(dim)
except Exception as e:  # pragma: no cover - local dev fallback
    print("FAILED TO IMPORT PGVECTOR IN MODELS:", e)
    class Vector(TypeDecorator):
        impl = Text
        cache_ok = True

        def __init__(self, dim: int = 512):
            self.dim = dim
            super().__init__()

        def process_bind_param(self, value, dialect):
            if value is None:
                return None
            if isinstance(value, (list, tuple, np.ndarray)):
                return json.dumps(list(value))
            return str(value)

        def process_result_value(self, value, dialect):
            if value is None:
                return None
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except Exception:
                    return value
            return value


class CameraStatus(str, enum.Enum):
    """Camera operational status."""
    online = "online"
    degraded = "degraded"
    offline = "offline"


class DetectionStatus(str, enum.Enum):
    """Face detection classification."""
    recognized = "recognized"
    flagged = "flagged"
    unknown = "unknown"


class ProfileRole(str, enum.Enum):
    """Identity classification."""
    employee = "employee"
    vip = "vip"
    visitor = "visitor"
    blacklist = "blacklist"
    watchlist = "watchlist"


class UserRole(str, enum.Enum):
    """User access control role."""
    viewer = "viewer"
    operator = "operator"
    admin = "admin"


class EmbeddingStatus(str, enum.Enum):
    """Face embedding index status."""
    indexed = "indexed"
    pending = "pending"
    stale = "stale"
    missing = "missing"


class Gender(str, enum.Enum):
    """Detected gender."""
    male = "male"
    female = "female"
    unknown = "unknown"


class EventPriority(str, enum.Enum):
    """Event synchronization priority."""
    critical = "critical"
    high = "high"
    normal = "normal"
    low = "low"


class DataSource(str, enum.Enum):
    """Data source classification (live surveillance vs offline archive import)."""
    live = "live"
    archive = "archive"


class Camera(Base):
    """Camera device metadata and health."""
    __tablename__ = "cameras"
    
    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    zone = Column(String)
    ip_address = Column(String)
    rtsp_url = Column(String)
    status = Column(SQLEnum(CameraStatus), default=CameraStatus.online)
    ping_ms = Column(Integer, default=0)
    frame_latency_ms = Column(Integer, default=0)
    fps = Column(Float, default=0.0)
    gpu_load = Column(Float, default=0.0)
    cpu_load = Column(Float, default=0.0)
    last_heartbeat = Column(DateTime, default=ist_now)
    detections_today = Column(Integer, default=0)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)
    
    # Relationships
    detections = relationship("Detection", back_populates="camera")
    alerts = relationship("Alert", back_populates="camera")
    outgoing_transitions = relationship("CameraTransition", foreign_keys="CameraTransition.from_camera_id", back_populates="from_camera")
    incoming_transitions = relationship("CameraTransition", foreign_keys="CameraTransition.to_camera_id", back_populates="to_camera")
    configs = relationship("CameraConfig", back_populates="camera")


class Profile(Base):
    """Known identity in the gallery."""
    __tablename__ = "profiles"
    
    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False, index=True)
    role = Column(SQLEnum(ProfileRole), default=ProfileRole.visitor)
    department = Column(String)
    embedding_status = Column(SQLEnum(EmbeddingStatus), default=EmbeddingStatus.pending)
    embedding_count = Column(Integer, default=0)
    enrolled_at = Column(DateTime, default=ist_now)
    last_seen = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)
    
    # Relationships
    embeddings = relationship("Embedding", back_populates="profile", cascade="all, delete-orphan")
    enrollment_faces = relationship("EnrollmentFace", cascade="all, delete-orphan")
    detections = relationship("Detection", back_populates="profile")
    alerts = relationship("Alert", back_populates="profile")


class Embedding(Base):
    """Face embedding vector (pgvector)."""
    __tablename__ = "embeddings"
    __table_args__ = (
        Index(
            "ix_embeddings_vector_hnsw",
            "vector",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
    )
    
    id = Column(String, primary_key=True, index=True)
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=False, index=True)
    vector = Column(Vector(512), nullable=False)
    model_version = Column(String, nullable=False, default="w600k_mbf_v1", index=True)
    created_at = Column(DateTime, default=ist_now)
    
    # Relationships
    profile = relationship("Profile", back_populates="embeddings")


class EnrollmentFace(Base):
    """Encrypted face crop from an enrolment photo (see backend/enrollment_faces.py).

    Kept so a face-model upgrade can re-compute fingerprints without re-photographing people."""
    __tablename__ = "enrollment_faces"

    id = Column(String, primary_key=True, index=True)
    profile_id = Column(String, ForeignKey("profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    embedding_id = Column(String, nullable=True)            # fingerprint made from this crop (may be deleted later)
    source = Column(String, nullable=False, default="upload")
    image_encrypted = Column(LargeBinary, nullable=False)   # Fernet token of a JPEG crop
    key_id = Column(String, nullable=False)                 # which FACE_CROP_KEY encrypted it (sha256 prefix)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    landmarks = Column(Text, nullable=True)                 # JSON [[x, y] x 5] in crop pixels
    detection_model_version = Column(String, nullable=True)
    created_at = Column(DateTime, default=ist_now)


class Detection(Base):
    """Individual face detection event."""
    __tablename__ = "detections"
    __table_args__ = (
        Index(
            "ix_detections_embedding_vector_hnsw",
            "embedding_vector",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding_vector": "vector_cosine_ops"},
        ),
        Index("ix_detections_source_timestamp", "source", "timestamp"),
        Index("ix_detections_source_camera", "source", "camera_id", "timestamp"),
        Index("ix_detections_subject_timestamp", "unregistered_subject_id", "timestamp"),
        Index("ix_detections_profile_timestamp", "profile_id", "timestamp"),
        Index("ix_detections_device_camera_sequence", "device_id", "camera_id", "sequence_number"),
    )
    
    id = Column(String, primary_key=True, index=True)
    source = Column(SQLEnum(DataSource), default=DataSource.live, nullable=False, index=True)
    batch_id = Column(String, nullable=True, index=True)
    event_id = Column(String, unique=True, nullable=True, index=True)  # Idempotency key (deterministic SHA-256)
    unregistered_subject_id = Column(String, ForeignKey("unregistered_subjects.id"), nullable=True, index=True)
    device_id = Column(String, nullable=True, index=True)
    sequence_number = Column(Integer, nullable=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=False, index=True)
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=True, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    status = Column(SQLEnum(DetectionStatus), default=DetectionStatus.unknown, index=True)
    confidence = Column(Float, default=0.0)
    embedding_vector = Column(Vector(512), nullable=True)
    liveness_score = Column(Float, default=0.0)
    quality_score = Column(Float, nullable=True, default=None)
    age = Column(Integer)
    gender = Column(SQLEnum(Gender), default=Gender.unknown)
    wearing_mask = Column(Boolean, default=False)
    wearing_glasses = Column(Boolean, default=False)
    # PPE: NULL = not evaluated (no PPE rule for this camera/zone, or the item could not be determined).
    wearing_helmet = Column(Boolean, nullable=True)
    wearing_vest = Column(Boolean, nullable=True)
    ppe_compliant = Column(Boolean, nullable=True, index=True)
    safety_equipment = Column(Text, nullable=True)  # JSON: PPESafetyStatus.to_dict()
    bbox = Column(String)  # JSON serialized [x1, y1, x2, y2]
    face_image = Column(Text, nullable=True)  # Base64 encoded JPEG face crop thumbnail
    priority = Column(SQLEnum(EventPriority), default=EventPriority.normal, index=True)
    config_version = Column(Integer, nullable=True, default=1, index=True)
    
    # AI Model and Configuration Version Tracking (Auditability & Reproducibility)
    detection_model_version = Column(String, nullable=True, default="scrfd_500m_bnkps_v1")
    embedding_model_version = Column(String, nullable=True, default="w600k_mbf_v1", index=True)
    gallery_version = Column(Integer, nullable=True, default=1)
    threshold_version = Column(Integer, nullable=True, default=1)
    camera_config_version = Column(Integer, nullable=True, default=1)
    algorithm_version = Column(String, nullable=True, default="temporal_fusion_v2")
    version_bundle_hash = Column(String, nullable=True, index=True)
    
    created_at = Column(DateTime, default=ist_now)
    
    # Relationships
    camera = relationship("Camera", back_populates="detections")
    profile = relationship("Profile", back_populates="detections")
    alert = relationship("Alert", back_populates="detection", uselist=False)
    provenance = relationship("EventProvenance", back_populates="detection", uselist=False)


class UnregisteredSubject(Base):
    """Cluster of unknown detections linked by embedding similarity."""
    __tablename__ = "unregistered_subjects"

    id = Column(String, primary_key=True, index=True)
    display_name = Column(String, nullable=False)
    representative_embedding = Column(Vector(512), nullable=False)
    similarity_threshold = Column(Float, nullable=False, default=0.35)
    thumbnail = Column(Text, nullable=True)  # Base64 encoded JPEG face crop thumbnail
    quality_score = Column(Float, nullable=True, default=None)
    status = Column(String, nullable=False, default="active")
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)
    detections = relationship("Detection", backref="unregistered_subject")


class EventProvenance(Base):
    """Recognition processing stage lineage and audit provenance."""
    __tablename__ = "event_provenances"

    id = Column(String, primary_key=True, index=True)
    event_id = Column(String, ForeignKey("detections.event_id"), nullable=False, unique=True, index=True)
    camera_id = Column(String, nullable=False, index=True)
    frame_reference = Column(String, nullable=False)
    track_id = Column(String, nullable=True)
    observation_references = Column(Text, nullable=True)  # JSON list
    detection_model_version = Column(String, nullable=False)
    embedding_model_version = Column(String, nullable=False)
    embedding_fingerprint = Column(String, nullable=False)
    candidate_matches = Column(Text, nullable=True)        # JSON list of candidates
    decision_tier = Column(String, nullable=False)
    selected_identity = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    decision_timestamp = Column(DateTime, nullable=False)
    sync_event_id = Column(String, nullable=True)
    provenance_chain_hash = Column(String, nullable=False)
    clock_source = Column(String, nullable=True, default="edge_pc")
    clock_skew_seconds = Column(Float, nullable=True, default=0.0)
    created_at = Column(DateTime, default=ist_now)

    # Relationships
    detection = relationship("Detection", back_populates="provenance")


class CameraConfig(Base):
    """Versioned adaptive recognition configuration per camera."""
    __tablename__ = "camera_configs"

    id = Column(String, primary_key=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=False, index=True)
    version = Column(Integer, nullable=False, default=1, index=True)
    is_active = Column(Boolean, nullable=False, default=True, index=True)
    detection_threshold = Column(Float, default=0.50)
    recognition_threshold = Column(Float, default=0.35)
    quality_thresholds = Column(Text, nullable=True) # JSON serialized quality dict
    sampling_rate = Column(Integer, default=1) # Frame skip / process interval
    temporal_window = Column(Float, default=3.0) # Temporal window in seconds
    notes = Column(String, nullable=True)
    created_at = Column(DateTime, default=ist_now)

    # Relationships
    camera = relationship("Camera", back_populates="configs")


class Alert(Base):
    """Security alert triggered by detection."""
    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_source_timestamp", "source", "timestamp"),
    )
    
    id = Column(String, primary_key=True, index=True)
    source = Column(SQLEnum(DataSource), default=DataSource.live, nullable=False, index=True)
    batch_id = Column(String, nullable=True, index=True)
    detection_id = Column(String, ForeignKey("detections.id"), nullable=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=False, index=True)
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    severity = Column(String)  # critical, high, medium
    reason = Column(String)
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)
    
    # Relationships
    camera = relationship("Camera", back_populates="alerts")
    detection = relationship("Detection", back_populates="alert")
    profile = relationship("Profile", back_populates="alerts")


class CameraTransition(Base):
    """Observed movement of an identified person between two cameras."""
    __tablename__ = "camera_transitions"

    id = Column(String, primary_key=True, index=True)
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=False, index=True)
    from_camera_id = Column(String, ForeignKey("cameras.id"), nullable=False, index=True)
    to_camera_id = Column(String, ForeignKey("cameras.id"), nullable=False, index=True)
    detected_at = Column(DateTime, nullable=False, index=True)
    travel_seconds = Column(Float, nullable=False)
    confidence = Column(Float, default=0.0)
    transition_type = Column(String, default="CONFIRMED")  # CONFIRMED, PROBABLE, UNCERTAIN
    similarity = Column(Float, nullable=True)
    temporal_score = Column(Float, nullable=True)
    reasoning_metadata = Column(Text, nullable=True)
    created_at = Column(DateTime, default=ist_now)

    profile = relationship("Profile")
    from_camera = relationship("Camera", foreign_keys=[from_camera_id], back_populates="outgoing_transitions")
    to_camera = relationship("Camera", foreign_keys=[to_camera_id], back_populates="incoming_transitions")


class CameraTopologyEdge(Base):
    """Persisted allowed physical transition edge between cameras."""
    __tablename__ = "camera_topology_edges"
    __table_args__ = (
        Index("ix_topology_from_to", "from_camera_id", "to_camera_id", unique=True),
    )

    id = Column(String, primary_key=True, index=True)
    from_camera_id = Column(String, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True)
    to_camera_id = Column(String, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True)
    min_travel_seconds = Column(Float, default=2.0)
    max_travel_seconds = Column(Float, default=120.0)
    typical_travel_seconds = Column(Float, default=15.0)
    distance_meters = Column(Float, default=10.0)
    transition_probability = Column(Float, default=1.0)
    bidirectional = Column(Boolean, default=False)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)


class ModelThreshold(Base):
    """Configurable model thresholds."""
    __tablename__ = "model_thresholds"
    
    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    value = Column(Float, nullable=False)
    description = Column(String)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)


class SequenceAcknowledgment(Base):
    """Track last acknowledged sequence number per device/camera."""
    __tablename__ = "sequence_acknowledgments"
    
    id = Column(String, primary_key=True, index=True)
    device_id = Column(String, nullable=False, index=True)
    camera_id = Column(String, nullable=False, index=True)
    last_acknowledged_sequence = Column(Integer, nullable=False, default=0)
    last_synced_event_id = Column(String, ForeignKey("detections.event_id"), nullable=True)
    last_updated = Column(DateTime, default=ist_now, onupdate=ist_now)
    created_at = Column(DateTime, default=ist_now)
    
    # Composite unique constraint: device + camera pair
    # (implemented via indexes in database)
    
class ImportBatch(Base):
    """Encapsulates an offline CCTV dataset import."""
    __tablename__ = "import_batches"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    source_directory = Column(String, nullable=False)
    camera_count = Column(Integer, default=0)
    total_files = Column(Integer, default=0)
    total_detections = Column(Integer, default=0)
    total_alerts = Column(Integer, default=0)
    footage_start = Column(DateTime, nullable=True)
    footage_end = Column(DateTime, nullable=True)
    sample_fps = Column(Float, default=2.0)
    status = Column(String, default="completed")  # processing, completed, purged
    created_at = Column(DateTime, default=ist_now)


class User(Base):
    """System user for role-based dashboard access."""
    __tablename__ = "users"

    id = Column(String, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    role = Column(SQLEnum(UserRole), default=UserRole.viewer, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=ist_now)
    last_login = Column(DateTime, nullable=True)


class AuditLog(Base):
    """Tamper-resistant audit ledger for security-relevant operations."""
    __tablename__ = "audit_logs"

    id = Column(String, primary_key=True, index=True)
    timestamp = Column(DateTime, default=ist_now, index=True, nullable=False)
    user_id = Column(String, nullable=True, index=True)
    username = Column(String, nullable=False, index=True)
    role = Column(String, nullable=True)
    action = Column(String, nullable=False, index=True)
    resource_type = Column(String, nullable=True, index=True)
    resource_id = Column(String, nullable=True, index=True)
    client_ip = Column(String, nullable=True)
    details = Column(Text, nullable=True)


class DeviceApiKey(Base):
    """Scoped credentials for edge devices (cameras / ingestion nodes)."""
    __tablename__ = "device_api_keys"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    key_hash = Column(String, unique=True, index=True, nullable=False)
    key_prefix = Column(String, nullable=False)
    allowed_cameras = Column(Text, nullable=True)  # Comma-separated camera IDs, or null/empty for all
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=ist_now)
    last_used_at = Column(DateTime, nullable=True)


# ==============================================================================
# Sentinel Vision OS - 2-Tier Polymorphic Industrial Telemetry & Evidence Ledger
# ==============================================================================

class CameraAssetZone(Base):
    """Dynamic resolution-invariant asset and capability zones for camera streams."""
    __tablename__ = "camera_asset_zones"

    id = Column(String, primary_key=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)
    zone_type = Column(String, default="EQUIPMENT", nullable=False, index=True)  # EQUIPMENT, ATTENDANCE_GATE, INVENTORY_SHELF, HAZARD_PERIMETER
    severity = Column(String, default="CRITICAL", nullable=False)  # CRITICAL, HIGH, ELEVATED, INFORMATIONAL
    normalized_polygon = Column(Text, nullable=False)  # JSON list of [(x, y), ...] in [0.0, 1.0]
    reach_mode = Column(String, default="ANATOMICAL_TORSO", nullable=False)  # ANATOMICAL_TORSO, LEGACY_STATIC_NORM
    reach_factor = Column(Float, default=0.05, nullable=False)
    min_reach_norm = Column(Float, default=0.008, nullable=False)
    policy_params = Column(Text, nullable=True)  # JSON payload of stance envelopes, elevation gates, wrist windows
    config_version = Column(Integer, default=1, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)

    # Relationships
    camera = relationship("Camera")


class TelemetrySession(Base):
    """
    Polymorphic high-level session ledger (Tier 1).
    Encompasses operational visits, attendance shifts, inventory passes, and environmental alarms.
    """
    __tablename__ = "telemetry_sessions"

    id = Column(String, primary_key=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True)
    session_type = Column(String, default="EQUIPMENT_OPERATION", nullable=False, index=True)
    day = Column(Integer, nullable=False, index=True)
    start_time = Column(DateTime, nullable=False, index=True)
    end_time = Column(DateTime, nullable=False, index=True)
    duration_sec = Column(Float, default=1.0, nullable=False)
    total_actions = Column(Integer, default=1, nullable=False)
    primary_target = Column(String, nullable=False)
    all_targets_operated = Column(Text, nullable=True)
    is_compound = Column(Boolean, default=False, nullable=False)
    severity = Column(String, default="CRITICAL", nullable=False)
    matched_operator_id = Column(String, ForeignKey("profiles.id", ondelete="SET NULL"), nullable=True, index=True)
    biometric_confidence = Column(Float, nullable=True)
    attribution_tier = Column(String, default="UNVERIFIED", nullable=False)  # DIRECT_MATCH, TRAJECTORY_ASSISTED, UNVERIFIED
    config_version_snapshot = Column(Integer, default=1, nullable=False)
    created_at = Column(DateTime, default=ist_now)
    updated_at = Column(DateTime, default=ist_now, onupdate=ist_now)

    # Relationships
    camera = relationship("Camera")
    operator = relationship("Profile")
    atoms = relationship("TelemetryAtom", back_populates="session", cascade="all, delete-orphan")
    evidence = relationship("EventEvidence", back_populates="session", cascade="all, delete-orphan")


class TelemetryAtom(Base):
    """
    Fine-grained time-series telemetry sub-events (Tier 2).
    Captures individual physical wrist contacts, switch micro-toggles, and line-crossings.
    """
    __tablename__ = "telemetry_atoms"

    id = Column(String, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("telemetry_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    zone_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    interaction_type = Column(String, nullable=False)  # WRIST_CONTACT, INSTANT_MICRO_TOGGLE, PROXIMITY_DWELL, TRIPWIRE_CROSSING
    active_hand = Column(String, nullable=True)  # LEFT, RIGHT, BOTH, BODY
    min_wrist_distance_px = Column(Float, default=0.0, nullable=False)
    normalization_branch = Column(String, default="TORSO_MIDPOINT", nullable=False)
    scale_norm = Column(Float, default=0.0, nullable=False)
    reach_threshold_used = Column(Float, default=0.0, nullable=False)
    track_id = Column(String, nullable=True)
    person_box_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=ist_now)

    # Relationships
    session = relationship("TelemetrySession", back_populates="atoms")


class EventEvidence(Base):
    """
    Immutable forensic evidence ledger (1:N per session).
    Preserves clean snapshots, 3-frame WebP burst strips, and fresh unannotated face crops.
    """
    __tablename__ = "event_evidence"

    id = Column(String, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("telemetry_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    atom_id = Column(String, ForeignKey("telemetry_atoms.id", ondelete="SET NULL"), nullable=True, index=True)
    evidence_type = Column(String, nullable=False, index=True)  # CLEAN_SNAPSHOT, BURST_STRIP, FRESH_FACE_CROP, RING_BUFFER_CLIP
    file_path = Column(String, nullable=False)
    file_name = Column(String, nullable=False)
    file_size_bytes = Column(Integer, default=0, nullable=False)
    sha256_hash = Column(String, nullable=True, index=True)
    view_type = Column(String, nullable=True)  # FRONTAL, PROFILE, APEX_HEAD, OVERVIEW
    face_quality_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=ist_now)

    # Relationships
    session = relationship("TelemetrySession", back_populates="evidence")


