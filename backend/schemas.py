"""Pydantic models for API request/response validation."""
from datetime import datetime
from enum import Enum
from typing import Optional, List, Tuple, Dict, Any
from pydantic import ConfigDict, BaseModel, Field, field_validator, model_validator, field_serializer, computed_field
from config import to_ist_iso
from facial_recognition.sources import redact_url


def _json_object_or_none(v: Any) -> Optional[Dict[str, Any]]:
    """Accept a dict, or a JSON-encoded object as stored in Text columns; anything else becomes None."""
    if v is None or isinstance(v, dict):
        return v
    if isinstance(v, (str, bytes)):
        import json
        try:
            parsed = json.loads(v)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


# ==================== Enums ====================

class DetectionStatus(str, Enum):
    recognized = "recognized"
    flagged = "flagged"
    unknown = "unknown"


class ProfileRole(str, Enum):
    employee = "employee"
    vip = "vip"
    visitor = "visitor"
    blacklist = "blacklist"
    watchlist = "watchlist"


class UserRole(str, Enum):
    viewer = "viewer"
    operator = "operator"
    admin = "admin"


class EmbeddingStatus(str, Enum):
    indexed = "indexed"
    pending = "pending"
    stale = "stale"
    missing = "missing"


class Gender(str, Enum):
    male = "male"
    female = "female"
    unknown = "unknown"


class EventPriority(str, Enum):
    critical = "critical"
    high = "high"
    normal = "normal"
    low = "low"


class CameraStatus(str, Enum):
    online = "online"
    degraded = "degraded"
    offline = "offline"


# ==================== Camera ====================

class CameraBase(BaseModel):
    id: str
    name: str
    zone: Optional[str] = None
    ip_address: Optional[str] = None
    rtsp_url: Optional[str] = None

    @field_serializer('rtsp_url', when_used='always')
    def _mask_rtsp_credentials(self, v: Optional[str]):
        # A stream URL may embed user:password@; never return it to the browser.
        return redact_url(v) if v else v


class CameraResponse(CameraBase):
    status: str
    ping_ms: Optional[int] = 0
    frame_latency_ms: Optional[int] = 0
    fps: Optional[float] = 0.0
    gpu_load: Optional[float] = 0.0
    cpu_load: Optional[float] = 0.0
    last_heartbeat: Optional[datetime] = None
    detections_today: Optional[int] = 0
    
    model_config = ConfigDict(from_attributes=True)

    @field_serializer('last_heartbeat', when_used='always')
    def serialize_ist_last_heartbeat(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class CameraCreateRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=64, description="Unique camera ID e.g. IPC57")
    name: str = Field(..., min_length=2, max_length=128, description="Display name e.g. North Gate")
    zone: Optional[str] = Field("General", description="Physical location or security zone")
    ip_address: Optional[str] = Field(None, description="Static IPv4 address of camera")
    rtsp_url: Optional[str] = Field(None, description="RTSP Main stream URL")


class CameraUpdateRequest(BaseModel):
    name: Optional[str] = None
    zone: Optional[str] = None
    ip_address: Optional[str] = None
    rtsp_url: Optional[str] = None
    status: Optional[CameraStatus] = None


class CameraStreamTestRequest(BaseModel):
    rtsp_url: str = Field(..., description="RTSP URL to test")
    timeout_seconds: Optional[float] = Field(3.0, ge=1.0, le=10.0)


class CameraStreamTestResponse(BaseModel):
    success: bool
    resolution: Optional[str] = None
    latency_ms: Optional[int] = None
    message: str


# ==================== Profile ====================

class ProfileBase(BaseModel):
    name: str
    role: Optional[str] = ProfileRole.visitor
    department: Optional[str] = None


class ProfileResponse(ProfileBase):
    id: str
    embedding_status: str
    embedding_count: int
    enrolled_at: datetime
    last_seen: Optional[datetime] = None
    active_model_embedding_count: Optional[int] = None
    active_model_version: Optional[str] = None
    needs_reindexing: bool = False
    
    model_config = ConfigDict(from_attributes=True)

    @field_serializer('enrolled_at', 'last_seen', when_used='always')
    def serialize_ist_profile_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    department: Optional[str] = None


class UnregisteredSubjectResponse(BaseModel):
    id: str
    display_name: str
    capture_count: int
    first_seen: datetime
    last_seen: datetime
    cameras: List[str]
    best_confidence: float
    representative_fingerprint: str
    vector_dimension: int
    event_ids: List[str]
    status: str
    thumbnail: Optional[str] = None
    quality_score: Optional[float] = None

    @field_serializer('first_seen', 'last_seen', when_used='always')
    def serialize_ist_unreg_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class UnregisteredSubjectRenameRequest(BaseModel):
    display_name: Optional[str] = None
    displayName: Optional[str] = None
    name: Optional[str] = None

    @property
    def resolved_name(self) -> str:
        return (self.display_name or self.displayName or self.name or "").strip()


class UnregisteredSubjectRegisterRequest(BaseModel):
    name: str
    role: str = "visitor"
    department: Optional[str] = None


class UnregisteredSubjectAssignRequest(BaseModel):
    profile_id: Optional[str] = None
    profileId: Optional[str] = None
    detection_ids: Optional[List[str]] = None
    detectionIds: Optional[List[str]] = None

    @property
    def resolved_profile_id(self) -> str:
        return (self.profile_id or self.profileId or "").strip()

    @property
    def resolved_detection_ids(self) -> List[str]:
        return self.detection_ids or self.detectionIds or []


class UnregisteredSubjectMergeRequest(BaseModel):
    source_subject_id: Optional[str] = None
    sourceId: Optional[str] = None

    @property
    def resolved_source_id(self) -> str:
        return (self.source_subject_id or self.sourceId or "").strip()


class TransferSightingsRequest(BaseModel):
    detection_ids: List[str]
    target_subject_id: Optional[str] = None
    targetSubjectId: Optional[str] = None

    @property
    def resolved_target_id(self) -> str:
        return (self.target_subject_id or self.targetSubjectId or "").strip()


# ==================== Detection / FaceLog ====================

class DetectionBase(BaseModel):
    camera_id: str
    profile_id: Optional[str] = None
    timestamp: datetime
    status: str = DetectionStatus.unknown
    confidence: float = 0.0
    liveness_score: float = 0.0
    quality_score: Optional[float] = None
    age: Optional[int] = None
    gender: Optional[Gender] = Gender.unknown
    wearing_mask: Optional[bool] = False
    wearing_glasses: Optional[bool] = False
    # PPE: None = not evaluated
    wearing_helmet: Optional[bool] = None
    wearing_vest: Optional[bool] = None
    ppe_compliant: Optional[bool] = None
    safety_equipment: Optional[Dict[str, Any]] = None
    bbox: List[int]  # [x1, y1, x2, y2]
    face_image: Optional[str] = None
    priority: Optional[EventPriority] = EventPriority.normal

    @field_validator('safety_equipment', mode='before')
    @classmethod
    def parse_safety_equipment(cls, v):
        # Stored as JSON text in the database; the API exposes the object.
        return _json_object_or_none(v)

    @field_validator('bbox', mode='before')
    @classmethod
    def parse_bbox(cls, v):
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except ValueError:
                return []
        return v

    @field_serializer('timestamp', when_used='always')
    def serialize_ist_timestamp(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class DetectionCreateRequest(BaseModel):
    camera_id: str
    identity: str
    confidence: float
    bbox: List[int]
    timestamp: datetime
    age: Optional[int] = None
    gender: Optional[str] = None
    wearing_mask: Optional[bool] = False
    wearing_glasses: Optional[bool] = False
    # PPE: None = not evaluated (no PPE rule for this camera/zone, or undeterminable)
    wearing_helmet: Optional[bool] = None
    wearing_vest: Optional[bool] = None
    ppe_compliant: Optional[bool] = None
    safety_equipment: Optional[Dict[str, Any]] = None
    event_id: str  # Required idempotency key (deterministic SHA-256 hash from edge node)
    device_id: Optional[str] = None
    sequence_number: Optional[int] = None
    priority: Optional[EventPriority] = EventPriority.normal
    config_version: Optional[int] = 1
    face_image: Optional[str] = None
    thumbnail: Optional[str] = None
    
    # AI Model and Configuration Version Tracking
    detection_model_version: Optional[str] = "scrfd_500m_bnkps_v1"
    embedding_model_version: Optional[str] = "w600k_mbf_v1"
    gallery_version: Optional[int] = 1
    threshold_version: Optional[int] = 1
    camera_config_version: Optional[int] = 1
    algorithm_version: Optional[str] = "temporal_fusion_v2"
    version_bundle_hash: Optional[str] = None
    embedding: Optional[List[float]] = None
    provenance: Optional[Dict[str, Any]] = None
    liveness_score: Optional[float] = 0.0
    quality_score: Optional[float] = None
    camera_name: Optional[str] = None
    zone: Optional[str] = None
    clock_source: Optional[str] = "edge_pc"

class DetectionBatchRequest(BaseModel):
    detections: List[DetectionCreateRequest]

class SequenceSyncInfo(BaseModel):
    device_id: str
    camera_id: str
    last_acknowledged_sequence: int
    is_duplicate: bool
    is_out_of_order: bool
    is_gap_detected: bool

class DetectionResponse(DetectionBase):
    id: str
    event_id: Optional[str] = None
    device_id: Optional[str] = None
    sequence_number: Optional[int] = None
    config_version: Optional[int] = 1
    
    detection_model_version: Optional[str] = None
    embedding_model_version: Optional[str] = None
    gallery_version: Optional[int] = None
    threshold_version: Optional[int] = None
    camera_config_version: Optional[int] = None
    algorithm_version: Optional[str] = None
    version_bundle_hash: Optional[str] = None
    
    camera: Optional[CameraResponse] = None
    profile: Optional[ProfileResponse] = None
    sync_info: Optional[SequenceSyncInfo] = None
    inserted: bool = True  # True = newly created; False = duplicate, existing row returned
    
    model_config = ConfigDict(from_attributes=True)


# ==================== Camera Configuration ====================

class CameraConfigBase(BaseModel):
    detection_threshold: float = 0.50
    recognition_threshold: float = 0.35
    quality_thresholds: Optional[dict] = None
    sampling_rate: int = 1
    temporal_window: float = 3.0
    notes: Optional[str] = None

    @field_validator('quality_thresholds', mode='before')
    @classmethod
    def parse_quality_thresholds(cls, v):
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except Exception:
                return None
        return v


class CameraConfigUpdateRequest(BaseModel):
    detection_threshold: Optional[float] = None
    recognition_threshold: Optional[float] = None
    quality_thresholds: Optional[dict] = None
    sampling_rate: Optional[int] = None
    temporal_window: Optional[float] = None
    notes: Optional[str] = None

    @model_validator(mode='before')
    @classmethod
    def map_camel_aliases(cls, data: Any):
        if isinstance(data, dict):
            d = dict(data)
            if 'detectionThreshold' in d and 'detection_threshold' not in d:
                d['detection_threshold'] = d['detectionThreshold']
            if 'recognitionThreshold' in d and 'recognition_threshold' not in d:
                d['recognition_threshold'] = d['recognitionThreshold']
            if 'qualityThresholds' in d and 'quality_thresholds' not in d:
                d['quality_thresholds'] = d['qualityThresholds']
            elif 'qualityThreshold' in d and 'quality_thresholds' not in d and d['qualityThreshold'] is not None:
                try:
                    d['quality_thresholds'] = {'min_quality': float(d['qualityThreshold'])}
                except Exception:
                    pass
            if 'samplingRate' in d and 'sampling_rate' not in d and d['samplingRate'] is not None:
                try:
                    sr_val = float(d['samplingRate'])
                    qt = dict(d.get('quality_thresholds') or {})
                    qt['sampling_rate_frac'] = sr_val
                    d['quality_thresholds'] = qt
                    d['sampling_rate'] = max(1, int(round(sr_val)))
                except Exception:
                    pass
            if 'temporalWindow' in d and 'temporal_window' not in d:
                d['temporal_window'] = d['temporalWindow']
            return d
        return data


class CameraConfigRollbackRequest(BaseModel):
    target_version: int
    notes: Optional[str] = None


class CameraConfigResponse(CameraConfigBase):
    id: str
    camera_id: str
    version: int
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_serializer('created_at', when_used='always')
    def serialize_ist_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class CameraConfigHistoryResponse(BaseModel):
    camera_id: str
    active_version: int
    history: List[CameraConfigResponse]


class FaceLogResponse(BaseModel):
    """Detailed face detection log matching frontend FaceLog type."""
    id: str
    camera_id: str
    camera_name: str
    timestamp: str
    status: str
    confidence: Optional[float] = 0.0
    liveness_score: Optional[float] = 0.0
    profile_id: Optional[str] = None
    profile_name: Optional[str] = None
    role: Optional[str] = None
    age: Optional[int] = 0
    gender: Optional[str] = "unknown"
    wearing_mask: Optional[bool] = False
    wearing_glasses: Optional[bool] = False
    wearing_helmet: Optional[bool] = None
    wearing_vest: Optional[bool] = None
    ppe_compliant: Optional[bool] = None
    safety_equipment: Optional[Dict[str, Any]] = None
    snapshot_tone: Optional[str] = "blue"  # Color token for avatar
    face_image: Optional[str] = None
    source: Optional[str] = "live"
    batch_id: Optional[str] = None
    source_video: Optional[str] = None
    video_elapsed_sec: Optional[float] = None


class CameraEpisodeResponse(BaseModel):
    """Aggregated camera passage and in/out presence episode."""
    id: str
    camera_id: str
    camera_name: str
    zone: Optional[str] = "General"
    subject_id: Optional[str] = None
    subject_name: str
    role: Optional[str] = "visitor"
    status: str = "recognized"
    in_time: str
    out_time: str
    dwell_seconds: float
    detection_count: int
    peak_confidence: float
    liveness_score: float = 0.0
    in_face_image: Optional[str] = None
    out_face_image: Optional[str] = None
    direction: str = "Stationary / Present"
    source: str = "live"
    batch_id: Optional[str] = None
    snapshot_tone: str = "cyan"
    is_active: bool = False
    next_camera_id: Optional[str] = None
    next_camera_name: Optional[str] = None
    transit_seconds: Optional[float] = None
    detection_ids: List[str] = []


# ==================== Alerts ====================

class AlertResponse(BaseModel):
    id: str
    log_id: str
    camera_id: str
    camera_name: str
    timestamp: str
    severity: str  # critical, high, medium
    reason: str
    profile_id: Optional[str]
    profile_name: str
    role: str
    confidence: float
    acknowledged: bool
    snapshot_tone: str
    source: Optional[str] = "live"
    batch_id: Optional[str] = None
    
    model_config = ConfigDict(from_attributes=True)


class ImportBatchResponse(BaseModel):
    id: str
    name: str
    source_directory: str
    camera_count: int
    total_files: int
    total_detections: int
    total_alerts: int
    footage_start: Optional[datetime] = None
    footage_end: Optional[datetime] = None
    sample_fps: float
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_serializer('footage_start', 'footage_end', 'created_at', when_used='always')
    def serialize_ist_batch_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None



# ==================== KPIs ====================

class SystemKpisResponse(BaseModel):
    """System-wide key performance indicators."""
    model_config = ConfigDict(populate_by_name=True)

    total_detections: int
    unique_individuals: int
    total_profiles: int
    cameras_online: int
    critical_alerts: int
    recognitions_today: int
    unknowns_today: int
    average_confidence: float
    # Fields the dashboard header reads (added so it no longer shows zeros / a false "Critical").
    connected_cameras: int = 0
    total_cameras: int = 0
    detections_today: int = 0
    active_alerts: int = 0
    system_health: str = "yellow"   # green | yellow | red
    gpu_load: float = 0.0
    cpu_load: float = 0.0
    avg_latency_ms: float = 0.0

    @computed_field
    def connectedCameras(self) -> int:
        return self.connected_cameras

    @computed_field
    def totalCameras(self) -> int:
        return self.total_cameras

    @computed_field
    def detectionsToday(self) -> int:
        return self.detections_today

    @computed_field
    def activeAlerts(self) -> int:
        return self.active_alerts

    @computed_field
    def systemHealth(self) -> str:
        return self.system_health

    @computed_field
    def gpuLoad(self) -> float:
        return self.gpu_load

    @computed_field
    def cpuLoad(self) -> float:
        return self.cpu_load

    @computed_field
    def avgLatencyMs(self) -> float:
        return self.avg_latency_ms


# ==================== Thresholds ====================

class ModelThreshold(BaseModel):
    name: str
    value: float
    description: Optional[str] = None


class ModelThresholdsResponse(BaseModel):
    """Configurable model thresholds for detection/recognition."""
    similarity_confidence: float = 0.60
    liveness_threshold: float = 0.50
    age_variance: float = 5.0
    unknown_face_retention_days: Optional[float] = 30.0
    auto_alert_on_blacklist: Optional[bool] = True
    detection_confidence: Optional[float] = 0.55
    recognition_threshold: Optional[float] = 0.46
    face_quality_min: Optional[float] = 42.0
    hoi_torso_reach: Optional[float] = 3.1
    temporal_window: Optional[float] = 3.0
    
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    @model_validator(mode='before')
    @classmethod
    def map_aliases(cls, data: Any):
        if isinstance(data, dict):
            if 'recognition_confidence' in data and 'similarity_confidence' not in data:
                data['similarity_confidence'] = data['recognition_confidence']
            elif 'recognitionConfidence' in data and 'similarity_confidence' not in data:
                data['similarity_confidence'] = data['recognitionConfidence']
            if 'liveness_score' in data and 'liveness_threshold' not in data:
                data['liveness_threshold'] = data['liveness_score']
            elif 'livenessScore' in data and 'liveness_threshold' not in data:
                data['liveness_threshold'] = data['livenessScore']
            if 'autoAlertOnBlacklist' in data and 'auto_alert_on_blacklist' not in data:
                data['auto_alert_on_blacklist'] = data['autoAlertOnBlacklist']
            if 'unknownFaceRetentionDays' in data and 'unknown_face_retention_days' not in data:
                data['unknown_face_retention_days'] = data['unknownFaceRetentionDays']
            if 'ageVariance' in data and 'age_variance' not in data:
                data['age_variance'] = data['ageVariance']
            if 'detectionConfidence' in data and 'detection_confidence' not in data:
                data['detection_confidence'] = data['detectionConfidence']
            if 'recognitionThreshold' in data and 'recognition_threshold' not in data:
                data['recognition_threshold'] = data['recognitionThreshold']
            if 'faceQualityMin' in data and 'face_quality_min' not in data:
                data['face_quality_min'] = data['faceQualityMin']
            if 'hoiTorsoReach' in data and 'hoi_torso_reach' not in data:
                data['hoi_torso_reach'] = data['hoiTorsoReach']
            if 'temporalWindow' in data and 'temporal_window' not in data:
                data['temporal_window'] = data['temporalWindow']
        return data


# ==================== Forensic Search ====================

class ForensicMatchResponse(BaseModel):
    """Result of forensic face search against gallery."""
    profile_id: str
    profile_name: str
    role: Optional[str] = None
    match_score: float
    embeddings_matched: int
    last_seen: Optional[datetime]
    camera_name: Optional[str] = None
    avatarTone: str = "sky"

    @field_serializer('last_seen', when_used='always')
    def serialize_ist_last_seen(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class ForensicVectorSearchRequest(BaseModel):
    """Forensic search request with probe embedding generated by an edge node."""
    embedding: List[float]
    threshold: float = 0.60
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    camera_ids: Optional[List[str]] = None
    gender: Optional[str] = None
    age_min: Optional[int] = None
    age_max: Optional[int] = None
    wearing_mask: Optional[bool] = None
    wearing_glasses: Optional[bool] = None


# ==================== Attendance ====================

class AttendanceRecordResponse(BaseModel):
    profile_id: str
    profile_name: str
    first_seen: datetime
    last_seen: datetime
    detection_count: int
    status: str  # present, absent, late

    @field_serializer('first_seen', 'last_seen', when_used='always')
    def serialize_ist_attendance_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


# ==================== Duplicate Detection ====================

class DuplicateCandidateResponse(BaseModel):
    id: str
    profileAId: str
    profileAName: str
    profileARole: str
    profileAAvatarTone: str
    profileBId: str
    profileBName: str
    profileBRole: str
    profileBAvatarTone: str
    cosineSimilarity: float
    sharedSightings: int


# ==================== Trajectory ====================

class CameraSyncMetadata(BaseModel):
    camera_id: str
    highest_local_sequence: int
    lowest_pending_sequence: Optional[int] = None
    last_completed_sequence: Optional[int] = None

class SyncReconciliationRequest(BaseModel):
    device_id: str
    cameras: List[CameraSyncMetadata]

class CameraSyncRanges(BaseModel):
    camera_id: str
    missing_ranges: List[Tuple[int, int]]

class SyncReconciliationResponse(BaseModel):
    reconciled_cameras: List[CameraSyncRanges]


class TrajectoryNodeResponse(BaseModel):
    cameraId: str
    cameraName: str
    zone: Optional[str]
    timestamp: datetime
    confidence: float
    snapshotTone: str

    @field_serializer('timestamp', when_used='always')
    def serialize_ist_trajectory_timestamp(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class SubjectTrajectoryResponse(BaseModel):
    profileId: str
    profileName: str
    role: str
    path: List[TrajectoryNodeResponse]
    totalSightings: int = 0     # sightings in the requested window (the path holds at most `limit` of them)
    truncated: bool = False


class MovementEdgeResponse(BaseModel):
    fromCameraId: str
    fromCameraName: str
    toCameraId: str
    toCameraName: str
    count: int
    lastSeen: Optional[datetime] = None
    averageTravelSeconds: float

    @field_serializer('lastSeen', when_used='always')
    def serialize_ist_last_seen(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


# ==================== Camera Topology & Cross-Camera Continuity ====================

class CameraEdgeCreateRequest(BaseModel):
    from_camera_id: str
    to_camera_id: str
    min_travel_seconds: float = 2.0
    max_travel_seconds: float = 120.0
    typical_travel_seconds: float = 15.0
    distance_meters: float = 10.0
    transition_probability: float = 1.0
    bidirectional: bool = False


class CameraEdgeResponse(BaseModel):
    from_camera_id: str
    to_camera_id: str
    min_travel_seconds: float
    max_travel_seconds: float
    typical_travel_seconds: float
    distance_meters: float
    transition_probability: float
    bidirectional: bool


class CameraEdgeDeleteRequest(BaseModel):
    from_camera_id: str
    to_camera_id: str


class CameraNodeResponse(BaseModel):
    camera_id: str
    name: str
    zone: Optional[str] = ""
    location_description: Optional[str] = ""
    coordinates: Optional[Tuple[float, float]] = None


class CameraTopologyResponse(BaseModel):
    nodes: Dict[str, CameraNodeResponse]
    edges: List[CameraEdgeResponse]


class CrossCameraEvaluationRequest(BaseModel):
    from_camera_id: str
    to_camera_id: str
    elapsed_seconds: float
    embedding_similarity: float


class CrossCameraEvaluationResponse(BaseModel):
    from_camera: str
    to_camera: str
    elapsed_seconds: float
    expected_travel_range: List[float]
    temporal_score: float
    embedding_similarity: float
    topology_edge_exists: bool
    is_teleportation: bool
    is_expired: bool
    classification: str
    explanation: str


# ==================== Cloud Vector Search & Gallery Versioning ====================

class VectorSearchRequest(BaseModel):
    embedding: List[float]
    top_k: int = 1
    threshold: float = 0.50
    embedding_model_version: str = "w600k_mbf_v1"


class VectorSearchMatch(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    identity: str
    score: float
    profile_id: str
    model_version: str = "w600k_mbf_v1"


class VectorSearchResponse(BaseModel):
    matches: List[VectorSearchMatch]
    search_latency_ms: float
    queried_model_version: str = "w600k_mbf_v1"


class VersionBundleResponse(BaseModel):
    detection_model_version: str
    embedding_model_version: str
    gallery_version: int
    threshold_version: int
    camera_config_version: int
    algorithm_version: str
    bundle_hash: str


class GalleryResponse(BaseModel):
    version: int
    labels: List[str]
    embeddings: List[List[float]]
    profile_ids: List[str]
    synced_at: datetime


# ==================== Edge Node Health & Adaptive Runtime ====================

class NodeHealthReportRequest(BaseModel):
    device_id: str
    camera_id: Optional[str] = None
    mode: str = "NORMAL"
    metrics: Dict[str, Any]
    decisions: Optional[List[Dict[str, Any]]] = None


class NodeHealthReportResponse(BaseModel):
    status: str
    recorded_at: datetime


# ==================== Recognition Provenance Lineage ====================

class ProvenanceCandidateResponse(BaseModel):
    identity: str
    score: float
    profile_id: Optional[str] = None
    rank: int = 1


class ProvenanceStageResponse(BaseModel):
    stage_name: str
    stage_id: str
    timestamp: float
    metadata: Dict[str, Any]


class ProvenanceResponse(BaseModel):
    event_id: str
    detection_id: Optional[str] = None
    camera_id: str
    camera_config_version: int = 1
    frame_reference: str
    track_id: Optional[str] = None
    observation_references: List[str]
    detection_model_version: str
    embedding_model_version: str
    embedding_fingerprint: str
    candidate_matches: List[ProvenanceCandidateResponse]
    decision_tier: str
    selected_identity: str
    confidence: float
    decision_timestamp: datetime
    sync_event_id: Optional[str] = None
    cloud_record_id: Optional[str] = None
    provenance_chain_hash: str
    clock_source: Optional[str] = "edge_pc"
    clock_skew_seconds: Optional[float] = 0.0
    stages: List[ProvenanceStageResponse]

    @field_serializer('decision_timestamp', when_used='always')
    def serialize_ist_decision_timestamp(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class ProvenanceRetentionRequest(BaseModel):
    max_retention_days: int = 30


class ProvenanceRetentionResponse(BaseModel):
    purged_records_count: int
    retained_records_count: int
    cutoff_timestamp: datetime

    @field_serializer('cutoff_timestamp', when_used='always')
    def serialize_ist_cutoff(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class BiometricRetentionRequest(BaseModel):
    retention_days: Optional[int] = None
    preserve_flagged_alerts: bool = True


class BiometricRetentionResponse(BaseModel):
    purged_face_crops_count: int
    retained_face_crops_count: int
    purged_provenance_count: int
    cutoff_timestamp: Optional[datetime] = None
    retention_days: int
    preserve_flagged_alerts: bool

    @field_serializer('cutoff_timestamp', when_used='always')
    def serialize_ist_cutoff(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class BiometricRetentionStatusResponse(BaseModel):
    retention_days: int
    is_enabled: bool
    worker_interval_seconds: int
    cutoff_timestamp: Optional[datetime] = None
    total_detections: int
    detections_with_face_crops: int

    @field_serializer('cutoff_timestamp', when_used='always')
    def serialize_ist_cutoff(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None
    face_crops_eligible_for_purge: int
    preserved_alert_face_crops: int
    enrolled_profiles_protected: int




class MovementNetworkResponse(BaseModel):
    edges: List[MovementEdgeResponse]


# ==================== Footfall ====================

class FootfallBucketResponse(BaseModel):
    hour: str
    detections: int
    recognized: int
    unknown: int


# ==================== Demographics ====================

class DemographicSliceResponse(BaseModel):
    label: str
    value: int


# ==================== System KPIs (Full frontend shape) ====================

class SystemKpisFullResponse(BaseModel):
    connectedCameras: int
    totalCameras: int
    detectionsToday: int
    activeAlerts: int
    systemHealth: str
    gpuLoad: float
    cpuLoad: float
    avgLatencyMs: float


# ==================== Forensic Match (Full frontend shape) ====================

class ForensicMatchFullResponse(BaseModel):
    profileId: str
    profileName: str
    role: str
    cosineSimilarity: float
    lastSeen: Optional[datetime]
    cameraName: Optional[str]
    avatarTone: str


# ==================== Attendance (Full frontend shape) ====================

class AttendanceRecordFullResponse(BaseModel):
    profileId: str
    profileName: str
    role: str
    department: Optional[str]
    checkIn: Optional[datetime]
    checkOut: Optional[datetime]
    totalSightings: int
    avatarTone: str

    @field_serializer('checkIn', 'checkOut', when_used='always')
    def serialize_ist_attendance_full_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


# ==================== Alert Acknowledge ====================

class AlertAcknowledgeRequest(BaseModel):
    acknowledged: bool = True


# ==================== Profile Merge ====================

class ProfileMergeRequest(BaseModel):
    profileAId: str
    profileBId: str
    keepProfile: Optional[str] = None
    keepProfileId: Optional[str] = None
    deleteMerged: Optional[bool] = True


# ==================== Profile Create ====================

class ProfileCreateRequest(BaseModel):
    name: str
    role: Optional[str] = "visitor"
    department: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = "unknown"
    notes: Optional[str] = None


# ==================== User Management (RBAC) ====================

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    username: str
    full_name: Optional[str] = None
    role: str
    is_active: bool
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None

    @field_serializer("created_at", "last_login", when_used="always")
    def serialize_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class UserCreateRequest(BaseModel):
    username: str
    password: str
    full_name: Optional[str] = None
    role: Optional[str] = "viewer"
    is_active: Optional[bool] = True


class UserUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    password: Optional[str] = None
    role: Optional[str] = None
    is_active: Optional[bool] = None


# ==================== Audit Ledger ====================

class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    timestamp: datetime
    user_id: Optional[str] = None
    username: str
    role: Optional[str] = None
    action: str
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    client_ip: Optional[str] = None
    details: Optional[str] = None

    @field_serializer("timestamp", when_used="always")
    def serialize_timestamp(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


# ==================== Edge Device Scoped Keys ====================

class DeviceApiKeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    key_prefix: str
    allowed_cameras: Optional[str] = None
    is_active: bool
    created_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None

    @field_serializer("created_at", "last_used_at", when_used="always")
    def serialize_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


class DeviceApiKeyCreateRequest(BaseModel):
    name: str
    allowed_cameras: Optional[List[str]] = None


class DeviceApiKeyCreatedResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    key: str  # Plaintext key - returned ONLY once
    key_prefix: str
    allowed_cameras: Optional[str] = None
    is_active: bool
    created_at: Optional[datetime] = None

    @field_serializer("created_at", when_used="always")
    def serialize_dates(self, v: Optional[datetime]):
        return to_ist_iso(v) if v is not None else None


# ==================== Subject Intelligence & Behavioral Analytics ====================

class DailyPunchResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    date: str
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    dwell_seconds: int = 0
    sightings_count: int = 0
    cameras: List[str] = Field(default_factory=list)


class ShiftBreakdownResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    morning_shift_a: int = 0      # 06:00 - 13:59
    afternoon_shift_b: int = 0    # 14:00 - 21:59
    night_shift_c: int = 0        # 22:00 - 05:59
    morning_percentage: float = 0.0
    afternoon_percentage: float = 0.0
    night_percentage: float = 0.0


class ObservedCameraStat(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    camera_id: str
    camera_name: str
    count: int = 0
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None


class SubjectVectorMatch(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    name: str
    similarity: float
    role: str
    is_profile: bool = False


class SubjectIntelligenceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    subject_id: str
    display_name: str
    status: str                                      # 'unregistered' or 'profile'
    total_sightings: int
    active_days_count: int
    active_dates: List[str] = Field(default_factory=list)
    global_first_seen: Optional[str] = None
    global_last_seen: Optional[str] = None
    presence_span_hours: float = 0.0
    average_daily_dwell_minutes: float = 0.0
    
    shift_breakdown: ShiftBreakdownResponse
    hourly_frequency: List[int] = Field(default_factory=list)  # 24 integers (0 to 23 hours)
    daily_punches: List[DailyPunchResponse] = Field(default_factory=list)
    observed_cameras: List[ObservedCameraStat] = Field(default_factory=list)
    
    exemplar_face_image: Optional[str] = None        # Base64 JPEG
    exemplar_quality: Optional[float] = None
    exemplar_timestamp: Optional[str] = None
    exemplar_camera_id: Optional[str] = None
    
    candidate_vector_matches: List[SubjectVectorMatch] = Field(default_factory=list)


class TemporalAnomalyEvent(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    detection_id: str
    subject_id: Optional[str] = None
    subject_name: str
    timestamp: str
    camera_id: str
    camera_name: str
    hour_of_day: int
    anomaly_reason: str
    quality_score: Optional[float] = None
    face_image: Optional[str] = None
