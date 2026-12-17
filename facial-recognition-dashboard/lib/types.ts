/**
 * Core data models for the SENTINEL facial-recognition operations console.
 *
 * These mirror the shape of records returned by the FastAPI / pgvector backend
 * (repo: KiruthikKumar16/facial). They are intentionally serialisable so the
 * same interfaces can be reused on both the API layer and the client.
 */

export type SystemHealth = 'green' | 'yellow' | 'red'

export type DetectionStatus = 'recognized' | 'flagged' | 'unknown'

export type ProfileRole = 'employee' | 'vip' | 'visitor' | 'blacklist' | 'watchlist'

export type EmbeddingStatus = 'indexed' | 'pending' | 'stale' | 'missing'

export type Gender = 'male' | 'female' | 'unknown'

export type CameraStatus = 'online' | 'degraded' | 'offline'

export type AgeBracket = '0-17' | '18-25' | '26-35' | '36-50' | '51-65' | '65+'

export interface Camera {
  id: string
  name: string
  zone: string
  ipAddress: string
  rtspUrl: string
  status: CameraStatus
  /** Round-trip ping to the node in milliseconds. */
  pingMs: number
  /** Per-frame inference latency in milliseconds. */
  frameLatencyMs: number
  /** Frames processed per second. */
  fps: number
  gpuLoad: number
  cpuLoad: number
  lastHeartbeat: string
  detectionsToday: number
}

export interface FaceLog {
  id: string
  cameraId: string
  cameraName: string
  timestamp: string
  status: DetectionStatus
  /** Match confidence 0-100. Null for unknown faces below threshold. */
  confidence: number
  /** Liveness / anti-spoofing score 0-100. */
  livenessScore: number
  /** Forensic face quality score 0-100. */
  qualityScore?: number | null
  profileId: string | null
  profileName: string | null
  role: ProfileRole | null
  age: number
  gender: Gender
  wearingMask: boolean
  wearingGlasses: boolean
  /** PPE: true = seen, false = missing, null/undefined = not evaluated. */
  wearingHelmet?: boolean | null
  wearingVest?: boolean | null
  ppeCompliant?: boolean | null
  safetyEquipment?: {
    required_equipment?: string[]
    equipment_detected?: string[]
    missing_equipment?: string[]
    undetermined_equipment?: string[]
    requirement?: { required?: string[]; severity?: string; rule_ids?: string[] }
  } | null
  /** Colour token used to render the synthetic face-crop swatch. */
  snapshotTone: string
  faceImage?: string | null
  source?: 'live' | 'archive'
  batchId?: string | null
  sourceVideo?: string | null
  videoElapsedSec?: number | null
}

export interface Alert {
  id: string
  logId: string
  cameraId: string
  cameraName: string
  timestamp: string
  severity: 'critical' | 'high' | 'medium'
  reason: string
  profileId: string | null
  profileName: string
  role: ProfileRole
  confidence: number
  acknowledged: boolean
  snapshotTone: string
  source?: 'live' | 'archive'
  batchId?: string | null
}

export interface CameraEpisode {
  id: string
  cameraId: string
  cameraName: string
  zone?: string
  subjectId?: string | null
  subjectName: string
  role?: ProfileRole | string
  status: DetectionStatus
  inTime: string
  outTime: string
  dwellSeconds: number
  /** Optional preformatted dwell time; the UI falls back to dwellSeconds. */
  dwellFormatted?: string
  detectionCount: number
  peakConfidence: number
  livenessScore: number
  inFaceImage?: string | null
  outFaceImage?: string | null
  direction: string
  source: 'live' | 'archive'
  batchId?: string | null
  snapshotTone: string
  isActive?: boolean
  nextCameraId?: string | null
  nextCameraName?: string | null
  transitSeconds?: number | null
  detectionIds: string[]
}

export interface ImportBatch {
  id: string
  name: string
  sourceDirectory: string
  cameraCount: number
  totalFiles: number
  totalDetections: number
  totalAlerts: number
  footageStart?: string | null
  footageEnd?: string | null
  sampleFps: number
  status: string
  createdAt: string
}

export interface UnknownCapture {
  id: string
  cameraId: string
  cameraName: string
  timestamp: string
  confidence: number
  livenessScore: number
  age: number
  gender: Gender
  snapshotTone: string
  faceImage?: string | null
}

export interface UnregisteredSubject {
  id: string
  displayName: string
  captureCount: number
  firstSeen: string
  lastSeen: string
  cameras: string[]
  bestConfidence: number
  representativeFingerprint: string
  vectorDimension: number
  eventIds: string[]
  status: string
  thumbnail?: string | null
  qualityScore?: number | null
}

export interface Profile {
  id: string
  name: string
  role: ProfileRole
  department: string
  embeddingStatus: EmbeddingStatus
  /** Number of enrolled face embeddings for this identity. */
  embeddingCount: number
  enrolledAt: string
  lastSeen: string | null
  age: number
  gender: Gender
  avatarTone: string
  notes?: string
  activeModelEmbeddingCount?: number | null
  activeModelVersion?: string | null
  needsReindexing?: boolean
}

export interface DuplicateCandidate {
  id: string
  profileA: Pick<Profile, 'id' | 'name' | 'role' | 'avatarTone'>
  profileB: Pick<Profile, 'id' | 'name' | 'role' | 'avatarTone'>
  /** Cosine similarity of the two embeddings, 0-1. */
  cosineSimilarity: number
  sharedSightings: number
}

export interface TrajectoryNode {
  cameraId: string
  cameraName: string
  zone: string
  timestamp: string
  confidence: number
  snapshotTone: string
}

export interface SubjectTrajectory {
  profileId: string | null
  profileName: string
  role: ProfileRole | null
  path: TrajectoryNode[]
  /** Sightings in the requested window; `path` holds at most the newest few thousand of them. */
  totalSightings: number
  truncated: boolean
}

export interface MovementEdge {
  fromCameraId: string
  fromCameraName: string
  toCameraId: string
  toCameraName: string
  count: number
  lastSeen: string
  averageTravelSeconds: number
}

export interface MovementNetwork {
  edges: MovementEdge[]
}

export interface ForensicMatch {
  profileId: string | null
  profileName: string
  role: ProfileRole | null
  cosineSimilarity: number
  /** Enrolled vectors for a profile, recorded sightings for an unregistered visitor. */
  embeddingsMatched: number
  lastSeen: string
  cameraName: string
  avatarTone: string
}

export interface AttendanceRecord {
  profileId: string
  profileName: string
  role: ProfileRole
  department: string
  checkIn: string
  checkOut: string
  totalSightings: number
  avatarTone: string
}

export interface FootfallBucket {
  hour: string
  detections: number
  recognized: number
  unknown: number
}

export interface DemographicSlice {
  label: string
  value: number
}

export interface SystemKpis {
  connectedCameras: number
  totalCameras: number
  detectionsToday: number
  activeAlerts: number
  systemHealth: SystemHealth
  gpuLoad: number
  cpuLoad: number
  avgLatencyMs: number
}

export interface ModelThresholds {
  recognitionConfidence: number
  livenessScore: number
  unknownFaceRetentionDays: number
  autoAlertOnBlacklist: boolean
}

export interface VersionBundle {
  detectionModelVersion: string
  embeddingModelVersion: string
  galleryVersion: number
  thresholdVersion: number
  cameraConfigVersion: number
  algorithmVersion: string
  versionBundleHash: string
  isProductionReady: boolean
  createdAt: string
}

export interface NodeHealthReport {
  nodeId: string
  hostname?: string
  status: string
  cpuPercent: number
  gpuPercent: number
  memoryPercent: number
  temperatureC?: number
  diskUsagePercent: number
  diskFreeMb: number
  cameraFps: number
  inferenceFps: number
  networkLatencyMs: number
  syncQueueLength: number
  eventBacklog: number
  recognitionLatencyMs: number
  runtimeMode: string
  frameSamplingRate: number
  syncBatchSize: number
  syncIntervalSeconds: number
  reportedAt: string
}

export interface ProvenanceCandidate {
  identity: string
  similarity: number
  rank: number
}

export interface ProvenanceStage {
  stage: string
  timestamp: string
  metadata: Record<string, unknown>
}

export interface RecognitionProvenance {
  eventId: string
  detectionId?: string
  cameraId: string
  frameReference: string
  trackId: string
  observationCount: number
  observationReferences: string[]
  detectionModelVersion: string
  embeddingModelVersion: string
  embeddingFingerprint: string
  candidateMatches: ProvenanceCandidate[]
  selectedIdentity: string
  confidence: number
  decisionTier: string
  cameraConfigVersion: number
  cloudRecordId?: string
  decisionTimestamp: string
  provenanceChainHash: string
  stages: ProvenanceStage[]
}

export interface CameraConfigProfile {
  id: string
  cameraId: string
  version: number
  detectionThreshold: number
  recognitionThreshold: number
  qualityThreshold: number
  samplingRate: number
  temporalWindow: number
  isActive: boolean
  createdAt: string
  updatedAt?: string
}

// ==================== User Management & RBAC ====================

export type UserRole = 'admin' | 'operator' | 'viewer'

export interface UserAccount {
  id: string
  username: string
  fullName?: string | null
  role: UserRole
  isActive: boolean
  createdAt?: string | null
  lastLogin?: string | null
}

export interface SecurityAuditLog {
  id: string
  timestamp: string
  userId?: string | null
  username: string
  role?: string | null
  action: string
  resourceType?: string | null
  resourceId?: string | null
  clientIp?: string | null
  details?: string | null
}

export interface DeviceApiKeyItem {
  id: string
  name: string
  keyPrefix: string
  allowedCameras?: string | null
  isActive: boolean
  createdAt?: string | null
  lastUsedAt?: string | null
}

export interface DeviceApiKeyCreated {
  id: string
  name: string
  key: string
  keyPrefix: string
  allowedCameras?: string | null
  isActive: boolean
  createdAt?: string | null
}

export interface BiometricRetentionStatus {
  retentionDays: number
  isEnabled: boolean
  workerIntervalSeconds: number
  cutoffTimestamp?: string | null
  totalDetections: number
  detectionsWithFaceCrops: number
  faceCropsEligibleForPurge: number
  preservedAlertFaceCrops: number
  enrolledProfilesProtected: number
}

export interface BiometricPurgeResult {
  purgedFaceCropsCount: number
  retainedFaceCropsCount: number
  purgedProvenanceCount: number
  cutoffTimestamp?: string | null
  retentionDays: number
  preserveFlaggedAlerts: boolean
}



// ==================== Subject Intelligence & Behavioral Analytics ====================

export interface DailyPunch {
  date: string
  first_seen?: string | null
  last_seen?: string | null
  dwell_seconds: number
  sightings_count: number
  cameras: string[]
}

export interface ShiftBreakdown {
  morning_shift_a: number
  afternoon_shift_b: number
  night_shift_c: number
  morning_percentage: number
  afternoon_percentage: number
  night_percentage: number
}

export interface ObservedCameraStat {
  camera_id: string
  camera_name: string
  count: number
  first_seen?: string | null
  last_seen?: string | null
}

export interface SubjectVectorMatch {
  id: string
  name: string
  similarity: number
  role: string
  is_profile: boolean
}

export interface SubjectIntelligence {
  subject_id: string
  display_name: string
  status: 'unregistered' | 'profile'
  total_sightings: number
  active_days_count: number
  active_dates: string[]
  global_first_seen?: string | null
  global_last_seen?: string | null
  presence_span_hours: number
  average_daily_dwell_minutes: number
  shift_breakdown: ShiftBreakdown
  hourly_frequency: number[]
  daily_punches: DailyPunch[]
  observed_cameras: ObservedCameraStat[]
  exemplar_face_image?: string | null
  exemplar_quality?: number | null
  exemplar_timestamp?: string | null
  exemplar_camera_id?: string | null
  candidate_vector_matches: SubjectVectorMatch[]
}

export interface TemporalAnomalyEvent {
  detection_id: string
  subject_id?: string | null
  subject_name: string
  timestamp: string
  camera_id: string
  camera_name: string
  hour_of_day: number
  anomaly_reason: string
  quality_score?: number | null
  face_image?: string | null
}


export interface HoiIncidentItem {
  incident_id: string
  day: number
  start_time: string
  peak_time: string
  end_time: string
  duration_sec: number
  zone_id: string
  zone_name: string
  severity: string
  interaction_type: string
  active_hand: string
  min_wrist_distance_px: number
  track_id: string
  clip_filename: string
  snapshot_filename: string
  file_size_mb?: number | null
  video_url: string
  snapshot_url: string
}


export interface PipelineJob {
  task_id: string;
  title: string;
  task_type: string;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED';
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  progress_pct: number;
  current_step: string;
  metrics: Record<string, any>;
  log_tail: string[];
  error?: string | null;
  pid?: number | null;
}

export interface PipelineJobStats {
  total_jobs: number;
  running_jobs: number;
  queued_jobs: number;
  completed_jobs: number;
  failed_jobs: number;
  cancelled_jobs: number;
}
