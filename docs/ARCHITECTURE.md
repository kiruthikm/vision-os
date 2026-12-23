# Architecture

How Sentinel Vision OS is put together, from camera to dashboard. The README has the one-page overview and the
detection pipeline; this page goes deeper on deployment, data flow and the data model.

**Contents:** [Component map](#component-map) · [Deployment topology](#deployment-topology) ·
[Edge-to-cloud event sync](#edge-to-cloud-event-sync) · [Data model](#data-model) ·
[Extending detection](#extending-detection-without-code-changes) · [Data lifecycle](#data-lifecycle) ·
[CI pipeline](#ci-pipeline)

---

## Component map

| Area | Path | Responsibility |
| :--- | :--- | :--- |
| API and workers | [`backend/`](../backend) | FastAPI service: auth and roles, REST and WebSocket API, RTSP workers, Alembic migrations |
| Vision engine | [`engine_v2/`](../engine_v2) | Pose, person tracking, PPE, zone rules, attendance, asset flow, hazard shield, evidence retention |
| Edge pipeline | [`facial_recognition/`](../facial_recognition) | Capture, face detection and recognition, offline event ledger, sync to the backend |
| Dashboard | [`facial-recognition-dashboard/`](../facial-recognition-dashboard) | Next.js operator UI: live wall, alerts, analytics, forensic search, configuration |
| Deployment | [`deploy/`](../deploy), `docker-compose*.yml` | Caddy and go2rtc config, model checksums, seed configuration, Compose stacks |
| Tooling | [`scripts/`](../scripts) | Preflight checks, smoke test, camera import, backups, batch audits |
| Models | [`models/`](../models) | Model inventory and licences (weights are fetched separately) |

---

## Deployment topology

The production stack ([`docker-compose.prod.yml`](../docker-compose.prod.yml)) publishes **only Caddy**. Everything
else lives on a private Docker network, including the relay, whose API lists camera URLs with their passwords.

```mermaid
flowchart TB
    USERS(["Operators<br/>browser"]) -->|"HTTPS 443 / HTTP 80"| CADDY
    EDGE(["Remote edge nodes<br/>optional"]) -->|"HTTPS + device API key"| CADDY

    subgraph NET["Private Docker network"]
        direction TB
        CADDY["Caddy 2<br/>TLS, security headers"]
        FE["Next.js dashboard<br/>:3000"]
        BE["FastAPI backend<br/>:1223"]
        PG[("PostgreSQL 16 + pgvector<br/>profile: localdb")]
        RD[("Redis 7<br/>WebSocket fan-out")]
        RELAY["go2rtc relay 1.10<br/>API :1984 · RTSP :8554"]

        CADDY -->|"/"| FE
        CADDY -->|"/api · /ws"| BE
        FE -. "server-side calls" .-> BE
        BE --> PG
        BE --> RD
        BE --> RELAY
    end

    CAMS[["IP cameras / DVR"]] -->|"RTSP"| RELAY
```

| Detail | Behaviour |
| :--- | :--- |
| TLS | A DNS name in `PUBLIC_HOST` gets a Let's Encrypt certificate; an IP or `localhost` gets one from Caddy's own CA. |
| Database | The bundled pgvector container (`COMPOSE_PROFILES=localdb`), or any PostgreSQL with pgvector via `DATABASE_URL`. |
| Same origin | The dashboard and API share one origin, so the frontend image has no host name baked in. |
| Runtime config | Camera tuning, detector flags and rules live in a named volume, seeded once from [`deploy/config`](../deploy/config). |
| Logs | Container logs are size-capped (20 MB × 5 files per service). |
| Persistent volumes | `pgdata`, `appdata`, `facedata`, `evidence`, `reports`, `ledger`, `caddy_data`, `caddy_config` |

The single-PC pilot stack ([`docker-compose.yml`](../docker-compose.yml)) runs the same services with host bind mounts
plus a `detector` container, and is meant for one machine rather than a server.

---

## Edge-to-cloud event sync

Edge nodes keep working when the network drops. Delivery is **at least once**, and the backend makes the database
effect **exactly once**. Details: [idempotent-ingestion.md](idempotent-ingestion.md) and
[DETERMINISTIC_EVENT_ID.md](DETERMINISTIC_EVENT_ID.md).

```mermaid
sequenceDiagram
    autonumber
    participant E as Edge node
    participant L as SQLite ledger (WAL)
    participant A as Backend API
    participant P as PostgreSQL

    E->>L: Record event atomically<br/>sequence number + SHA-256 event id
    L-->>E: Committed
    E->>A: POST /api/detections (or /batch)<br/>device API key
    A->>P: INSERT, event_id is UNIQUE
    alt New event
        P-->>A: Inserted
        A-->>E: 2xx, inserted = true
    else Duplicate event_id
        P-->>A: IntegrityError, existing row fetched
        A-->>E: 2xx, inserted = false
    end
    E->>L: Mark event synced

    Note over E,A: Network down or non-2xx reply:<br/>the event stays queued and is retried with<br/>exponential backoff. Retrying is always safe.
```

An edge node that has been offline can also compare its ledger with the backend through
`POST /api/detections/reconcile`.

---

## Data model

The tables behind identity, detections, alerts and spatial telemetry. Users, audit logs and device API keys sit
outside this graph (`users`, `audit_logs`, `device_api_keys`). Schema source:
[`backend/models.py`](../backend/models.py).

```mermaid
erDiagram
    CAMERAS ||--o{ DETECTIONS : captures
    PROFILES |o--o{ DETECTIONS : "identified as"
    UNREGISTERED_SUBJECTS |o--o{ DETECTIONS : "grouped as"
    PROFILES ||--o{ EMBEDDINGS : has
    PROFILES ||--o{ ENROLLMENT_FACES : "enrolled with"
    DETECTIONS |o--o{ ALERTS : raises
    CAMERAS ||--o{ ALERTS : "source of"
    DETECTIONS ||--o| EVENT_PROVENANCES : records
    CAMERAS ||--o{ CAMERA_ASSET_ZONES : defines
    CAMERAS ||--o{ CAMERA_TOPOLOGY_EDGES : "linked from or to"
    CAMERAS ||--o{ TELEMETRY_SESSIONS : produces
    PROFILES |o--o{ TELEMETRY_SESSIONS : "matched operator"
    TELEMETRY_SESSIONS ||--o{ TELEMETRY_ATOMS : contains
    TELEMETRY_SESSIONS ||--o{ EVENT_EVIDENCE : "backed by"

    CAMERAS {
        string id PK
        string name
        string zone
        string rtsp_url
        string status
    }
    PROFILES {
        string id PK
        string name
        string role
        string department
        string embedding_status
    }
    EMBEDDINGS {
        string id PK
        string profile_id FK
        vector vector
        string model_version
    }
    DETECTIONS {
        string id PK
        string event_id UK
        string camera_id FK
        string profile_id FK
        datetime timestamp
        float confidence
        bool ppe_compliant
    }
    ALERTS {
        string id PK
        string detection_id FK
        string camera_id FK
        string severity
        string reason
        bool acknowledged
    }
    UNREGISTERED_SUBJECTS {
        string id PK
        string display_name
        string status
    }
    CAMERA_ASSET_ZONES {
        string id PK
        string camera_id FK
        string zone_type
        json normalized_polygon
    }
    TELEMETRY_SESSIONS {
        string id PK
        string camera_id FK
        string session_type
        float duration_sec
        string matched_operator_id FK
    }
```

Face embeddings are searched with pgvector HNSW indexes using cosine distance (`<=>`).

---

## Extending detection without code changes

Detection layers (PPE today; fire and smoke, vehicles, distraction and pest are supported by the registry) and the
rules that use them are configuration, not code:

| File | Purpose |
| :--- | :--- |
| `backend/data/vision_detectors.json` | Which detector layers are enabled |
| `backend/data/vision_rules.json` | Rules such as `REQUIRED_OBJECTS`, scoped to a camera and zone |
| `backend/data/camera_profiles.json` | Per-camera tuning |

PPE is only evaluated where the `ppe_safety` layer is enabled **and** at least one enabled rule covers the camera and
zone. Layers and rules can also be managed through the dashboard (Vision Layers tab) and the `/api/vision-layers`
router. In the Docker stack these files live in a named volume, seeded from [`deploy/config`](../deploy/config).

---

## Data lifecycle

| Data | Handling |
| :--- | :--- |
| Detection face crops | Purged after `DETECTION_IMAGE_RETENTION_DAYS` (default **30**) by the retention worker |
| Enrolment face crops | Optionally encrypted at rest with `FACE_CROP_KEY` (back the key up: losing it makes crops unreadable) |
| Evidence (engine v2) | Three tiers: a 72-hour rolling raw-video buffer, short WebP bursts plus face crops, and permanent database records with SHA-256 hashes ([`evidence_retention.py`](../engine_v2/evidence_retention.py)) |
| Edge events | Held in the local SQLite ledger until acknowledged by the backend |
| Audit trail | Security-relevant actions (logins, profile deletion, edge key changes) are written to `audit_logs`; admins read them at `/api/audit-logs` |

---

## CI pipeline

Defined in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

```mermaid
flowchart LR
    T["push · pull request<br/>manual run"] --> A["security-audit"]
    T --> B["backend-lint-and-test<br/>Python 3.11"]
    T --> C["frontend-lint-and-build<br/>Node 20"]
    T --> D["docker-compose-validate"]
    A --> G{"All jobs green<br/>and push to main?"}
    B --> G
    C --> G
    D --> G
    G -->|"yes"| H["Deploy webhooks<br/>Render / Vercel, only if configured"]
    G -->|"no"| X["Stop"]
```
