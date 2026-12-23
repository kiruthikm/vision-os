<p align="center">
  <img src="docs/assets/banner.svg" alt="Sentinel Vision OS: real-time CCTV intelligence" width="100%">
</p>

<p align="center">
  <a href="https://github.com/kiruthikm/vision-os/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/kiruthikm/vision-os/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js 16" src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white">
  <img alt="PostgreSQL 16 with pgvector" src="https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="OpenVINO and ONNX Runtime" src="https://img.shields.io/badge/inference-OpenVINO%20%7C%20ONNX%20Runtime-0071C5">
  <img alt="Docker Compose" src="https://img.shields.io/badge/deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#security-and-privacy">Security</a>
</p>

---

## Overview

**Sentinel Vision OS** turns CCTV streams into searchable, auditable intelligence. It watches live RTSP cameras,
recognises people, checks PPE compliance, tracks attendance and asset movement, and lets investigators search every
recorded detection by face. It runs on one on-site PC or on a cloud VM, on CPU, NVIDIA GPU or Intel graphics.

| Capability | What it does |
| :--- | :--- |
| **Live camera wall** | Each camera is pulled once by a go2rtc relay and played in the browser as compressed video over an authenticated WebSocket. |
| **Face recognition** | OpenVINO Open Model Zoo detection and re-identification embeddings, with YuNet / SFace as fallback. Multi-frame confirmation stops names flickering to "Unknown". Unknown people are grouped for review, naming and merging. |
| **Forensic search** | Upload a photo and search every recorded detection with pgvector (HNSW index, cosine distance). A movement view follows a person across cameras. |
| **PPE compliance** | Helmet and vest are checked per tracked person, only where a rule requires them for that camera and zone. Violations raise alerts. |
| **Attendance** | Doorway tripwire counting in and out, with loitering suppression and exit-identity inheritance. |
| **Asset flow** | Anchors stationary assets and tracks how long they dwell, freezing state while a worker occludes them. |
| **Hazard shield** | Small-pest and perimeter hazard detection with a temporal confirmation gate. |
| **Anti-spoofing** | Server-side liveness checks on face crops. A spoof alert needs corroborating evidence, which cuts false alarms on washed-out cameras. |
| **Camera health** | Heartbeats and "feed lost" alerts for every camera that should be streaming. |
| **Video audit** | Finds gaps in recorded footage, builds chain-of-custody manifests, and ingests offline footage in batches. |
| **Offline-first edge** | Edge nodes buffer events in a local SQLite ledger and sync idempotently when the network returns. |
| **Governance** | Admin, operator and viewer roles, an audit log, scoped edge-device API keys and biometric data retention. |

The dashboard has tabs for Alerts, Analytics, Attendance, Asset Flow, CCTV Persons, Forensic search, Hazard Shield,
Operational Visits, Profiles, Vision Layers, ROI Studio and System.

---

## Architecture

```mermaid
flowchart LR
    subgraph SITE["On site"]
        CAM[["IP cameras / DVR<br/>RTSP"]]
        EDGE["Edge node, optional<br/>facial_recognition/<br/>SQLite event ledger"]
    end

    subgraph SRV["Server: Docker Compose"]
        direction TB
        CADDY["Caddy<br/>HTTPS reverse proxy"]
        RELAY["go2rtc relay<br/>one pull per camera"]
        API["FastAPI backend<br/>REST · WebSockets · AI workers"]
        ENG["engine_v2<br/>pose · PPE · tracking · rules"]
        WEB["Next.js dashboard"]
        DB[("PostgreSQL 16<br/>+ pgvector")]
        REDIS[("Redis<br/>WebSocket fan-out")]
    end

    USER(["Operators<br/>browser"])

    CAM -->|"RTSP"| RELAY
    CAM -->|"RTSP"| EDGE
    RELAY -->|"RTSP copy"| API
    API --- ENG
    API <--> DB
    API <--> REDIS
    EDGE -->|"events · HTTPS + API key"| CADDY
    USER -->|"HTTPS"| CADDY
    CADDY -->|"/api · /ws"| API
    CADDY -->|"/"| WEB
```

### Detection pipeline

Every AI scan of a live camera follows the same path ([`backend/rtsp_stream_manager.py`](backend/rtsp_stream_manager.py),
[`engine_v2/person_stage.py`](engine_v2/person_stage.py)). The person stage runs first, and the face stage then looks
for faces inside the people it found.

```mermaid
flowchart TD
    FR["Camera frame<br/>from the relay"] --> MG{"Motion gate and<br/>scan scheduler"}
    MG -->|"skip"| KEEP["Keep last overlay"]
    MG -->|"scan"| PS

    subgraph PERSON["Person stage · engine_v2"]
        direction TB
        PS["Pose model<br/>RTMPose-S, tiled for small people"] --> TR["Tracker<br/>stable ids, static look-alike filter"]
        TR --> PPE["PPE verdict per track<br/>helmet and vest on keypoint crops"]
    end

    subgraph FACE["Face stage"]
        direction TB
        FD["Face detection<br/>inside person boxes, full frame if none"] --> EM["Embedding and gallery match"]
        EM --> SI["Multi-frame identity confirmation"]
    end

    TR --> FD
    PPE --> RL["Vision layers and rules<br/>zones, required objects"]
    SI --> EVT
    RL --> EVT["Detections and alerts"]
    EVT --> PG[("PostgreSQL")]
    EVT --> WS["WebSocket push<br/>alerts · cameras · KPIs"]
```

### Live video path

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant C as Caddy
    participant A as FastAPI backend
    participant R as go2rtc relay
    participant D as Camera / DVR

    R->>D: Pull the stream once (RTSP)
    B->>C: Open /ws/live/{camera_id}
    C->>A: Proxy the WebSocket
    A->>A: Check the login
    A->>R: Request that camera's stream
    R-->>A: Compressed fMP4 video
    A-->>B: fMP4 segments over the WebSocket
    Note over B: Played with Media Source Extensions
```

The relay is optional (`STREAM_RELAY_URL`). Its API and RTSP ports stay on the private Docker network because they
carry camera passwords. More diagrams (deployment topology, edge sync, data model, CI) are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Quick start

### Production on any Docker host

```bash
git clone https://github.com/kiruthikm/vision-os.git && cd vision-os

cp .env.production.example .env   # fill in SECRET_KEY, EDGE_API_KEY, ADMIN_PASSWORD, POSTGRES_PASSWORD
python scripts/preflight.py       # refuses placeholders and weak secrets

docker compose -f docker-compose.prod.yml --env-file .env up -d --build
```

Open `https://<PUBLIC_HOST>` (default `https://localhost`), sign in as `admin` with `ADMIN_PASSWORD`, and add your
cameras in the dashboard. Any RTSP URL works. Only Caddy publishes ports; everything else stays on the private network.

> **Model weights are not stored in git.** Copy the `models/` folder from your build machine, then run
> `python scripts/preflight.py`, which checks every file against [`deploy/models.sha256`](deploy/models.sha256).
> Sources and licences are listed in [`models/README.md`](models/README.md).

### Single-PC pilot stack

```bash
cp .env.example .env              # set the required secrets, see Configuration
docker compose up -d --build      # Postgres, Redis, backend :1223, dashboard :3000, detector
python scripts/smoke_test.py      # 12-check end-to-end test against the running stack
```

### Run from source

```bash
# Backend (Python 3.11+)
pip install -r backend/requirements.txt
cd backend && python -m uvicorn main:app --reload --port 1223

# Dashboard (Node 20+, pnpm)
cd facial-recognition-dashboard && pnpm install && pnpm dev

# Edge runner on Windows (CPU)
.\scripts\run-cpu.ps1 -Setup      # first run
.\scripts\run-cpu.ps1
```

The OpenAPI documentation is served at `/docs` on the backend unless `ENVIRONMENT=production` or `API_DOCS_DISABLED`
is set.

---

## Configuration

Only the secrets are required. Everything else has a working default. Generate each secret separately with
`python3 -c "import secrets; print(secrets.token_urlsafe(48))"`.

| Variable | Required | Purpose |
| :--- | :---: | :--- |
| `SECRET_KEY` (or `JWT_SECRET`) | yes | Signs login tokens. |
| `EDGE_API_KEY` | yes | Key edge devices use to send events. Admins can also issue scoped per-device keys. |
| `ADMIN_PASSWORD` | yes | Password of the root admin (12+ characters). Use named accounts for day-to-day work. |
| `POSTGRES_PASSWORD` | yes\* | Password of the bundled pgvector database. \*Not needed if you set `DATABASE_URL`. |
| `DATABASE_URL` | no | Use your own PostgreSQL (pgvector enabled) and remove `localdb` from `COMPOSE_PROFILES`. |
| `PUBLIC_HOST` | no | Name or IP people type in the browser. A DNS name gets a Let's Encrypt certificate. |
| `FACE_CROP_KEY` | no | Encrypts stored enrolment face crops. Back it up: a lost key makes the crops unreadable. |
| `DETECTION_IMAGE_RETENTION_DAYS` | no | Days to keep detection face crops (default `30`). |
| `RTSP_MAX_CONCURRENT_AI` | no | Camera frames analysed at the same time (default `2`; `3` measured well on 8 vCPU). |
| `STREAM_RELAY_URL` | no | go2rtc relay address (default `http://relay:1984` in the production stack). |
| `DVR_IP`, `DVR_USERNAME`, `DVR_PASSWORD`, … | no | Bootstrap cameras from a DVR or NVR instead of adding them in the dashboard. |

The full list is in [`.env.example`](.env.example) and [`.env.production.example`](.env.production.example). **Never
commit the real `.env`.**

---

## Technology

| Layer | Stack |
| :--- | :--- |
| **Dashboard** | Next.js 16, React 19, TypeScript 5.7, Tailwind CSS 4, TanStack Query 5, Recharts, Zod, Playwright |
| **Backend** | Python 3.11, FastAPI, SQLAlchemy 2, Alembic, WebSockets, Uvicorn |
| **Vision** | OpenVINO, ONNX Runtime (CPU or CUDA), OpenCV, FFmpeg |
| **Models** | YOLOX-S (people), RTMPose-S (pose), RF-DETR Small and a DINOv2-small head classifier (PPE), OpenVINO `face-detection-0204/0205` and `face-reidentification-retail-0095`, YuNet and SFace (fallback) |
| **Data** | PostgreSQL 16 with pgvector (HNSW), Redis 7, SQLite (edge ledger) |
| **Infrastructure** | Docker Compose, Caddy 2, go2rtc 1.10, GitHub Actions |

All runtime models use Apache-2.0 or MIT weights. Status and open items are tracked in
[docs/MODEL_COMPLIANCE.md](docs/MODEL_COMPLIANCE.md).

---

## Repository layout

```text
.
├── backend/                       FastAPI service, RTSP workers, Alembic migrations, tests
├── engine_v2/                     Vision engine: pose, PPE, tracking, zone rules, hazard shield
├── facial_recognition/            Edge pipeline: capture, recognition, offline ledger, sync
├── facial-recognition-dashboard/  Next.js operator dashboard
├── deploy/                        Caddy and go2rtc config, model checksums, seed configuration
├── docs/                          Architecture, deployment and compliance documentation
├── models/                        Model inventory and licences (weights fetched separately)
├── scripts/                       Preflight, smoke test, camera import, backups, batch audits
├── docker-compose.yml             Single-PC pilot stack
├── docker-compose.prod.yml        Production stack: Caddy, relay, backend, dashboard, Postgres, Redis
└── .github/workflows/ci.yml       CI pipeline
```

---

## Testing

```bash
PYTHONPATH=backend:. pytest backend/tests -q   # backend (needs SECRET_KEY and EDGE_API_KEY set, see CI)

cd facial-recognition-dashboard
pnpm exec tsc --noEmit && pnpm run lint        # type-check and lint
pnpm test:unit                                 # unit tests
E2E_PASSWORD=... pnpm test:e2e                 # Playwright smoke test (needs a running stack)
```

CI runs a security audit, backend lint and tests, a frontend lint and build, and a Compose validation on every push
and pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Security and privacy

Sentinel Vision OS processes **biometric data**. Treat every deployment accordingly.

- **Access control:** JWT login with `admin`, `operator` and `viewer` roles; security-relevant actions are written to an
  audit log; edge devices authenticate with scoped API keys.
- **Network:** in production only Caddy is published, with HSTS and other security headers. The database, Redis and the
  relay are never exposed.
- **Data retention:** detection face crops are purged after 30 days by default; enrolment crops can be encrypted at
  rest with `FACE_CROP_KEY`.
- **Never commit footage, face crops, enrolment images, databases or credentials** (see `.gitignore`). Keep such
  material in private storage.

To report a vulnerability, follow [SECURITY.md](SECURITY.md). Please do not open a public issue.

---

## Documentation

| Topic | Read |
| :--- | :--- |
| **Start here** | [Quick start](docs/QUICKSTART.md) · [Get started](GET_STARTED.md) · [Developer guide](docs/DEVELOPER_GUIDE.md) |
| **Deploy** | [Deployment](docs/DEPLOYMENT.md) · [Deployment guide](docs/DEPLOYMENT_GUIDE.md) · [Pilot runbook](docs/PILOT_RUNBOOK.md) · [Offline client POC](docs/CLIENT_POC_OFFLINE_GUIDE.md) |
| **Integrate** | [Integration guide](docs/INTEGRATION_GUIDE.md) (cameras, NVRs, RTSP, auth) |
| **Architecture** | [Architecture](docs/ARCHITECTURE.md) · [Engine v2 specification](docs/ENGINE_V2_ARCHITECTURE_SPECIFICATION.md) · [Runtime controller](docs/runtime-controller.md) · [Runtime sync](docs/runtime-sync.md) |
| **Data integrity** | [Deterministic event IDs](docs/DETERMINISTIC_EVENT_ID.md) · [Idempotent ingestion](docs/idempotent-ingestion.md) · [Integrity model](docs/integrity-model.md) · [Provenance tracking](docs/provenance-tracking.md) · [Version auditability](docs/version-auditability.md) |
| **Identity** | [Track identity fusion](docs/track_identity_fusion.md) · [Adaptive quality pipeline](docs/adaptive_quality_pipeline.md) |
| **Compliance** | [Model compliance](docs/MODEL_COMPLIANCE.md) · [Model inventory](models/README.md) |
| **Batch forensics** | [Batch forensic engines](docs/BATCH_FORENSIC_ENGINES.md) · [Engine v2 changelog](docs/ENGINE_V2_AND_SECURITY_AUDIT_CHANGELOG.md) · [30-day cloud GPU guide](docs/JARVISLABS_30DAY_EXECUTION_GUIDE.md) |
| **Plans** | [Detection optimization](docs/DETECTION_OPTIMIZATION_PLAN.md) · [Smooth live view](docs/SMOOTH_LIVE_VIEW_PLAN.md) (both proposed) |

---

## Status

A pilot release is tagged `pilot-2026-12-10`. Model licence review has open items on training-data provenance (see
[docs/MODEL_COMPLIANCE.md](docs/MODEL_COMPLIANCE.md)) that must be closed before a customer freeze.

## License

No open-source licence is granted. All rights are reserved by the project owner unless a `LICENSE` file says
otherwise. Third-party models keep their own licences, listed in [models/README.md](models/README.md).

<p align="center">
  <br>
  <img src="assets/thoorigai_logo.jpg" alt="ThoorigAI Infotech" height="56"><br>
  <sub>Built by ThoorigAI Infotech</sub>
</p>
