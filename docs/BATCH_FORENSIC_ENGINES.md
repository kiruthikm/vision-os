# Batch Forensic Engines (Engine v1 and Engine v2)

> Moved out of the top-level README so the landing page stays short. Content is unchanged except one correction:
> the original text named Ultralytics YOLOv8-pose, but the current runtime uses YOLOX-S (person detection) and
> RTMPose-S (17-keypoint pose), both Apache-2.0, with no `ultralytics` or `torch` packages (see [MODEL_COMPLIANCE.md](MODEL_COMPLIANCE.md)).
> For the live platform architecture see [ARCHITECTURE.md](ARCHITECTURE.md).

## High-Throughput 3K Surveillance Audit Engine

For forensic ingestion of continuous multi-day 3K surveillance footage (30 unbroken days of 3K HEVC @ 30 FPS, 998 clips, ~954 GB), the platform incorporates two high-throughput processing architectures:

### Engine v2: Computer Vision HOI Keypoint Fusion System
Engine v2 (engine_v2/) is our second-generation forensic surveillance engine designed specifically to eliminate bounding-box limitations on critical plant assets. Using 17-keypoint RTMPose-S skeletal tracking (with YOLOX-S person detection) and sub-pixel Euclidean distance metrics from operator wrists to equipment zones, Engine v2 achieves **100% ground-truth recovery** of micro-switch toggles, automated cross-chunk FFmpeg video stitching, and multi-zone operational session clustering.

- **Architecture Specification:** [docs/ENGINE_V2_ARCHITECTURE_SPECIFICATION.md](ENGINE_V2_ARCHITECTURE_SPECIFICATION.md)
- **Regression Testing & Precision Audit:** [docs/06_REGRESSION_TESTING_AND_GLOBAL_CALIBRATION_AUDIT.md](06_REGRESSION_TESTING_AND_GLOBAL_CALIBRATION_AUDIT.md)
- **JarvisLabs Cloud GPU 30-Day Execution Guide:** [docs/JARVISLABS_30DAY_EXECUTION_GUIDE.md](JARVISLABS_30DAY_EXECUTION_GUIDE.md)
- **Security Audit & Engine v2 Changelog:** [docs/ENGINE_V2_AND_SECURITY_AUDIT_CHANGELOG.md](ENGINE_V2_AND_SECURITY_AUDIT_CHANGELOG.md)

#### Running Engine v2:
```bash
# Audit a single day (e.g. Day 25)
python -m engine_v2.run_engine_v2 --day 25

# Audit morning operational window (06:00 to 12:30)
python -m engine_v2.run_engine_v2 --day 25 --hours 6 13

# Production batch processing across all 30 days
python -m engine_v2.run_engine_v2 --all-days --workers 4

# Run the 4-tier automated surveillance regression test suite
python scripts/run_surveillance_regression_test.py

# Extract targeted incident clips from archive footage
python scripts/extract_day05_clips.py
```


### Cloud GPU Production Execution (JarvisLabs 30-Day Batch Runner)
For rapid multi-day processing on dedicated NVIDIA Cloud GPUs (RTX 4090 / A5000 / A6000), use the automated JarvisLabs orchestrator:

```bash
# 1. Automated cloud environment provisioning
bash scripts/setup_jarvislabs.sh

# 2. Run both Engine 1 and Engine 2 across all 30 days
python3 scripts/run_30day_jarvislabs.py --engine all --days 1-30 --cctv-dir /workspace/cctv --workers 4

# 3. Run Engine 2 only (HOI Computer Vision & Switch Incident Recovery)
python3 scripts/run_30day_jarvislabs.py --engine 2 --days 1-30 --cctv-dir /workspace/cctv

# 4. Run Engine 1 only (Face Vectorization & Persona Clustering)
python3 scripts/run_30day_jarvislabs.py --engine 1 --days 1-30 --workers 4

# 5. Long-running overnight execution with automatic instance shutdown
python3 scripts/run_30day_jarvislabs.py --engine all --days 1-30 --cctv-dir /workspace/cctv --auto-shutdown
```

### Engine v1: 4-Stage Distributed Pipeline (Legacy Baseline)
For forensic ingestion of continuous multi-day 3K surveillance footage (30 unbroken days of 3K HEVC @ 30 FPS, 998 clips, ~954 GB), the platform incorporates a 4-stage distributed processing pipeline:

```text
[Master 3K CCTV Footage (<archive-path>)] (Read-Only :ro)
               │
               ▼  (Direct Sequential Stream @ 45 MB/s)
[Stage 1: Hardware Sentry + Sniper Engine]
   ├── Hardware Sentry (Intel Iris Xe d3d11va + HEVC I-frame skipping)
   │     • Scans Doorway Choke-point [1250, 120, 1550, 380] at 115x real-time (22s / 45-min clip)
   │     • Filters IR sensor noise with calibrated human threshold (>1,000 px)
   │     • Skips 100% of unoccupied clips with zero disk writes
   └── Lossless Perimeter Sniper
         • Buffers active sessions: [-15s, +300s] with clip-boundary carry-over
         • Extracts 1:1 lossless perimeter crops [295, 20, 1490, 780] at 1 FPS
         • Compresses 31.8 GB/day of raw video into ~2.7 GB lossless candidate crops
               │
               ▼  (Lightweight tarball upload < 2 mins)
[Stage 2: Cloud GPU Vectorization (JarvisLabs RTX 5000 / A5000)]
   • Runs GPU-accelerated face detection and embedding extraction via ONNX Runtime / TensorRT
   • Computes forensic face sharpness & quality scores (0-100%)
   • Streams normalized unit vectors directly into PostgreSQL detections table
               │
               ▼  (Local Database Query)
[Stage 3: Spatial Behavior & Zone Collision Auditing]
   • DBSCAN / Cosine-distance clustering of tracklets into persistent identities (SUBJ-01 to SUBJ-XX)
   • Strict spatial polygon collision auditing against calibrated plant equipment:
       - Multiport Valves: [755, 220, 985, 360]
       - Ultimate Power Switch: [998, 155, 1090, 265]
       - RO Skid Controls: [945, 345, 1210, 510]
   • Auto-trims lossless 3K MP4 evidence clips for any equipment interactions
               │
               ▼
[Stage 4: Signed Executive Audit Dossier Compilation]
   • Compiles comprehensive PDF Surveillance Audit Dossier with cryptographic SHA-256 evidence hashes
   • Strict forensic objectivity: unassigned subjects cataloged strictly as Pending Identification
```

### Running the Surveillance Pipeline
```bash
# Stage 1: Hardware-accelerated candidate extraction (Days 1 to 10)
python scripts/stage1_sentry_sniper_pipeline.py --start-day 1 --end-day 10

# Stage 2: Cloud GPU vectorization
python scripts/stage2_cloud_worker.py --manifest ./data/stage1_candidates/day_01/manifest.json

# Validate ground-truth recall against PostgreSQL
python scripts/test_stage1_recall.py
```
