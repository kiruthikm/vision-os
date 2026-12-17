"""Thread-safe detection logging with offline-first SQLite ledger and CSV fallback.

Architecture:
- Primary: SQLite EventLedger (transactional, recoverable, indexed)
- Secondary: CSV export (backward compatibility, human readable)
- Sync: Background thread for async cloud transmission with retry logic

Event lifecycle:
1. Check deduplication window
2. Log event to SQLite (transactional, synchronous)
3. Queue for sync (added to sync_queue table)
4. Background worker: drain queue, POST to /api/detections
5. Mark synced/failed in database
6. Optional: periodic CSV export for offline review
"""

import csv
import os
import sys
import threading
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Any, Dict

# Add the parent directory to the system path to allow importing from backend
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from backend.config import IST
except ImportError:
    from datetime import timezone, timedelta
    IST = timezone(timedelta(hours=5, minutes=30))

try:
    from .event_ledger import EventLedger, EventLedgerMigrator
    from .network import NetworkMonitor, NetworkState
except ImportError:
    from event_ledger import EventLedger, EventLedgerMigrator
    from network import NetworkMonitor, NetworkState

logger = logging.getLogger(__name__)

# Events sent on a request of their own, ahead of the batch: only fresh critical ones, and only a few per cycle.
URGENT_SINGLE_LIMIT = int(os.environ.get("EVENT_SYNC_URGENT_SINGLE_LIMIT", "3"))
URGENT_MAX_AGE_SECONDS = float(os.environ.get("EVENT_SYNC_URGENT_MAX_AGE_SECONDS", "30"))


def _spread_across_cameras(events: list, limit: int) -> list:
    """Up to `limit` events, taking turns between cameras; each camera's own events keep their order.

    The server saves different cameras side by side but one camera's events one after the other. Oldest-first order
    makes a batch out of whatever one busy camera piled up, which is no faster than sending them singly."""
    if len(events) <= limit:
        return events
    from collections import OrderedDict, deque
    queues: "OrderedDict[Any, deque]" = OrderedDict()
    for ev in events:
        queues.setdefault(ev.get("camera_id"), deque()).append(ev)
    chosen: list = []
    while len(chosen) < limit and queues:
        for cam in list(queues):
            chosen.append(queues[cam].popleft())
            if not queues[cam]:
                del queues[cam]
            if len(chosen) >= limit:
                break
    return chosen


def _event_age_seconds(event: Dict[str, Any]) -> float:
    """Seconds since the event was captured; a very large number when the timestamp cannot be read (so it is batched)."""
    try:
        ts = datetime.fromisoformat(str(event.get("capture_timestamp")))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        return max(0.0, (datetime.now(IST) - ts).total_seconds())
    except Exception:
        return 1e9


class PriorityRuleEngine:
    @staticmethod
    def get_priority(identity: str, confidence: float, role: str = None) -> Tuple[int, str]:
        """
        Determine event priority based on configurable rules.
        Returns: (priority_integer, priority_string)
        100 = CRITICAL, 75 = HIGH, 50 = NORMAL, 25 = LOW
        """
        # Example hardcoded rules based on requirements
        if role == "blacklist":
            return 100, "critical"
        if confidence >= 0.90:
            return 75, "high"
        if identity and identity not in ["Unknown", ""]:
            return 50, "normal"
        return 25, "low"


class DetectionLogger:
    """Thread-safe detection logger with SQLite ledger + CSV backup.

    Combines:
    - SQLite-backed event ledger (primary, transactional)
    - CSV export (backward compatibility)
    - Background sync worker with retry logic
    - Deduplication within configurable window
    """

    def __init__(
        self,
        log_path: str,
        dedup_window_seconds: int = 60,
        db_url: Optional[str] = None,
        profile_lookup: Optional[object] = None,
        ledger_db_path: str = "facial_recognition.db",
        enable_wal: bool = True,
        export_csv: bool = True,
        model_tags: Optional[dict] = None,
    ) -> None:
        """
        Initialize detection logger.

        Args:
            log_path: Directory for CSV files (backward compat)
            dedup_window_seconds: Deduplication window in seconds
            db_url: PostgreSQL URL (for background sync)
            profile_lookup: Profile lookup callable (unused, for compatibility)
            ledger_db_path: SQLite database path
            enable_wal: Enable WAL mode for SQLite
            export_csv: Whether to export to CSV after each event
        """
        # {"embedding_model_version": ..., "detection_model_version": ...} of the detector feeding this logger;
        # filled into every event that does not carry its own version bundle (the server otherwise assumes
        # w600k_mbf_v1, which is wrong for buffalo_l edge nodes).
        self.model_tags = {k: v for k, v in (model_tags or {}).items() if v}
        self.base_path = Path(log_path)
        self.dir = self.base_path.parent if self.base_path.parent != Path('') else Path('.')
        self.base_name = self.base_path.stem or 'detections'
        os.makedirs(self.dir, exist_ok=True)

        self.lock = threading.Lock()
        self.current_date: Optional[str] = None
        self.current_file = None
        self.current_writer = None
        self.export_csv = export_csv

        # Deduplication: maps (camera_id, identity) -> timestamp
        self._dedup: dict[Tuple[str, str], float] = {}
        self._dedup_window = float(dedup_window_seconds)

        self.profile_lookup = profile_lookup

        # Initialize SQLite event ledger
        self.ledger = EventLedger(
            db_path=ledger_db_path,
            enable_wal=enable_wal,
        )
        
        # Background sync worker
        self._stop_event = threading.Event()
        self.db_url = db_url
        self.network_monitor = NetworkMonitor()
        
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

        logger.info(f"DetectionLogger initialized with ledger at {ledger_db_path}")

    def _open_for_date(self, date_str: str) -> None:
        """Open CSV file for the given date (backward compatibility)."""
        if self.current_date == date_str and self.current_file is not None:
            return

        # Close previous
        try:
            if self.current_file is not None:
                self.current_file.close()
        except Exception:
            pass

        filename = f"{self.base_name}-{date_str}.csv"
        path = self.dir / filename
        is_new = not path.exists()
        self.current_file = open(path, 'a', newline='', encoding='utf-8')
        self.current_writer = csv.DictWriter(
            self.current_file,
            fieldnames=['timestamp', 'camera_id', 'bbox', 'identity', 'confidence'],
        )
        if is_new or self.current_file.tell() == 0:
            self.current_writer.writeheader()
            self.current_file.flush()
        self.current_date = date_str

    def _purge_dedup(self, now_ts: float) -> None:
        """Remove dedup entries older than 2x dedup window."""
        expiry = now_ts - (self._dedup_window * 2.0)
        keys_to_delete = [k for k, t in self._dedup.items() if t < expiry]
        for k in keys_to_delete:
            del self._dedup[k]

    def log_detection(
        self,
        camera_id: str,
        bbox: list,
        identity: str,
        confidence: float,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        quality_score: Optional[float] = None,
        embedding: Optional[Any] = None,
        config_version: Optional[int] = 1,
        version_bundle: Optional[Any] = None,
        provenance: Optional[Any] = None,
        liveness_score: Optional[float] = None,
        thumbnail: Optional[str] = None,
        camera_name: Optional[str] = None,
        zone: Optional[str] = None,
        clock_source: Optional[str] = "edge_pc",
        # PPE: None = not evaluated (no PPE rule for this camera/zone). Only non-None values are sent.
        wearing_helmet: Optional[bool] = None,
        wearing_vest: Optional[bool] = None,
        ppe_compliant: Optional[bool] = None,
        safety_equipment: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Log a detection event (main entry point).

        Event is persisted to SQLite first (transactionally).
        Then optionally exported to CSV.
        Finally queued for async cloud sync.

        Args:
            camera_id: Camera identifier
            bbox: Bounding box [x1, y1, x2, y2]
            identity: Person name or "Unknown"/"Person N"
            confidence: Recognition confidence
            age: Estimated age
            gender: Estimated gender
            quality_score: Estimated face quality score
            config_version: Active camera configuration version
            version_bundle: ModelConfigVersionBundle snapshot
            provenance: RecognitionProvenance or lineage dictionary
            thumbnail: Optional base64 JPEG thumbnail of face crop
            camera_name: Optional human-readable camera display name
            zone: Optional facility / spatial zone
            clock_source: Clock source (e.g. 'edge_pc', 'nvr_clock', 'archive_footage')

        Returns:
            event_id: Unique event identifier, or None if deduplicated
        """
        now = datetime.now(IST)
        now_ts = now.timestamp()
        date_str = now.strftime('%Y-%m-%d')

        left, top, right, bottom = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        dedup_key = (camera_id, identity)
        
        # We need the profile role to assign priority correctly, but for now we simulate it or pass None
        priority_int, priority_str = PriorityRuleEngine.get_priority(identity, confidence)

        # Prepare payload dictionary
        prov_dict = provenance.to_dict() if hasattr(provenance, 'to_dict') else provenance
        bundle_dict = version_bundle.to_dict() if hasattr(version_bundle, 'to_dict') else version_bundle
        if self.model_tags:
            bundle_dict = {**self.model_tags, **(bundle_dict or {})} if bundle_dict else dict(self.model_tags)

        event_payload = {
            "bbox": [left, top, right, bottom],
            "box_formatted": f"[{left}, {top}, {right}, {bottom}]",
            "quality_score": quality_score,
            "liveness_score": liveness_score,
            "wearing_helmet": wearing_helmet,
            "wearing_vest": wearing_vest,
            "ppe_compliant": ppe_compliant,
            "safety_equipment": safety_equipment,
            "provenance": prov_dict,
            "version_bundle": bundle_dict,
            "embedding": embedding.tolist() if hasattr(embedding, "tolist") else embedding,
            "thumbnail": thumbnail,
            "camera_name": camera_name,
            "zone": zone,
            "clock_source": clock_source or "edge_pc",
        }

        is_unknown = not identity or identity.strip().lower() in ["unknown", "unregistered"] or identity.startswith("Person ")

        with self.lock:
            # Check deduplication for identified individuals
            self._purge_dedup(now_ts)
            if not is_unknown:
                last = self._dedup.get(dedup_key)
                if last is not None and (now_ts - last) < self._dedup_window:
                    logger.debug(
                        f"[DEDUPLICATE] {camera_id} {identity} "
                        f"within {now_ts - last:.1f}s of last event"
                    )
                    return None
                # Mark as seen
                self._dedup[dedup_key] = now_ts

            # Step 1: Persist to SQLite ledger (PRIMARY)
            try:
                event_id = self.ledger.add_event(
                    camera_id=camera_id,
                    identity=identity,
                    confidence=float(confidence),
                    age=age,
                    gender=gender,
                    event_payload=event_payload,
                    dedup_key=f"{camera_id}:{identity}",
                    capture_timestamp=now,
                    priority=priority_int,
                    config_version=config_version or 1,
                )
            except Exception as e:
                logger.error(f"Failed to persist to ledger: {e}")
                return None

            # Step 2: Export to CSV for backward compatibility (OPTIONAL)
            if self.export_csv:
                try:
                    self._open_for_date(date_str)
                    row = {
                        'timestamp': now.isoformat(timespec='seconds').replace('+00:00', 'Z'),
                        'camera_id': camera_id,
                        'bbox': f'[{left}, {top}, {right}, {bottom}]',
                        'identity': identity,
                        'confidence': f'{confidence:.4f}',
                    }
                    self.current_writer.writerow(row)
                    self.current_file.flush()
                except Exception as e:
                    logger.warning(f"Failed to write CSV: {e}")

            # Step 3: Event is queued automatically inside ledger.add_event() in sync_queue table

            logger.info(
                f"[{now.isoformat(timespec='seconds')}] "
                f"{camera_id} [{left}, {top}, {right}, {bottom}] "
                f"-> {identity} ({confidence:.4f}) [event_id={event_id}]"
            )
            
            return event_id

    def _run_reconciliation(self, api_url: str, api_key: str) -> None:
        """Run periodic reconciliation to fetch missing sequences."""
        import urllib.request
        import json
        
        try:
            metadata = self.ledger.get_sync_metadata()
            if not metadata:
                return
                
            payload = {
                "device_id": self.ledger.device_id,
                "cameras": metadata
            }
            
            req = urllib.request.Request(
                f"{api_url}/api/detections/reconcile",
                data=json.dumps(payload).encode('utf-8'),
                headers={
                    'Content-Type': 'application/json',
                    'X-API-Key': api_key
                },
                method='POST'
            )
            with urllib.request.urlopen(req, timeout=10.0) as f:
                response_data = json.loads(f.read().decode('utf-8'))
                
            for cam_res in response_data.get('reconciled_cameras', []):
                cam_id = cam_res.get('camera_id')
                missing_ranges = cam_res.get('missing_ranges', [])
                if missing_ranges:
                    self.ledger.requeue_sequence_ranges(cam_id, missing_ranges)
                    
        except Exception as e:
            logger.error(f"Reconciliation failed: {e}")

    def _worker_loop(self) -> None:
        """Background thread for cloud sync with retry logic."""
        import urllib.request
        from urllib.error import HTTPError
        import json
        import time
        import random
        from datetime import datetime, timedelta

        api_url = os.environ.get("API_URL", "http://localhost:1223").rstrip('/')
        api_key = (os.environ.get("EDGE_API_KEY") or "").strip()
        
        # Recover any events stranded in SENDING state during a previous process crash
        self.ledger.recover_sending_events()

        # This thread starts while the API it posts to (usually this same process) is still starting up. Every attempt
        # in that window is refused, the failures fill the network monitor's window, and it then throttles the sender
        # (small batches, long pauses, non-critical events skipped) for minutes after the API is up. Wait for the API.
        wait_until = time.time() + float(os.environ.get("EVENT_SYNC_STARTUP_WAIT_SECONDS", "120"))
        while not self._stop_event.is_set() and time.time() < wait_until:
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{api_url}/health"), timeout=2.0):
                    break
            except HTTPError:
                break  # something answered: the API is listening
            except Exception:
                self._stop_event.wait(1.0)

        # A timeout or a refused connection is the server being busy or restarting, not a bad event: keep trying for
        # a good while (about 15 minutes with these numbers) before giving an event up as FAILED.
        max_retries = int(os.environ.get("EVENT_SYNC_MAX_RETRIES", "20"))
        base_backoff = 2.0
        max_backoff = float(os.environ.get("EVENT_SYNC_MAX_BACKOFF_SECONDS", "60"))
        # How long to wait for the server to answer one batch. The server saves a batch's cameras side by side, but a
        # busy machine can still take a while; giving up early only makes the retry pile up behind it.
        batch_timeout = float(os.environ.get("EVENT_SYNC_BATCH_TIMEOUT_SECONDS", "45"))
        single_timeout = float(os.environ.get("EVENT_SYNC_SINGLE_TIMEOUT_SECONDS", "15"))

        last_reconciliation = 0.0
        reconciliation_interval = 60.0
        last_starvation_check = 0.0
        starvation_interval = 120.0

        while not self._stop_event.is_set():
            now_ts = time.time()
            if now_ts - last_reconciliation >= reconciliation_interval:
                self._run_reconciliation(api_url, api_key)
                last_reconciliation = time.time()
                
            if now_ts - last_starvation_check >= starvation_interval:
                self.ledger.prevent_starvation(max_wait_seconds=300, boost_amount=25)
                last_starvation_check = time.time()
                
            network_state = self.network_monitor.get_state()
            
            # Determine loop parameters based on network state
            if network_state == NetworkState.GOOD:
                batch_limit = 50
                sleep_delay = 1.0
            elif network_state == NetworkState.DEGRADED:
                batch_limit = 20
                sleep_delay = 5.0
            else: # OFFLINE
                batch_limit = 10
                sleep_delay = 10.0
                
            # Get events ready for sync (QUEUED or RETRYING where next_retry_at is due). Look at a wider window than one
            # batch and take turns between cameras, so a batch spans cameras and the server can save them side by side.
            pending = _spread_across_cameras(self.ledger.get_pending_events(limit=batch_limit * 4), batch_limit)
            
            if not pending:
                time.sleep(sleep_delay)
                continue

            critical_events = []
            batched_events = []
            cycle_start = time.time()
            post_seconds = 0.0
            record_seconds = 0.0
            failed_events = 0  # events of this cycle the server did not take

            for event in pending:
                event_id = event['event_id']
                camera_id = event['camera_id']
                identity = event['identity']
                confidence = float(event['confidence'])
                retry_count = event.get('retry_count', 0)
                queue_priority = event.get('queue_priority', 10)
                
                is_critical = queue_priority >= 75
                
                # In OFFLINE state, skip non-critical events
                if network_state == NetworkState.OFFLINE and not is_critical:
                    continue
                
                # Transition to SENDING before attempting network operation
                if not self.ledger.transition_state(event_id, "SENDING", reason="Attempting sync"):
                    continue
                
                # Parse bbox from event payload
                try:
                    import json as json_lib
                    payload = json_lib.loads(event['event_payload'] or '{}')
                    bbox = payload.get('bbox', [0, 0, 0, 0])
                except Exception:
                    bbox = [0, 0, 0, 0]

                # Map priority back to string enum
                priority_str = "normal"
                if queue_priority >= 100: priority_str = "critical"
                elif queue_priority >= 75: priority_str = "high"
                elif queue_priority <= 25: priority_str = "low"

                api_payload = {
                    "camera_id": camera_id,
                    "identity": identity,
                    "confidence": confidence,
                    "bbox": [int(x) for x in bbox],
                    "timestamp": event['capture_timestamp'],
                    "event_id": event_id,  # Idempotency key
                    "device_id": event.get("device_id"),
                    "sequence_number": event.get("sequence_number"),
                    "priority": priority_str,
                    "config_version": event.get("config_version", 1),
                }
                if payload.get("embedding") is not None:
                    api_payload["embedding"] = payload["embedding"]
                if payload.get("thumbnail") is not None:
                    api_payload["thumbnail"] = payload["thumbnail"]
                if payload.get("camera_name"):
                    api_payload["camera_name"] = payload["camera_name"]
                if payload.get("zone"):
                    api_payload["zone"] = payload["zone"]
                if payload.get("clock_source"):
                    api_payload["clock_source"] = payload["clock_source"]
                if payload.get("wearing_helmet") is not None:
                    api_payload["wearing_helmet"] = payload["wearing_helmet"]
                if payload.get("wearing_vest") is not None:
                    api_payload["wearing_vest"] = payload["wearing_vest"]
                if payload.get("ppe_compliant") is not None:
                    api_payload["ppe_compliant"] = payload["ppe_compliant"]
                if payload.get("safety_equipment") is not None:
                    api_payload["safety_equipment"] = payload["safety_equipment"]
                
                if event.get('age') is not None:
                    api_payload["age"] = int(event['age'])
                if event.get('gender'):
                    api_payload["gender"] = str(event['gender'])

                # Provenance and Version Tracking
                if payload.get("provenance"):
                    api_payload["provenance"] = payload["provenance"]
                if payload.get("version_bundle"):
                    v_b = payload["version_bundle"]
                    api_payload["detection_model_version"] = v_b.get("detection_model_version")
                    api_payload["embedding_model_version"] = v_b.get("embedding_model_version")
                    api_payload["gallery_version"] = v_b.get("gallery_version")
                    api_payload["threshold_version"] = v_b.get("threshold_version")
                    api_payload["camera_config_version"] = v_b.get("camera_config_version")
                    api_payload["algorithm_version"] = v_b.get("algorithm_version")
                    api_payload["version_bundle_hash"] = v_b.get("bundle_hash")

                # Only a fresh, genuinely critical event (a blacklist match, say) goes out alone and at once. Everything
                # else, however it was ranked, travels in the batch. Ranking is not a good test of urgency here: an unknown
                # face with a strong detector score counts as "high", and the anti-starvation rule lifts anything that waited
                # more than five minutes up to "critical", so most of a backlog is "critical". Sending those one at a time
                # capped delivery at about one event a second, and the backlog kept itself slow.
                if (
                    queue_priority >= 100
                    and retry_count == 0
                    and len(critical_events) < URGENT_SINGLE_LIMIT
                    and _event_age_seconds(event) < URGENT_MAX_AGE_SECONDS
                ):
                    critical_events.append((event, api_payload))
                else:
                    batched_events.append((event, api_payload))

            prepare_seconds = time.time() - cycle_start

            # Helper to handle network response for events
            def handle_result(event, api_payload, error_code=None, error_reason=None, is_fatal=False):
                nonlocal failed_events
                event_id = event['event_id']
                retry_count = event.get('retry_count', 0)
                queue_priority = event.get('queue_priority', 10)
                is_critical = queue_priority >= 75
                
                if not error_reason:
                    # Success
                    self.ledger.transition_state(event_id, "ACKNOWLEDGED", reason="Server returned 2xx")
                    self.ledger.transition_state(event_id, "COMPLETED", reason="Sync finished successfully")
                    logger.debug(f"Event {event_id} synced to cloud and COMPLETED")
                else:
                    # Handle Failure
                    failed_events += 1
                    if is_fatal or (not is_critical and retry_count >= max_retries):
                        self.ledger.transition_state(
                            event_id, 
                            "FAILED", 
                            reason=f"Fatal error or max retries exceeded: {error_reason}"
                        )
                        logger.warning(f"Event {event_id} marked as FAILED: {error_reason}")
                    else:
                        backoff = min(max_backoff, base_backoff * (2 ** retry_count))
                        jitter = random.uniform(0, backoff * 0.1)
                        wait_time = backoff + jitter
                        next_retry = (datetime.now(IST) + timedelta(seconds=wait_time)).isoformat()
                        
                        self.ledger.transition_state(
                            event_id, 
                            "RETRYING", 
                            reason=error_reason, 
                            increment_retry=True,
                            next_retry_at=next_retry
                        )
                        logger.info(f"Event {event_id} RETRYING in {wait_time:.1f}s: {error_reason}")

            def send_single(event, payload):
                """Send one event on its own request: its outcome is judged by itself."""
                start_time = time.time()
                req_bytes = len(json.dumps(payload).encode('utf-8'))
                try:
                    req = urllib.request.Request(
                        f"{api_url}/api/detections",
                        data=json.dumps(payload).encode('utf-8'),
                        headers={'Content-Type': 'application/json', 'X-API-Key': api_key},
                        method='POST'
                    )
                    with urllib.request.urlopen(req, timeout=single_timeout) as f:
                        pass
                    latency = (time.time() - start_time) * 1000
                    self.network_monitor.record_request(True, latency, bytes_sent=req_bytes, events_sent=1)
                    handle_result(event, payload)
                except HTTPError as e:
                    fatal = 400 <= e.code < 500 and e.code != 429
                    latency = (time.time() - start_time) * 1000
                    self.network_monitor.record_request(False, latency)
                    handle_result(event, payload, error_code=e.code, error_reason=f"HTTP {e.code}: {e.reason}", is_fatal=fatal)
                except Exception as e:
                    latency = (time.time() - start_time) * 1000
                    self.network_monitor.record_request(False, latency)
                    handle_result(event, payload, error_reason=str(e), is_fatal=False)

            # Urgent events go out immediately, one by one
            for event, payload in critical_events:
                send_single(event, payload)

            # Send batched events
            if batched_events:
                start_time = time.time()
                batch_payload = {"detections": [p for _, p in batched_events]}
                req_bytes = len(json.dumps(batch_payload).encode('utf-8'))
                try:
                    req = urllib.request.Request(
                        f"{api_url}/api/detections/batch",
                        data=json.dumps(batch_payload).encode('utf-8'),
                        headers={'Content-Type': 'application/json', 'X-API-Key': api_key},
                        method='POST'
                    )
                    with urllib.request.urlopen(req, timeout=batch_timeout) as f:
                        raw_resp = f.read().decode('utf-8')
                        resp_data = json.loads(raw_resp) if raw_resp else []

                    succeeded_event_ids = {
                        item.get("event_id") for item in resp_data if isinstance(item, dict) and item.get("event_id")
                    }
                    latency = (time.time() - start_time) * 1000
                    post_seconds = latency / 1000.0
                    # The monitor's latency limit is per request. A batch carries many events, so judge it per event or a
                    # big batch makes a healthy link look degraded and throttles the sender for no reason.
                    self.network_monitor.record_request(
                        True, latency / max(1, len(batched_events)), bytes_sent=req_bytes, events_sent=len(succeeded_event_ids)
                    )
                    record_start = time.time()
                    for event, payload in batched_events:
                        ev_id = event['event_id']
                        if ev_id in succeeded_event_ids:
                            handle_result(event, payload)
                        else:
                            handle_result(
                                event,
                                payload,
                                error_reason="Batch item omitted by server (validation or database failure)",
                                is_fatal=False
                            )
                    record_seconds = time.time() - record_start
                except HTTPError as e:
                    fatal = 400 <= e.code < 500 and e.code != 429
                    latency = (time.time() - start_time) * 1000
                    self.network_monitor.record_request(False, latency)
                    if fatal and len(batched_events) > 1:
                        # The server refuses a whole request over one malformed event. Give each event its own request to
                        # find the bad one, instead of failing every event in the batch for it.
                        for event, payload in batched_events:
                            send_single(event, payload)
                    else:
                        for event, payload in batched_events:
                            handle_result(event, payload, error_code=e.code, error_reason=f"HTTP {e.code}: {e.reason}", is_fatal=fatal)
                except Exception as e:
                    latency = (time.time() - start_time) * 1000
                    self.network_monitor.record_request(False, latency)
                    for event, payload in batched_events:
                        handle_result(event, payload, error_reason=str(e), is_fatal=False)

            cycle_seconds = time.time() - cycle_start
            if batched_events and (len(batched_events) >= 10 or cycle_seconds > 2.0):
                # Where the time of one sync cycle goes: reading/preparing events, the server saving them, and
                # writing the outcome back to the local ledger. Shows which part limits delivery.
                logger.info(
                    "Event sync: %d events in %.1fs (prepare %.1fs, server %.1fs, record %.1fs)",
                    len(batched_events), cycle_seconds, prepare_seconds, post_seconds, record_seconds,
                )

            # A full batch means more is waiting: go straight on while the link is healthy. Sleeping a second after every
            # batch capped delivery at a few dozen events a minute however fast the server answered.
            # A cycle in which the server took every event shows the link works, whatever the monitor's recent history says
            # (one slow answer or a restart keeps it at "degraded" for twenty requests, and each cycle then slept five
            # seconds). Only a failing cycle earns the pause.
            link_ok = network_state == NetworkState.GOOD or (network_state == NetworkState.DEGRADED and failed_events == 0)
            if len(pending) >= batch_limit and link_ok:
                time.sleep(0.05)
            else:
                # Delay to yield loop and respect degraded states
                time.sleep(sleep_delay if not critical_events else 0.1)

                # Small delay to yield loop
                time.sleep(0.1)

    def get_stats(self) -> dict:
        """Get statistics from ledger."""
        stats = self.ledger.get_stats()
        stats["network_metrics"] = self.network_monitor.get_metrics()
        return stats

    def export_to_csv(self, output_path: str, sync_status: Optional[str] = None) -> int:
        """Export events to CSV file."""
        return EventLedgerMigrator.export_to_csv(
            self.ledger,
            output_path,
            sync_status=sync_status
        )

    def close(self) -> None:
        """Shutdown logger gracefully (also safe when __init__ failed part-way)."""
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        if hasattr(self, 'worker') and self.worker.is_alive() and threading.current_thread() != self.worker:
            self.worker.join(timeout=1.0)

        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                try:
                    if self.current_file is not None:
                        self.current_file.close()
                except Exception:
                    pass

        ledger = getattr(self, "ledger", None)
        if ledger is not None:
            ledger.close()

    def __del__(self) -> None:
        """Cleanup on garbage collection."""
        self.close()
