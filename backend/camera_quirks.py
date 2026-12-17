"""What a camera's own picture teaches us about which anti-spoofing checks can be trusted on it.

The "monochrome" check flags a face crop whose colour is nearly grey, as a black-and-white printout would be. On most
cameras that is rare and meaningful. On the staff-room camera, where the light is dim and the picture washed out, about
7% of ordinary live faces come out that grey (212 real people over a week, nine tenths of them on that one camera), and
each one raised a critical "presentation attack" alert. The grey faces are not clustered in time and no colour cut-off
separates them from a print, so the fix has to be per camera: when a camera keeps producing grey faces, the grey test
is not evidence there, and a verdict needs some other check (screen pattern, glare, flat texture, the edge's own
liveness score) to back it. Cameras with normal colour keep the strict behaviour.

The share is measured over the recent past (default six hours) and only once there are enough faces to judge it, so a
quiet camera, or one single printout, never switches the check off.
"""

import logging
import os
import threading
import time
from collections import deque
from typing import Callable, Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

WINDOW_SECONDS = max(60.0, float(os.environ.get("LIVENESS_CAMERA_WINDOW_HOURS", "6")) * 3600.0)
MIN_FACES = max(1, int(os.environ.get("LIVENESS_MONO_MIN_FACES", "100")))
MIN_MONOCHROME = max(1, int(os.environ.get("LIVENESS_MONO_MIN_COUNT", "8")))
MIN_SHARE = max(0.0, float(os.environ.get("LIVENESS_MONO_MIN_SHARE", "0.03")))
MAX_KEPT = 5000
SEED_RETRY_SECONDS = 300.0

MONOCHROME = "monochrome"
_NOTHING: frozenset = frozenset()
_IGNORE_MONOCHROME: frozenset = frozenset({MONOCHROME})


class _Camera:
    __slots__ = ("history", "monochrome", "newest", "seeded", "seed_tried_at", "unreliable", "seed_lock")

    def __init__(self):
        self.history: deque = deque()   # (capture time in seconds, looked monochrome)
        self.monochrome = 0
        self.newest = 0.0
        self.seeded = False
        self.seed_tried_at = 0.0
        self.unreliable = False
        self.seed_lock = threading.Lock()


class CameraColourTracker:
    """Remembers, per camera, how many of its recent faces looked monochrome."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cameras: Dict[str, _Camera] = {}

    def _camera(self, camera_id: str) -> _Camera:
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                cam = self._cameras[camera_id] = _Camera()
            return cam

    def _add(self, cam: _Camera, stamp: float, monochrome: bool) -> None:
        cam.history.append((stamp, monochrome))
        if monochrome:
            cam.monochrome += 1
        cam.newest = max(cam.newest, stamp)
        newest = cam.newest
        while cam.history and (len(cam.history) > MAX_KEPT or cam.history[0][0] < newest - WINDOW_SECONDS):
            _, was = cam.history.popleft()
            if was:
                cam.monochrome -= 1

    def observe(
        self,
        camera_id: str,
        stamp: float,
        monochrome: bool,
        loader: Callable[[str], Iterable[Tuple[float, bool]]] = None,
    ) -> frozenset:
        """Record one face seen on the camera; return the check kinds that cannot be trusted there right now.

        `loader(camera_id)` supplies the camera's recent faces (oldest first or in any order) the first time the camera
        is met, so a restart does not forget what the camera looks like. If it fails, it is tried again later."""
        cam = self._camera(camera_id)
        if loader is not None and not cam.seeded and time.time() - cam.seed_tried_at >= SEED_RETRY_SECONDS:
            with cam.seed_lock:
                if not cam.seeded and time.time() - cam.seed_tried_at >= SEED_RETRY_SECONDS:
                    cam.seed_tried_at = time.time()
                    try:
                        past: List[Tuple[float, bool]] = sorted(loader(camera_id), key=lambda x: x[0])
                    except Exception as exc:
                        logger.warning("Could not read camera %s's recent faces to judge its colour: %s", camera_id, exc)
                    else:
                        for past_stamp, past_mono in past:
                            self._add(cam, past_stamp, bool(past_mono))
                        cam.seeded = True
        self._add(cam, stamp, bool(monochrome))

        total = len(cam.history)
        unreliable = (
            total >= MIN_FACES
            and cam.monochrome >= MIN_MONOCHROME
            and cam.monochrome / total >= MIN_SHARE
        )
        if unreliable != cam.unreliable:
            cam.unreliable = unreliable
            if unreliable:
                logger.info(
                    "Camera %s: %d of its last %d faces (%.1f%%) look monochrome, so a monochrome verdict alone no longer "
                    "raises a presentation-attack alert there (other evidence still does)",
                    camera_id, cam.monochrome, total, 100.0 * cam.monochrome / total,
                )
            else:
                logger.info("Camera %s: monochrome faces are rare again (%d of %d); the strict monochrome check is back",
                            camera_id, cam.monochrome, total)
        return _IGNORE_MONOCHROME if unreliable else _NOTHING

    def snapshot(self, camera_id: str) -> dict:
        cam = self._camera(camera_id)
        return {"faces": len(cam.history), "monochrome": cam.monochrome, "unreliable": cam.unreliable, "seeded": cam.seeded}


camera_colour = CameraColourTracker()
