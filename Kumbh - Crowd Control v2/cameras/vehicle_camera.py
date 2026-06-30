"""
cameras/vehicle_camera.py — Vehicle detection pipeline for C1, C2, and C4.

C1  (Bridge)     : vehicle inflow counting, type classification, plate log
C2  (Entry Gate) : vehicle + people in, plate log
C4  (Exit Gate)  : people out counting (no vehicles past entry gate)

Uses a horizontal/vertical tripwire line for in/out counting, with two
layers of protection against over-counting (see _check_tripwire docstring):
  1. A hysteresis band around the line, so an object slowing down, queuing,
     or jittering right at the line doesn't get re-counted.
  2. A spatial/temporal dedup guard, so a duplicate detection of the same
     physical object (loose NMS, occlusion splits) doesn't get counted
     twice even though each duplicate's own track history looks legitimate.

Plate recognition is handled by cameras/anpr.py and called optionally here.
"""

import base64
import time
from collections import defaultdict
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

import config
from detection import (
    build_tracker_config,
    run_tracking,
    extract_boxes_and_ids,
    get_avg_confidence,
    compute_tripwire_y,
    compute_tripwire_x,
    draw_vehicle_detections,
    draw_tripwire,
    draw_tripwire_vertical,
    draw_detections,
)


class VehicleCamera:
    """
    Stateful vehicle / people counter for C1, C2, or C4.

    Parameters
    ----------
    model    : loaded YOLO model (one per camera — see startup() note in
               server.py on why each camera needs its own instance)
    cam_id   : "c1", "c2", or "c4"
    fps      : video FPS (read from cv2.VideoCapture)
    anpr     : optional ANPRReader instance (cameras/anpr.py)
    """

    def __init__(
        self, model, cam_id: str, fps: float = 25.0, anpr=None, people_model=None
    ):
        self.model = model
        # IMPORTANT (C2 fix): ultralytics' persist=True tracker is attached
        # to the model's predictor and is only created ONCE — calling
        # .track() twice per frame on the SAME model (once for vehicles,
        # once for people, as C2 does) means the second call silently
        # reuses the tracker built for the first call instead of getting
        # its own. That corrupts both vehicle and person track IDs on C2
        # specifically (C1/C3/C4 only ever call .track() once per frame,
        # so they never hit this). Give person detection its own model
        # instance so it gets its own independent predictor/tracker.
        self.people_model = people_model or model
        self.cam_id = cam_id
        self.fps = fps
        self.anpr = anpr

        # Determine detection mode.
        # C2 used to detect both vehicles and people; it's now people-only
        # (same detection mode as C4), so only C1 runs the vehicle pass.
        self.detect_vehicles = cam_id == "c1"
        self.detect_people = cam_id in ("c2", "c4")

        # Tripwire orientation — "horizontal" (default) or "vertical".
        # See config.TRIPWIRE_ORIENTATION to change per-camera.
        self.tripwire_orientation = config.TRIPWIRE_ORIENTATION.get(
            cam_id, "horizontal"
        )

        # Tripwire counting state — confirmed "side" of the line per track,
        # with a hysteresis band (config.TRIPWIRE_HYSTERESIS_PX) so a track
        # sitting in the dead zone right at the line doesn't trigger
        # anything. See _check_tripwire().
        self._confirmed_side: dict = {}
        # Recent counted crossings per direction, for the dedup guard:
        # list of (wall-clock time, x, y).
        self._recent_crossings = {"in": [], "out": []}
        # Pruning is based on wall-clock time (time.time()), not
        # frame_count * nominal fps. process() is only called once per
        # *processed* frame, and server.py applies frame skipping
        # (PROCESS_EVERY_N_FRAMES[_MULTI]), so frame_count advances slower
        # than real time — a frame-count-based threshold would under-prune
        # (take 3-5x longer than intended to drop stale tracks).
        self._last_seen: dict = {}  # track_id -> wall-clock time last seen

        # Combined counters (kept for back-compat with anything reading count_in/out)
        self.count_in = 0
        self.count_out = 0
        # Split counters — vehicles and people cross the tripwire independently,
        # and the dashboard needs them reported separately (esp. for C2, which
        # is the only camera detecting both). Mixing them into one counter
        # makes it impossible to recover vehicles_in/out vs people_in/out.
        self.count_in_vehicle = 0
        self.count_out_vehicle = 0
        self.count_in_people = 0
        self.count_out_people = 0

        # Vehicle type counters
        self.type_counts = defaultdict(int)  # class_id -> count

        # Plate log
        self.plate_log: list = []  # [{"num":..,"type":..,"ts":..}]

        # Rate tracking (last 60 s)
        self._in_times: list = []
        self._out_times: list = []

        # Tracker
        self._tracker_path = None
        self._people_tracker_path = None
        self._last_tk_key = None

        self._frame_count = 0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def process(self, frame_bgr: np.ndarray, ui_params: dict) -> dict:
        """
        Parameters
        ----------
        frame_bgr : raw BGR frame
        ui_params : dict from dashboard (same keys as CrowdCamera)

        Returns
        -------
        dict with frame_b64, metrics, confidence_pct
        """
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]
        now = time.time()
        # Tripwire position is normally fixed (config.TRIPWIRE_Y_FRACTION /
        # TRIPWIRE_X_FRACTION), but the dashboard's per-camera "Tripwire
        # Line" slider sends a live override (0-95%) so an operator can
        # nudge the line without restarting the stream. Clamped defensively
        # in case of a bad/missing value; falls back to the config default
        # (fraction=None) when nothing has been sent yet.
        tripwire_pos_pct = ui_params.get("tripwire_pos_pct")
        if tripwire_pos_pct is not None:
            tripwire_fraction = max(0.05, min(0.95, tripwire_pos_pct / 100.0))
        else:
            tripwire_fraction = None

        if self.tripwire_orientation == "vertical":
            wire_pos = compute_tripwire_x(w, tripwire_fraction)
        else:
            wire_pos = compute_tripwire_y(h, tripwire_fraction)

        # Build / reuse tracker YAML.
        # NOTE: build_tracker_config() is namespaced by self.cam_id internally,
        # so c1 / c2 / c4 each get their own file on disk and can never
        # overwrite each other's tracker config mid-run.
        tk_key = (
            ui_params.get("track_buffer", 30),
            ui_params.get("match_thresh", 0.80),
            ui_params.get("track_low_thresh", 0.10),
        )
        if tk_key != self._last_tk_key:
            self._tracker_path = build_tracker_config(*tk_key, cam_id=self.cam_id)
            # Separate file for the people pass — only matters for C2 (which
            # runs both passes), but harmless to build for c4 too.
            self._people_tracker_path = build_tracker_config(
                *tk_key, cam_id=f"{self.cam_id}_ppl"
            )
            self._last_tk_key = tk_key

        annotated = frame_bgr.copy()
        conf_pct = 0.0
        veh_boxes = np.empty((0, 4))
        veh_ids = np.empty((0,), int)
        veh_cls = np.empty((0,), int)
        ppl_boxes = np.empty((0, 4))
        ppl_ids = np.empty((0,), int)

        # ── Vehicle detection (C1, C2) ──
        if self.detect_vehicles:
            res_v = run_tracking(
                self.model,
                frame_bgr,
                confidence=ui_params.get("confidence_threshold", 0.40),
                nms_iou=ui_params.get("nms_iou", 0.45),
                imgsz=ui_params.get("imgsz", 640),
                use_tta=ui_params.get("use_tta", False),
                tracker_path=self._tracker_path,
                classes=config.VEHICLE_CLASSES,
            )
            veh_boxes, veh_ids, veh_cls = extract_boxes_and_ids(res_v)
            conf_pct = get_avg_confidence(res_v)

            # Tripwire crossing — vehicles
            for box, tid, cid in zip(veh_boxes, veh_ids, veh_cls):
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                crossed, direction = self._check_tripwire(tid, cx, cy, wire_pos, now)
                if crossed:
                    if direction == "in":
                        self.count_in += 1
                        self.count_in_vehicle += 1
                        self._in_times.append(now)
                        self.type_counts[cid] += 1
                        # ANPR
                        if self.anpr and config.ANPR_ENABLED:
                            plate = self.anpr.read_plate(frame_bgr, box)
                            if plate:
                                self._log_plate(
                                    plate,
                                    config.VEHICLE_CLASS_NAMES.get(cid, "Vehicle"),
                                )
                    else:
                        self.count_out += 1
                        self.count_out_vehicle += 1
                        self._out_times.append(now)

            draw_vehicle_detections(annotated, veh_boxes, veh_ids, veh_cls)

        # ── People detection (C2 inbound, C4 exit) ──
        people_conf_pct = 0.0
        if self.detect_people:
            res_p = run_tracking(
                self.people_model,
                frame_bgr,
                confidence=ui_params.get("confidence_threshold", 0.40),
                nms_iou=ui_params.get("nms_iou", 0.45),
                imgsz=ui_params.get("imgsz", 640),
                use_tta=ui_params.get("use_tta", False),
                tracker_path=self._people_tracker_path,
                classes=[0],
            )
            ppl_boxes, ppl_ids, _ = extract_boxes_and_ids(res_p)
            people_conf_pct = get_avg_confidence(res_p)
            if self.detect_vehicles:
                # C2: average the two passes, weighted by detection count,
                # so a frame with people but no vehicles (or vice versa)
                # doesn't get incorrectly reported as ~0% confidence.
                n_v, n_p = len(veh_ids), len(ppl_ids)
                if n_v + n_p > 0:
                    conf_pct = (conf_pct * n_v + people_conf_pct * n_p) / (n_v + n_p)
            else:
                conf_pct = people_conf_pct

            for box, tid in zip(ppl_boxes, ppl_ids):
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                crossed, direction = self._check_tripwire(tid, cx, cy, wire_pos, now)
                if crossed:
                    if direction == "in":
                        self.count_in += 1
                        self.count_in_people += 1
                        self._in_times.append(now)
                    else:
                        self.count_out += 1
                        self.count_out_people += 1
                        self._out_times.append(now)

            # Draw people as simple boxes (green/gray, no zone here)
            if len(ppl_ids):
                draw_detections(
                    annotated,
                    ppl_boxes,
                    ppl_ids,
                    [True] * len(ppl_ids),
                    config.INSIDE_DOT_BGR,
                    config.OUTSIDE_DOT_BGR,
                )

        # Draw tripwire
        wire_label = f"{'Entry' if self.cam_id != 'c4' else 'Exit'} Count Line"
        if self.tripwire_orientation == "vertical":
            draw_tripwire_vertical(annotated, wire_pos, label=wire_label)
        else:
            draw_tripwire(annotated, wire_pos, label=wire_label)

        # Overlay counts
        cv2.putText(
            annotated,
            f"IN: {self.count_in}  OUT: {self.count_out}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Prune rate timestamps older than 60 s
        self._in_times = [t for t in self._in_times if now - t <= 60]
        self._out_times = [t for t in self._out_times if now - t <= 60]

        # Prune stale track IDs (same leak as CrowdAnalyticsEngine —
        # ByteTrack reassigns IDs over time, so _confirmed_side/_last_seen
        # would otherwise grow without bound over a long-running session).
        # Threshold is real elapsed seconds, not frame-count * fps, so it
        # stays correct under frame skipping.
        stale_after_seconds = 30
        stale_ids = [
            tid
            for tid, last in self._last_seen.items()
            if now - last > stale_after_seconds
        ]
        for tid in stale_ids:
            self._confirmed_side.pop(tid, None)
            self._last_seen.pop(tid, None)

        return {
            "frame_b64": _encode_jpeg(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)),
            "confidence_pct": round(conf_pct, 1),
            "metrics": {
                "count_in": self.count_in,
                "count_out": self.count_out,
                "count_in_vehicle": self.count_in_vehicle,
                "count_out_vehicle": self.count_out_vehicle,
                "count_in_people": self.count_in_people,
                "count_out_people": self.count_out_people,
                "rate_in_per_min": len(self._in_times),
                "rate_out_per_min": len(self._out_times),
                "type_counts": {
                    config.VEHICLE_CLASS_NAMES.get(k, str(k)): v
                    for k, v in self.type_counts.items()
                },
                "plate_log": self.plate_log[-10:],  # last 10 for dashboard
            },
        }

    def reset(self):
        """Reset all state — call when a new video is uploaded."""
        self._confirmed_side = {}
        self._last_seen = {}
        self._recent_crossings = {"in": [], "out": []}
        self.count_in = 0
        self.count_out = 0
        self.count_in_vehicle = 0
        self.count_out_vehicle = 0
        self.count_in_people = 0
        self.count_out_people = 0
        self.type_counts = defaultdict(int)
        self.plate_log = []
        self._in_times = []
        self._out_times = []
        self._frame_count = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_tripwire(
        self, track_id: int, cx: int, cy: int, wire_pos: int, now: float
    ):
        """
        Detect a confirmed, deduplicated crossing of the tripwire.

        Two layers of protection, in order:

        1. Hysteresis band (config.TRIPWIRE_HYSTERESIS_PX) — a track must
           be confirmed clearly on one side, beyond the band, before a
           later confirmation on the other side counts as a crossing.
           Fixes: an object slowing down, queuing, or jittering right at
           the line getting re-counted from ordinary detection noise.
           While a track sits inside the band, its confirmed side simply
           doesn't change, so nothing can be registered until it clearly
           commits to a side.

        2. Spatial/temporal dedup guard (config.TRIPWIRE_DEDUP_RADIUS_PX /
           TRIPWIRE_DEDUP_WINDOW_SECONDS) — if a crossing in this same
           direction was already counted very recently and very close by,
           this one is suppressed. Fixes the case hysteresis alone can't:
           a loose NMS / occlusion split can leave two overlapping boxes
           for the SAME physical object, each tracked as its own
           persistent ID. Each one's own position history looks like a
           perfectly legitimate, independent crossing, so hysteresis on
           its own can't tell them apart from two real, separate objects
           — the dedup guard catches that by position+time instead.

        Horizontal mode (default): wire_pos is a y-pixel.
            "in"  = moving downward (top → bottom)
            "out" = moving upward   (bottom → top)
        Vertical mode: wire_pos is an x-pixel.
            "in"  = moving rightward (left → right)
            "out" = moving leftward  (right → left)

        Returns (crossed: bool, direction: "in" | "out" | None).
        """
        current_pos = cx if self.tripwire_orientation == "vertical" else cy
        self._last_seen[track_id] = now

        margin = config.TRIPWIRE_HYSTERESIS_PX
        if current_pos < wire_pos - margin:
            side = "before"
        elif current_pos > wire_pos + margin:
            side = "after"
        else:
            side = None  # inside the dead zone — ambiguous, don't update

        if side is None:
            return False, None

        prev_side = self._confirmed_side.get(track_id)
        if prev_side is None:
            # First time this track has been clearly on a side — record
            # it, but don't count a crossing on first confirmation.
            self._confirmed_side[track_id] = side
            return False, None

        if side == prev_side:
            return False, None

        # Confirmed side genuinely changed -> a real crossing by this
        # track's own history. Now check the dedup guard before counting.
        self._confirmed_side[track_id] = side
        direction = "in" if side == "after" else "out"

        recent = self._recent_crossings[direction]
        window = config.TRIPWIRE_DEDUP_WINDOW_SECONDS
        radius = config.TRIPWIRE_DEDUP_RADIUS_PX
        recent[:] = [(t, x, y) for (t, x, y) in recent if now - t <= window]
        for t, x, y in recent:
            if np.hypot(cx - x, cy - y) <= radius:
                # Almost certainly a duplicate detection of an object
                # whose crossing was already counted moments ago, right
                # next to this one — suppress it.
                return False, None

        recent.append((now, cx, cy))
        return True, direction

    def _log_plate(self, plate_text: str, vehicle_type: str):
        ts = datetime.now().strftime("%H:%M")
        self.plate_log.insert(0, {"num": plate_text, "type": vehicle_type, "ts": ts})
        self.plate_log = self.plate_log[: config.ANPR_LOG_MAX_ENTRIES]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _encode_jpeg(rgb_array: np.ndarray, quality: int = None) -> str:
    if quality is None:
        quality = config.JPEG_STREAM_QUALITY
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")
