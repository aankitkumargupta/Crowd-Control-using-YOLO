"""
metrics.py — Crowd analytics computation.
Zone occupancy, density/LOS, flow rates, early-warning signals, spatial grid.

No Streamlit, no OpenCV drawing — pure numbers. Safe to unit-test standalone.

NOTE on timing (bugfix):
The original version derived elapsed time as `frame_count / fps`, assuming
process_frame() is called once per *video* frame at the nominal fps. But
server.py applies frame skipping (PROCESS_EVERY_N_FRAMES /
PROCESS_EVERY_N_FRAMES_MULTI) — process_frame() is only called once every
N raw frames. That made elapsed time (and therefore in_rate/out_rate,
trend_time, the stagnation-detection window, and breach-log timestamps)
wrong by a factor of N whenever frame skipping is active (i.e. almost
always, since skip=3 is the default with 1-2 cameras and 5 with 3+).
Fixed by using wall-clock time (time.time()) throughout instead of
frame-count * nominal-fps.
"""

import time

import numpy as np

import config


def classify_los(density: float):
    """Return (label, hex_color) for a given crowd density (ppl/m²)."""
    for limit, label, color in config.LOS_BANDS:
        if density < limit:
            return label, color
    last = config.LOS_BANDS[-1]
    return last[1], last[2]


class CrowdAnalyticsEngine:
    """
    Stateful engine that accumulates data across frames for C3 (Event Ground).
    Call process_frame() once per *processed* frame; it returns a complete
    metrics dict. Timing is based on wall-clock time, so it stays correct
    regardless of how aggressively the caller skips frames.
    """

    def __init__(self, fps: float):
        self.fps = fps  # kept for reference/back-compat; not used for timing
        self.frame_count = 0
        self.start_time = None  # wall-clock time of first processed frame

        self.track_history = {}  # track_id -> list of (cx, cy, t)
        self.inside_zone_state = {}  # track_id -> bool
        self.last_seen_time = {}  # track_id -> wall-clock time last seen (pruning)

        self.total_in = 0
        self.total_out = 0
        self.in_timestamps = []
        self.out_timestamps = []

        self.breach_count = 0
        self.in_breach = False
        self.breach_log = []

        self.trend_time = []
        self.trend_density = []
        self.trend_in_rate = []
        self.trend_out_rate = []

    def process_frame(
        self, boxes, track_ids, zone_box, grid_rows, grid_cols, params
    ) -> dict:
        """
        Parameters
        ----------
        boxes      : Nx4 ndarray  xyxy pixel coords
        track_ids  : N  ndarray   integer track IDs
        zone_box   : (x1, y1, x2, y2) pixel coords of monitored zone
        grid_rows  : int
        grid_cols  : int
        params     : dict with keys
                        monitored_area_m2
                        max_safe_capacity
                        pixels_per_meter
                        critical_density_threshold
                        stagnation_time_threshold

        Returns
        -------
        dict  — everything the API / dashboard needs for this frame
        """
        now = time.time()
        if self.start_time is None:
            self.start_time = now
        self.frame_count += 1
        elapsed = now - self.start_time
        zx1, zy1, zx2, zy2 = zone_box

        current_count = len(track_ids)
        people_in_zone = 0
        velocities = []
        angles = []
        stagnant_count = 0
        grid_counts = [[0] * grid_cols for _ in range(grid_rows)]
        points_for_heatmap = []
        inside_flags = []

        stagnation_window_s = params["stagnation_time_threshold"]

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            points_for_heatmap.append((cx, cy))

            is_inside = (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2)
            inside_flags.append(is_inside)

            if is_inside:
                people_in_zone += 1
                gr = min(
                    int(((cy - zy1) / max(zy2 - zy1, 1)) * grid_rows), grid_rows - 1
                )
                gc = min(
                    int(((cx - zx1) / max(zx2 - zx1, 1)) * grid_cols), grid_cols - 1
                )
                grid_counts[gr][gc] += 1

            history = self.track_history.setdefault(track_id, [])
            history.append((cx, cy, now))
            if len(history) > config.TRACK_HISTORY_CAP:
                del history[: len(history) - config.TRACK_HISTORY_CAP]
            self.last_seen_time[track_id] = now

            was_inside = self.inside_zone_state.get(track_id)
            if was_inside is not None:
                if is_inside and not was_inside:
                    self.total_in += 1
                    self.in_timestamps.append(now)
                elif not is_inside and was_inside:
                    self.total_out += 1
                    self.out_timestamps.append(now)
            self.inside_zone_state[track_id] = is_inside

            if len(history) > 1:
                prev_cx, prev_cy, prev_t = history[-2]
                dx, dy = cx - prev_cx, cy - prev_cy
                dt = now - prev_t
                dist_px = float(np.hypot(dx, dy))
                if is_inside and dt > 0:
                    velocities.append(dist_px / dt)
                    if dist_px > 2:
                        angles.append(np.arctan2(dy, dx))

            if is_inside:
                # Find the earliest history point still within the
                # stagnation window (real seconds, not frame counts).
                window_start = now - stagnation_window_s
                pts_in_window = [p for p in history if p[2] >= window_start]
                if len(pts_in_window) >= 2 and (now - pts_in_window[0][2]) >= (
                    stagnation_window_s * 0.8
                ):
                    net_disp = float(
                        np.hypot(
                            pts_in_window[-1][0] - pts_in_window[0][0],
                            pts_in_window[-1][1] - pts_in_window[0][1],
                        )
                    )
                    if net_disp < config.STAGNATION_PX_THRESHOLD:
                        stagnant_count += 1

        # ── density & capacity ──
        area = params["monitored_area_m2"]
        density = people_in_zone / area if area > 0 else 0.0
        los_label, los_color = classify_los(density)
        capacity = params["max_safe_capacity"]
        utilization_pct = (people_in_zone / capacity * 100) if capacity > 0 else 0.0

        # ── flow & movement (60s rolling window, real wall-clock seconds) ──
        self.in_timestamps = [t for t in self.in_timestamps if now - t <= 60]
        self.out_timestamps = [t for t in self.out_timestamps if now - t <= 60]
        in_rate = len(self.in_timestamps)
        out_rate = len(self.out_timestamps)
        conflict = (
            in_rate >= config.CONFLICT_RATE_THRESHOLD
            and out_rate >= config.CONFLICT_RATE_THRESHOLD
        )

        avg_velocity_mps = 0.0
        ppm = params["pixels_per_meter"]
        if velocities and ppm > 0:
            avg_velocity_mps = (sum(velocities) / len(velocities)) / ppm

        cumulative_footfall = self.total_in - self.total_out

        # ── turbulence ──
        turbulence_pct = 0.0
        if len(angles) >= 2:
            cos_sum = sum(np.cos(a) for a in angles)
            sin_sum = sum(np.sin(a) for a in angles)
            resultant = float(np.hypot(cos_sum, sin_sum)) / len(angles)
            turbulence_pct = (1 - resultant) * 100

        # ── breach detection ──
        if density >= params["critical_density_threshold"]:
            if not self.in_breach:
                self.breach_count += 1
                self.breach_log.append(
                    {
                        "time": f"{elapsed:.1f}s",
                        "density": f"{density:.2f}",
                    }
                )
                self.breach_log = self.breach_log[-20:]
            self.in_breach = True
        else:
            self.in_breach = False

        # ── trend ──
        self.trend_time.append(elapsed)
        self.trend_density.append(density)
        self.trend_in_rate.append(in_rate)
        self.trend_out_rate.append(out_rate)
        if len(self.trend_time) > config.TREND_WINDOW:
            self.trend_time = self.trend_time[-config.TREND_WINDOW :]
            self.trend_density = self.trend_density[-config.TREND_WINDOW :]
            self.trend_in_rate = self.trend_in_rate[-config.TREND_WINDOW :]
            self.trend_out_rate = self.trend_out_rate[-config.TREND_WINDOW :]

        # ── prune stale tracks ──
        # ByteTrack assigns new IDs whenever a track is lost and re-acquired
        # (occlusion, frame skipping, looping video). Without this,
        # track_history / inside_zone_state / last_seen_time grow forever
        # and slowly exhaust RAM over a long-running session. Pruning is
        # now based on real elapsed seconds, so it's correct regardless of
        # how many frames are being skipped per processed call.
        stale_after_seconds = 30
        stale_ids = [
            tid
            for tid, last in self.last_seen_time.items()
            if now - last > stale_after_seconds
        ]
        for tid in stale_ids:
            self.track_history.pop(tid, None)
            self.inside_zone_state.pop(tid, None)
            self.last_seen_time.pop(tid, None)

        return {
            "elapsed_seconds": elapsed,
            "current_count": current_count,
            "people_in_zone": people_in_zone,
            "points_for_heatmap": points_for_heatmap,
            "inside_flags": inside_flags,
            "grid_counts": grid_counts,
            "density": density,
            "los_label": los_label,
            "los_color": los_color,
            "utilization_pct": utilization_pct,
            "in_rate": in_rate,
            "out_rate": out_rate,
            "conflict": conflict,
            "avg_velocity_mps": avg_velocity_mps,
            "total_in": self.total_in,
            "total_out": self.total_out,
            "cumulative_footfall": cumulative_footfall,
            "stagnant_count": stagnant_count,
            "turbulence_pct": turbulence_pct,
            "breach_count": self.breach_count,
            "breach_log": self.breach_log,
            "trend_time": list(self.trend_time),
            "trend_density": list(self.trend_density),
            "trend_in_rate": list(self.trend_in_rate),
            "trend_out_rate": list(self.trend_out_rate),
        }
