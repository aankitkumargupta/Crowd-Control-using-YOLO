"""
api/server.py — FastAPI backend for the Event Command dashboard.

Performance optimisations for 8 GB RAM / single laptop:
  - Per-camera input resize  : C1/C2/C4 downscaled before YOLO (vehicles are big)
                               C3 kept at higher res for small-person detection
  - Frame skipping           : YOLO runs every N frames per camera (config.py)
  - ANPR disabled by default : saves ~500 MB EasyOCR model
  - JPEG quality tunable     : lower = less WebSocket bandwidth
"""

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from detection import load_model
from cameras.crowd_camera import CrowdCamera
from cameras.vehicle_camera import VehicleCamera
from cameras.anpr import get_anpr

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Event Command Analytics API")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
UPLOAD_DIR = Path(__file__).parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

anpr_reader = None
cameras: Dict[str, object] = {}

cam_state: Dict[str, dict] = {
    "c1": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
    "c2": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
    "c3": {
        "frame_b64": None,
        "heatmap_b64": None,
        "metrics": {},
        "confidence_pct": 0.0,
        "active": False,
    },
    "c4": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
}

ui_params: Dict[str, dict] = {cid: {} for cid in ("c1", "c2", "c3", "c4")}

_threads: Dict[str, Optional[threading.Thread]] = {cid: None for cid in cam_state}
_stop_flags: Dict[str, threading.Event] = {cid: threading.Event() for cid in cam_state}
_frame_counters: Dict[str, int] = {cid: 0 for cid in cam_state}

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


@app.on_event("startup")
def startup():
    global anpr_reader
    weights = Path(__file__).parent.parent / "models" / "yolo11n.pt"
    print(f"[startup] Loading YOLO from {weights} ...")

    # IMPORTANT: each camera gets its OWN YOLO model instance.
    # ultralytics' YOLO.track() is not thread-safe — tracker state
    # (model.predictor.trackers, persist=True buffers) lives on the
    # model/predictor object itself. Since each camera runs its own
    # background thread and all 4 cameras can call .track() at the
    # same moment, sharing a single model object across threads causes
    # tracker state from one camera to clobber another's mid-inference
    # — this is what was producing crashes/hangs and CPU/RAM spikes
    # during multi-camera streaming. Loading yolo11n.pt 4x is cheap
    # (a few MB each) compared to the correctness/stability cost of
    # sharing one model across concurrent threads.
    anpr_reader = get_anpr()
    cameras["c1"] = VehicleCamera(
        load_model(str(weights)), "c1", fps=25.0, anpr=anpr_reader
    )
    # C2 is people-only (no vehicle detection) — it only ever runs a
    # single .track() pass per frame now, so it doesn't need a second
    # model instance (that was only required to avoid the dual-pass
    # tracker conflict when C2 also detected vehicles) or an ANPR reader
    # (no vehicles means no plates to read).
    cameras["c2"] = VehicleCamera(load_model(str(weights)), "c2", fps=25.0, anpr=None)
    cameras["c3"] = CrowdCamera(load_model(str(weights)), fps=25.0)
    cameras["c4"] = VehicleCamera(load_model(str(weights)), "c4", fps=25.0, anpr=None)
    print(
        f"[startup] Ready. Frame skip={config.PROCESS_EVERY_N_FRAMES}, ANPR={'on' if config.ANPR_ENABLED else 'off'}"
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def serve_dashboard():
    return FileResponse(str(FRONTEND_DIR / "dashboard.html"))


@app.post("/upload/{cam_id}")
async def upload_video(cam_id: str, file: UploadFile = File(...)):
    if cam_id not in cam_state:
        return JSONResponse({"error": f"Unknown camera: {cam_id}"}, status_code=400)
    save_path = UPLOAD_DIR / f"{cam_id}.mp4"
    with open(save_path, "wb") as f:
        f.write(await file.read())
    _start_camera_thread(cam_id, str(save_path))
    return JSONResponse({"status": "ok", "cam_id": cam_id})


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.01)
                msg = json.loads(raw)
                cam_id = msg.get("cam_id")
                if cam_id in ui_params and "params" in msg:
                    ui_params[cam_id].update(msg["params"])
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass
            payload = _build_payload()
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------------------
# Background camera threads
# ---------------------------------------------------------------------------


def _start_camera_thread(cam_id: str, video_path: str):
    old_thread = _threads.get(cam_id)
    if old_thread and old_thread.is_alive():
        _stop_flags[cam_id].set()
        old_thread.join(timeout=3)
        if old_thread.is_alive():
            # The old thread didn't exit in time. Do NOT clear/reuse the
            # stop flag here — that would un-pause the still-running old
            # thread, which would then run concurrently with the new one
            # against the same `cam` object (corrupting counters/tracker
            # state, the exact class of bug this app was already fixed
            # for once — see the per-camera-model note in startup()).
            # Give it a new, independent stop flag and let the old thread
            # keep running until it notices the original flag is set and
            # exits on its own; it will just be ignored/orphaned.
            print(
                f"[{cam_id}] previous camera thread did not stop in time; "
                f"starting new thread with a fresh stop flag (old thread will "
                f"exit on its own and its output will be ignored)."
            )
    # Always use a brand-new Event for this generation of the thread so a
    # slow-to-exit old thread can never be accidentally un-paused by a
    # later reset() call clearing a flag it still holds a reference to.
    _stop_flags[cam_id] = threading.Event()
    _frame_counters[cam_id] = 0
    cameras[cam_id].reset()
    cam_state[cam_id]["active"] = True
    t = threading.Thread(target=_camera_loop, args=(cam_id, video_path), daemon=True)
    _threads[cam_id] = t
    t.start()


def _active_camera_count() -> int:
    return sum(1 for s in cam_state.values() if s["active"])


def _camera_loop(cam_id: str, video_path: str):
    """
    Per-camera processing loop with:
      - Frame skipping  : only runs YOLO every PROCESS_EVERY_N_FRAMES
      - Input resize    : C3 kept at higher res, C1/C2/C4 downscaled
      - Adaptive skip   : when >1 camera active, skips more aggressively
    """
    stop = _stop_flags[cam_id]
    cam = cameras[cam_id]

    # Per-camera input resolution cap (before YOLO)
    # C3 needs higher res to catch small people in a crowd
    # C1/C2/C4 vehicles are large — lower res is fine
    INPUT_W = {
        "c1": config.VEHICLE_INPUT_WIDTH,
        "c2": config.VEHICLE_INPUT_WIDTH,
        "c3": config.CROWD_INPUT_WIDTH,
        "c4": config.VEHICLE_INPUT_WIDTH,
    }[cam_id]

    while not stop.is_set():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[{cam_id}] Cannot open {video_path}")
            if _threads.get(cam_id) is threading.current_thread():
                cam_state[cam_id]["active"] = False
            return

        fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate resize dims maintaining aspect ratio
        if orig_w > INPUT_W:
            scale = INPUT_W / orig_w
            tgt_w = INPUT_W
            tgt_h = int(orig_h * scale)
        else:
            tgt_w, tgt_h = orig_w, orig_h

        print(f"[{cam_id}] {orig_w}x{orig_h} -> {tgt_w}x{tgt_h} @ {fps_cap:.1f}fps")

        frame_idx = 0

        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1

            # Adaptive frame skip — skip more when multiple cameras active
            active_cams = _active_camera_count()
            skip_n = config.PROCESS_EVERY_N_FRAMES
            if active_cams >= 3:
                skip_n = config.PROCESS_EVERY_N_FRAMES_MULTI  # more aggressive skip
            elif active_cams == 2:
                skip_n = max(config.PROCESS_EVERY_N_FRAMES, 2)

            if frame_idx % skip_n != 0:
                # Skip YOLO but maintain loop pace
                time.sleep(1.0 / fps_cap / skip_n)
                continue

            t0 = time.time()
            try:
                # Resize input frame to reduce memory + YOLO preprocessing cost
                if (tgt_w, tgt_h) != (orig_w, orig_h):
                    frame = cv2.resize(
                        frame, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA
                    )

                result = cam.process(frame, ui_params[cam_id])

                cam_state[cam_id]["frame_b64"] = result.get("frame_b64")
                cam_state[cam_id]["confidence_pct"] = result.get("confidence_pct", 0.0)
                cam_state[cam_id]["metrics"] = result.get("metrics", {})
                if cam_id == "c3":
                    cam_state[cam_id]["heatmap_b64"] = result.get("heatmap_b64")

            except Exception as e:
                print(f"[{cam_id}] frame error: {e}")

            # Pace loop to avoid spinning at 100% CPU between YOLO calls
            elapsed = time.time() - t0
            sleep = max(0.01, (1.0 / fps_cap) * skip_n - elapsed)
            time.sleep(sleep)

        cap.release()

    # Only this thread's own exit should flip `active` off — if a
    # newer thread has since taken over this cam_id (see the race-fix
    # note in _start_camera_thread), don't clobber its state.
    if _threads.get(cam_id) is threading.current_thread():
        cam_state[cam_id]["active"] = False


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------


def _build_payload() -> dict:
    c1 = cam_state["c1"]
    c2 = cam_state["c2"]
    c3 = cam_state["c3"]
    c4 = cam_state["c4"]
    m1 = c1.get("metrics", {})
    m2 = c2.get("metrics", {})
    m3 = c3.get("metrics", {})
    m4 = c4.get("metrics", {})

    # C2 and C4 are both people-only now, so count_in_people is just their
    # people count directly. Still read it explicitly (rather than the
    # generic count_in) so this keeps working even if either camera's
    # detection mode changes again later.
    people_inside = max(0, m2.get("count_in_people", 0) - m4.get("count_out_people", 0))
    breach_count = m3.get("breach_count", 0)
    alerts = {
        "critical": breach_count,
        "high": 1 if m3.get("conflict") else 0,
        "med": 1 if (m3.get("stagnant_count", 0) > 5) else 0,
        "low": 0,
    }

    return {
        "ts": time.time(),
        "cameras": {
            "c1": {
                "active": c1["active"],
                "frame_b64": c1["frame_b64"],
                "confidence_pct": c1["confidence_pct"],
                "total_in": m1.get("count_in", 0),
                "total_out": m1.get("count_out", 0),
                "rate_in": m1.get("rate_in_per_min", 0),
                "type_counts": m1.get("type_counts", {}),
                "plate_log": m1.get("plate_log", []),
            },
            "c2": {
                "active": c2["active"],
                "frame_b64": c2["frame_b64"],
                "confidence_pct": c2["confidence_pct"],
                # C2 is people-only — count_in/out are the people counts
                # directly (no vehicle pass to mix them up with).
                "total_in": m2.get("count_in_people", 0),
                "rate_in": m2.get("rate_in_per_min", 0),
                "people_in": m2.get("count_in_people", 0),
                "people_out": m2.get("count_out_people", 0),
            },
            "c3": {
                "active": c3["active"],
                "frame_b64": c3["frame_b64"],
                "heatmap_b64": c3.get("heatmap_b64"),
                "confidence_pct": c3["confidence_pct"],
                "count": m3.get("people_in_zone", 0),
                "density": m3.get("density", 0.0),
                "los_label": m3.get("los_label", "A · Free Flow"),
                "los_color": m3.get("los_color", "#16A34A"),
                "velocity": m3.get("avg_velocity_mps", 0.0),
                "stagnant": m3.get("stagnant_count", 0),
                "turbulence": m3.get("turbulence_pct", 0.0),
                "utilization": m3.get("utilization_pct", 0.0),
                "in_rate": m3.get("in_rate", 0),
                "out_rate": m3.get("out_rate", 0),
                "conflict": m3.get("conflict", False),
                "breach_count": m3.get("breach_count", 0),
                "breach_log": m3.get("breach_log", []),
                "grid_counts": m3.get("grid_counts", []),
                "trend_density": m3.get("trend_density", []),
                "trend_time": m3.get("trend_time", []),
                "trend_in_rate": m3.get("trend_in_rate", []),
                "trend_out_rate": m3.get("trend_out_rate", []),
            },
            "c4": {
                "active": c4["active"],
                "frame_b64": c4["frame_b64"],
                "confidence_pct": c4["confidence_pct"],
                "total_out": m4.get("count_out", 0),
                "rate_out": m4.get("rate_out_per_min", 0),
                "reentry": m4.get("count_in", 0),
            },
        },
        "summary": {
            "people_inside": people_inside,
            # Only C1 detects vehicles now (C2 is people-only).
            "total_vehicles": m1.get("count_in", 0),
            "alerts": alerts,
            "confidence_avg": round(
                sum(s["confidence_pct"] for s in cam_state.values())
                / max(sum(1 for s in cam_state.values() if s["active"]), 1),
                1,
            ),
        },
    }
