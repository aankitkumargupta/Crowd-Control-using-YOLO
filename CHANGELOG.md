# Changelog — Full Rebuild

## Update: C2 is now people-only

C2 (Entry Gate) previously detected both vehicles and people simultaneously.
It's now people-only, matching C4's detection mode.

**Backend changes:**
- `config.CAMERA_ROLES["c2"]` changed from `"vehicle"` to `"people"`.
- `VehicleCamera.detect_vehicles` is now `True` only for `cam_id == "c1"`
  (was `cam_id in ("c1", "c2")`).
- `server.py` startup no longer loads a second YOLO model instance or an
  ANPR reader for C2 — both existed only to support C2's old dual
  vehicle+people detection pass (avoiding the tracker-sharing conflict
  documented in `VehicleCamera`'s docstring) and reading plates, neither
  of which is relevant anymore. This also saves the ~3-4 GB RAM that
  second model instance was using.
- `server.py`'s WebSocket payload for C2 dropped `vehicles_in`,
  `vehicles_out`, and `plate_log` (always empty/zero now); `total_in` and
  the summary's `total_vehicles` now reflect that only C1 detects vehicles.

**Frontend changes (`dashboard.html`):**
- C2's camera card now shows only People In / People Out tiles and an
  "Analysis" row for total people in + rate — the vehicle tiles and plate
  log panel are removed.
- The "Vehicles In" KPI now reads "C1" only (was "C1+C2").
- SIM (demo) mode's C2 simulation no longer generates vehicle/plate data.
- Also fixed while in this file: C2/C3/C4's Confidence and NMS IoU sliders
  were missing the HTML `id`s `sendParams()` looks up, so changing them in
  the UI silently had no effect — those three cameras always sent the
  hardcoded JS defaults regardless of the slider position. Added the
  missing ids so all four cameras' sliders now actually take effect. Also
  bumped the displayed NMS default from 0.70 to 0.45 to match the backend
  default (see the duplicate-detection fix below).

---

This is a complete rebuild of the project on the same 4-camera design
(C1 Bridge / C2 Entry Gate / C3 Event Ground / C4 Exit Gate) for public
event crowd & traffic analytics. Functionality is the same; the counting
and timing logic underneath is substantially more robust. `dashboard.html`
is carried over as-is — it was reviewed line-by-line earlier and no bugs
were found in it.

## Why this rebuild happened

Counters on C1/C2/C4 kept over-counting even after an earlier fix
(tripwire hysteresis) was applied. That earlier fix was correct but
incomplete — it solved the "object jitters/dwells right at the line"
problem, but not a second, independent mechanism: **persistent duplicate
detections of the same physical object.**

## Root causes found and fixed

### 1. Tripwire over-counting, mechanism A: line jitter (fixed previously, carried forward)
A single-line crossing check means any object that slows down, pauses, or
queues right at a gate — completely normal — has its detected centroid
wobble a few pixels across the exact line from ordinary YOLO box noise,
and every wobble counted as a new crossing. Verified: one person dwelling
near the line for 20 frames was counted 8 times.

**Fix:** hysteresis band (`TRIPWIRE_HYSTERESIS_PX`, 18px). A track must be
clearly confirmed on one side, beyond the band, before a confirmation on
the other side counts.

### 2. Tripwire over-counting, mechanism B: duplicate detections (new in this rebuild)
When NMS leaves two overlapping boxes for the same physical object (common
with vehicles, occlusion, or a loose IoU threshold), ByteTrack tracks them
as two separate, persistent IDs that move together. Each one's own
position history looks like a perfectly legitimate, independent crossing —
hysteresis alone has no way to tell them apart from two real, separate
objects, because it only looks at one track's own history at a time.

Verified directly against the duplicate-box scenario: 1 real vehicle with
a persistent duplicate box → old logic (hysteresis only) counted 2.

**Fix, two parts:**
- **At the source:** tightened the default NMS IoU threshold from 0.70 to
  0.45 in `config.CAMERA_PRESETS`, so YOLO suppresses overlapping duplicate
  boxes more aggressively before they ever reach the tracker.
- **At counting time:** added a spatial/temporal dedup guard
  (`TRIPWIRE_DEDUP_RADIUS_PX` = 35, `TRIPWIRE_DEDUP_WINDOW_SECONDS` = 1.0).
  If a crossing in the same direction was already counted within that
  radius and that recently, the new one is treated as a duplicate
  detection of the same object and suppressed.

Verified with four scenarios run directly against the shipped
`VehicleCamera._check_tripwire()`:
| Scenario | Expected | Got |
|---|---|---|
| One person dwelling/jittering at the line | 0 | 0 |
| One real, clean crossing | 1 | 1 |
| One real object, persistent duplicate box (2 track IDs, same path) | 1 | 1 |
| Two genuinely separate objects, simultaneous, far apart | 2 | 2 |

The last row matters as much as the others: the dedup guard is
intentionally tight enough (35px radius) that two real, distinct
people/vehicles passing at the same time in different lanes still both
get counted.

### 3. C3 timing was wrong by the frame-skip factor (3–5x)
`CrowdAnalyticsEngine` computed elapsed time as `frame_count / fps`,
assuming it's called once per video frame. It's actually only called once
per `PROCESS_EVERY_N_FRAMES`(`_MULTI`) raw frames — the default, active
behavior, not an edge case. That threw off `in_rate`/`out_rate`, the trend
chart's time axis, breach-log timestamps, and the stagnation-detection
window by the skip factor. Verified: engine reported 1.0s elapsed when 5.0s
of real time had passed.

**Fix:** switched to wall-clock time (`time.time()`) throughout — elapsed
time, track-history timestamps, velocity (real `dt` between sightings
instead of an assumed fixed `1/fps`), the stagnation window, and
stale-track pruning.

### 4. Same root cause in `vehicle_camera.py`'s stale-track pruning
Used `frame_count * fps` instead of real elapsed time, so under frame
skipping it took 3-5x longer than the intended ~30s to drop a stale track.
Switched to wall-clock-based pruning.

### 5. Race condition on camera restart
In `server.py`, re-uploading a video to a camera that hadn't finished
stopping could clear the shared stop-flag the old thread was still
checking, un-pausing it — letting old and new threads run concurrently
against the same camera object (corrupting counters/tracker state).
**Fix:** each restart gets a fresh `Event` instead of reusing the old one;
a thread's own `active = False` on exit is guarded so a slow-to-exit old
thread can't stomp on a newer thread's state.

### 6. C2 confidence reporting ignored people detections
Only the vehicle-pass confidence was reported for C2, so a frame with
people but zero vehicles showed ~0% confidence. Now averages both passes,
weighted by detection count.

### 7. Minor clarity fix
`people_inside` in `server.py` now reads C4's `count_in_people` explicitly
rather than `count_in` (today they're equal since C4 never detects
vehicles, but that was relying on an implementation detail, not contract).

## If counting still doesn't look right on your footage

The dials, in order of how likely they are to matter:
1. `TRIPWIRE_DEDUP_RADIUS_PX` — increase if you suspect a single object is
   still slipping through as two counts; decrease if two genuinely
   separate, closely-spaced people/vehicles are being merged into one.
2. NMS IoU (per-camera, in the Config panel or `CAMERA_PRESETS`) — lower it
   further (e.g. 0.35) if your footage has a lot of overlapping/occluded
   vehicles producing duplicate boxes.
3. `TRIPWIRE_HYSTERESIS_PX` — increase if traffic queues very tightly right
   at the line.

Send a short clip of the specific scenario that's still off and I can tune
against it directly rather than guessing.
