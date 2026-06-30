# Kumbh Crowd Analytics  

Multi-camera event operations dashboard for managing crowd safety and
traffic flow at a public event, with real-time crowd analytics, vehicle
counting, and number plate recognition.

---

## Project Structure

```
event-command/
│
├── api/
│   ├── __init__.py
│   └── server.py               ← FastAPI + WebSocket backend
│
├── cameras/
│   ├── __init__.py
│   ├── anpr.py                 ← Number plate OCR via EasyOCR
│   ├── crowd_camera.py         ← C3: crowd detection, heatmap, density metrics
│   └── vehicle_camera.py       ← C1, C2, C4: vehicle/people counting, tripwire
│
├── frontend/
│   └── dashboard.html          ← Single-file HTML dashboard
│
├── models/
│   └── yolo11n.pt              ← YOLO detection weights
│
├── uploads/                    ← Video clips saved here on upload
│   ├── c1.mp4
│   ├── c3.mp4
│   └── c4.mp4
│
├── config.py                   ← All tunable defaults and constants
├── detection.py                ← YOLO loading, tracking, drawing helpers
├── metrics.py                  ← Crowd analytics engine (pure Python)
├── requirements.txt
├── CHANGELOG.md                ← What changed in this rebuild, and why
└── README.md
```

---

## Setup

```bash
# 1. Create environment
conda create -n event-cmd python=3.10 -y
conda activate event-cmd

# 2. Navigate to project
cd "C:\Users\aanki\Downloads\event-command"

# 3. Install dependencies
pip install -r requirements.txt
```

> Note: EasyOCR downloads ~100 MB of language weights on first run.
> To skip ANPR entirely, set `ANPR_ENABLED = False` in `config.py`
>
> On Windows, if your folder path contains spaces, keep it in quotes as
> shown above — otherwise PowerShell/cmd will split it into separate
> arguments and `cd` will fail.

---

## Running

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

Then open **http://localhost:8000** in your browser.

To stop the server press `Ctrl + C` in the terminal.

---

## Dashboard — Two Modes

The dashboard auto-detects which mode to run:

**LIVE** — backend is running at localhost:8000. Videos are uploaded to the
server, YOLO processes each frame, annotated frames with bounding boxes stream
back via WebSocket. All metrics are real.

**SIM** — backend is not running. Dashboard shows simulated data so the UI
can be demonstrated without a server. The badge in the top-right shows
`LIVE` or `SIM MODE` so you always know which is active.

---

## Camera Roles

```
C1 (Bridge)  →  C2 (Entry Gate)  →  C3 (Event Ground)  →  C4 (Exit Gate)
  Vehicles         People only          People only           People only
```

| Camera | Location     | Detects              | Counts                         |
|--------|--------------|----------------------|--------------------------------|
| C1     | Bridge       | Vehicles             | Inflow by type + plates        |
| C2     | Entry Gate   | People only          | Entry count                    |
| C3     | Event Ground | People only          | Full crowd analytics + heatmap |
| C4     | Exit Gate    | People only          | Exit count                     |

**People currently inside = C2 entries − C4 exits**

Past the Entry Gate (C2), only people walk — no vehicles reach C3 or C4.

---

## What to Upload per Camera

| Camera | Best video to upload | What the system looks for |
|--------|---------------------|--------------------------|
| C1 | Road or bridge overhead shot with moving vehicles | Cars, buses, trucks crossing the tripwire line |
| C2 | Gate-level shot, people entering | People crossing the entry line |
| C3 | Open crowd area, angled or overhead | People density, movement, heatmap |
| C4 | People walking out through a gate | People crossing exit tripwire |

For a quick single-camera demo, upload any crowd video to **C3** —
it activates the most metrics on the dashboard.

You can also upload the same video to multiple cameras to see all
panels live during a demo — the system will not complain.

---

## Config Panel (per camera)

Each camera card on the dashboard has a **⚙ Config** button that opens
a settings panel. Changes send immediately to the backend via WebSocket.

### Detection Tuning
| Control | Default | What it does |
|---------|---------|-------------|
| Confidence | 0.40 | Minimum YOLO detection confidence. Lower = more detections, more false positives |
| NMS IoU | 0.45 | Lower = stricter suppression of overlapping/duplicate boxes for the same object. Higher = more permissive, but raises the risk of the same object being detected as two separate boxes |
| Resolution (imgsz) | 640 | YOLO inference resolution. Higher = more accurate, slower |
| Test-Time Augmentation | Off | Better recall on hard angles. Only use on powerful hardware |

### ByteTrack
| Control | Default | What it does |
|---------|---------|-------------|
| Buffer (frames) | 30 | How long a lost track stays alive before being dropped |
| Match Threshold | 0.80 | Higher = stricter re-identification of existing tracks |
| Low-Conf Threshold | 0.10 | Minimum confidence for low-confidence track candidates |

### Tripwire Counting (C1, C2, C4 — `config.py`, not exposed in UI yet)
| Setting | Default | What it does |
|---------|---------|-------------|
| `TRIPWIRE_HYSTERESIS_PX` | 18 | Band (in pixels, each side of the line) a track must clearly cross before a count registers. Prevents re-counting an object that slows down or queues right at the line. |
| `TRIPWIRE_DEDUP_RADIUS_PX` | 35 | If another crossing in the same direction was just counted within this many pixels, this one is treated as a duplicate detection of the same object and suppressed. |
| `TRIPWIRE_DEDUP_WINDOW_SECONDS` | 1.0 | How recent a nearby crossing has to be for the dedup guard above to apply. |

If you see over-counting on real footage at a gate where traffic queues
very tightly, or under-counting where two distinct objects pass close
together, these three are the dials to adjust — keep `TRIPWIRE_DEDUP_RADIUS_PX`
smaller than the typical real-world gap between two separate people/vehicles.

### Zone Boundary (all cameras)
Defines the monitored area as a box on the frame as a percentage of frame size.
Occupancy and entry/exit counts are measured against this boundary.

### Heatmap Settings (C3 only)
| Control | Default | What it does |
|---------|---------|-------------|
| Decay Rate | 0.92 | Lower = trails fade faster, only recent activity shown |
| Point Radius (px) | 35 | Size of each person's heat blob |
| Colormap | JET | Colour scheme: JET, HOT, INFERNO, TURBO |

### Mass-Gathering Calibration (C3 only)
| Control | Default | What it does |
|---------|---------|-------------|
| Zone Area (m²) | 100 | Real-world area of the monitored zone |
| Max Safe Capacity | 250 | Used to calculate capacity utilization % |
| Scale (px/meter) | 50 | Converts pixel velocity to m/s |
| Critical Density | 4.0 | Density (ppl/m²) that triggers a breach alert |
| Stagnation Threshold (s) | 5 | Time before a stationary person is flagged |
| Grid Layout | 3×3 | Spatial breakdown grid: 2×2, 3×3, or 4×4 |

---

## Camera Angle Presets

Two presets are available in each camera's Config panel.
Selecting a preset fills all 7 detection parameters at once.
Every slider stays manually tunable after applying a preset.

| Preset | Confidence | Resolution | NMS IoU | TTA | Buffer | Best for |
|--------|-----------|------------|---------|-----|--------|----------|
| Angled / Oblique | 0.40 | 640 | 0.45 | Off | 30 | Side-on cameras |
| Top-Down | 0.25 | 1280 | 0.45 | On | 60 | Overhead cameras |

---

## Level of Service (Fruin Scale) — C3

| LOS | Density | Label | Colour |
|-----|---------|-------|--------|
| A | < 1.0 ppl/m² | Free Flow | Green |
| B | < 2.0 ppl/m² | Comfortable | Green |
| C | < 3.0 ppl/m² | Restricted | Amber |
| D | < 4.0 ppl/m² | Dense | Amber |
| E | < 6.0 ppl/m² | Very Dense | Red |
| F | ≥ 6.0 ppl/m² | Crush Risk | Dark Red |

---

## Performance Settings (config.py)

These constants control how aggressively the system reduces CPU and RAM usage.
They are the primary levers for tuning performance on different hardware.

```python
# Frame skipping — YOLO runs on 1 out of every N frames
PROCESS_EVERY_N_FRAMES       = 3   # when 1-2 cameras are active
PROCESS_EVERY_N_FRAMES_MULTI = 5   # when 3+ cameras are active

# Input frame resize before YOLO (maintains aspect ratio)
CROWD_INPUT_WIDTH            = 960  # C3 — higher res needed for small people
VEHICLE_INPUT_WIDTH          = 640  # C1/C2/C4 — vehicles are large, 640 is enough

# WebSocket JPEG quality (1-100)
JPEG_STREAM_QUALITY          = 60   # lower = smaller payload, faster streaming
```

All rate, trend, and timing calculations (C3's people/min, the trend chart,
stagnation detection, stale-track cleanup) are based on real wall-clock time,
not on frame count, so they stay accurate regardless of these settings —
turn frame skipping up as far as your hardware needs without it affecting
accuracy of the numbers, only how often the picture visually updates.

### How frame skipping works
YOLO is skipped on non-processed frames entirely — the loop just sleeps.
The dashboard receives frames at 5fps via WebSocket regardless, so skipping
does not visibly affect the dashboard refresh rate. It only reduces the
frequency of detection updates.

### How input resize works
The raw video frame is resized to the configured width before being passed
to YOLO. YOLO performs its own internal resize to `imgsz` as well — this
is an additional pre-resize purely to reduce memory consumption.
C3 is kept at 960px so small people in a crowd remain detectable.
C1/C2/C4 use 640px since vehicles are large objects.

### Tuning for your hardware

| Hardware | `PROCESS_EVERY_N_FRAMES` | `CROWD_INPUT_WIDTH` | `VEHICLE_INPUT_WIDTH` | `JPEG_STREAM_QUALITY` |
|----------|--------------------------|---------------------|-----------------------|-----------------------|
| 8 GB RAM, no GPU | 3 / 5 (multi) | 960 | 640 | 60 |
| 16 GB RAM, no GPU | 2 / 3 (multi) | 1280 | 960 | 75 |
| 16 GB RAM + GPU | 1 / 1 | 1920 | 1280 | 85 |
| 32 GB RAM + GPU | 1 / 1 | 1920 | 1920 | 90 |

### Reverting to full quality on powerful hardware

Edit these values in `config.py`:

```python
PROCESS_EVERY_N_FRAMES       = 1     # process every single frame
PROCESS_EVERY_N_FRAMES_MULTI = 1     # no difference between 1 and multi-camera

CROWD_INPUT_WIDTH            = 1920  # full 1080p for C3
VEHICLE_INPUT_WIDTH          = 1280  # full width for vehicle cameras

JPEG_STREAM_QUALITY          = 85    # higher quality annotated frames
```

In the dashboard Config panel also set:
- **Resolution (imgsz)** → `1280` or `1536` for C3
- **Resolution (imgsz)** → `960` or `1280` for C1/C2/C4
- **Test-Time Augmentation** → On for C3

### Enabling GPU (CUDA)

If your machine has an NVIDIA GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

YOLO automatically detects and uses the GPU — no code changes needed.
With GPU, all 4 cameras can run at full resolution and full FPS.

### RAM tip for 8 GB machines

Disable ANPR to free ~500 MB immediately:

```python
# In config.py
ANPR_ENABLED = False
```

Restart the server after any config.py change.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Serves dashboard.html |
| POST | `/upload/{cam_id}` | Upload video for c1 / c2 / c3 / c4 |
| WS | `/ws` | Streams JSON frame data at ~5 fps |

### WebSocket — params message (dashboard → server)
```json
{
  "cam_id": "c3",
  "params": {
    "confidence_threshold": 0.25,
    "nms_iou": 0.45,
    "imgsz": 1280,
    "use_tta": true,
    "track_buffer": 60,
    "match_thresh": 0.70,
    "track_low_thresh": 0.05,
    "monitored_area_m2": 100,
    "max_safe_capacity": 250,
    "critical_density_threshold": 4.0,
    "stagnation_time_threshold": 5,
    "grid_rows": 3,
    "grid_cols": 3
  }
}
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| ultralytics | ≥ 8.4.0 | YOLO11 detection + ByteTrack tracking |
| opencv-python | ≥ 4.8.0 | Frame reading, drawing, JPEG encoding |
| fastapi | ≥ 0.110.0 | REST API + WebSocket server |
| uvicorn | ≥ 0.29.0 | ASGI server |
| python-multipart | ≥ 0.0.9 | Required for FastAPI file uploads |
| easyocr | ≥ 1.7.0 | Number plate OCR (set ANPR_ENABLED=False to skip) |
| numpy | ≥ 1.24 | Array math |
| pandas | ≥ 2.0 | Data utilities |



# Dashboard Feature Reference

---

## 1. Camera Feed Cards (C1–C4)

Each camera card shows a live/simulated video feed plus a set of tiles
underneath. The four cameras represent four points along the physical
event corridor:

```
Main Road (C1) → Entry Gate (C2) → Ghat / Event Ground (C3) → Exit Gate (C4)
```

### C1 — Bridge / Main Road (vehicles only)
| Tile | Meaning |
|---|---|
| **In** | Vehicles crossing the tripwire heading toward the venue. Counted once per tracked vehicle. |
| **Out** | Vehicles crossing the same line in reverse. |
| **Cars / Buses / Trucks** | Per-type breakdown of inbound vehicles, by YOLO class. |
| **/min** | Inbound vehicle crossings in the trailing 60 seconds — a live rate, not a cumulative total. |
| **Plate log** | Last few ANPR-read plates with vehicle type and timestamp (only if ANPR is enabled). |

### C2 — Entry Gate (people only, on this build)
| Tile | Meaning |
|---|---|
| **Ppl In** | People crossing the entry tripwire, heading in. |
| **Ppl Out** | People crossing the same line, heading back out (rare — usually confusion or a wrong turn). |
| **Total In** | Cumulative people entries through C2 since the feed started. |
| **/min** | Inbound people crossings in the trailing 60 seconds. |

### C3 — Ghat / Event Ground (full crowd analytics)
| Tile | Meaning |
|---|---|
| **Zone In / Zone Out** | People entering/leaving the *monitored zone boundary* (not the whole frame) — trailing 60s rate. |
| **In Zone** | How many people are inside the zone boundary *right now*, this frame. |
| **ppl/m²** | Density = in-zone count ÷ configured zone area. This is the number that drives almost everything else on this dashboard (LOS, breaches, radar, recommendations). |
| **m/s** | Average walking speed of tracked people inside the zone. Low speed at high density is the classic precursor to a crowd crush. |
| **LOS** | Fruin Level-of-Service letter grade (A–F) derived from density — see table below. |

### C4 — Exit Gate (people only)
| Tile | Meaning |
|---|---|
| **Out** | People crossing the exit tripwire, leaving the venue. |
| **Re-entry** | People crossing the same line backward (walking back in through the exit). A rising number usually means gate confusion or backflow — worth flagging operationally. |
| **/min** | Outbound crossings in the trailing 60 seconds. |

---

## 2. Key Metrics (KPI row)

| KPI | Meaning | Why it matters |
|---|---|---|
| **People Inside** | C2 entries − C4 exits. | Best live estimate of how many people are currently on-site. |
| **Crowd Risk** | The Fruin LOS letter (A–F) for C3. | One-glance "is this safe right now" indicator. |
| **Active Alerts** | Count of unresolved critical/high/medium alerts across all feeds. | Tells an operator if anything needs attention *right now*. |
| **Vehicles In** | C1 + C2 vehicle inflow combined. | Total vehicle pressure on the road/gate. |
| **Density** | Live ppl/m² in the C3 zone. | The primary safety metric — feeds the LOS grade and breach alerts. |
| **Avg Velocity** | Mean walking speed in the C3 zone. | A crowd that's dense *and* slow is far more dangerous than one that's dense but still moving. |
| **Stagnant** | People who haven't moved beyond the stagnation threshold (default 5s). | Identifies localized "stuck" pockets even if overall density looks fine. |
| **AI Confidence** | Average YOLO detection confidence across active feeds. | A trust/quality indicator for the numbers above — low confidence means treat the other metrics with caution. |

---

## 3. Operational Flow (Pipeline)

A left-to-right diagram of C1 → C2 → C3 → C4 showing the running count at
each stage and whether that stage is currently active (lit up) or idle
(greyed out). The connecting lines light up blue only when *both* endpoints
are active — a quick visual check that the whole corridor is being
monitored, not just isolated cameras.

**Capacity Utilization bar** below it = C3's current count ÷ its configured
max safe capacity. Green → amber → red as it climbs toward 100%.

---

## 4. Early Warning Signals (C3)

| Signal | Meaning |
|---|---|
| **Turbulence Index** | % of "directional chaos" — how much people's movement directions disagree with each other. High turbulence = people pushing past each other / no clear flow direction, an early sign of crowd stress before density alone would flag it. |
| **Threshold Breaches** | Count of times density has crossed the critical-density threshold since the session started. Each breach is logged with a timestamp in the Breach Log. |
| **Boundary Flow (Conflict)** | Flags when inbound and outbound rates are *both* high at the same time at the zone boundary — i.e., people trying to enter and leave through the same congested area simultaneously. |

---

## 5. Crowd Flow Trend, Spatial Grid, Incident Feed

- **Crowd Flow Trend chart**: rolling line chart of density (blue), entry
  rate (green), exit rate (red) over the session. Useful for spotting
  *trends* (steadily rising density) rather than just point-in-time values.
- **Breach Log**: timestamped list of every density breach — a paper trail
  for after-action review.
- **Spatial Grid**: divides the C3 zone into a 2×2 / 3×3 / 4×4 grid and
  shows the density in each cell. This catches *localized* crowding that a
  single zone-wide average would hide — e.g. one corner at crush density
  while the rest of the zone is comfortable.
- **Incident Feed + Alert donut**: a running log of every alert raised
  (breach, conflict, surge), plus a donut breakdown by severity
  (Critical / High / Medium / Low) for a fast situational summary.

---

## 6. Gate Flow Monitor (table + bar chart)

Per-gate comparison of entry vs. exit rate for C1 (Bridge), C2 (Entry,
people), and C4 (Exit):

| Column | Meaning |
|---|---|
| **Entry / Exit per hr** | Live in/out counts for that gate. |
| **Net Flow** | Entry − Exit. A large positive net flow at a single gate, sustained over time, is what eventually drives C3's density up. |
| **Load** | How close that gate's current rate is to a reasonable per-gate reference capacity. Used purely as a relative "how busy is this gate" indicator. |
| **Status pill** | Normal / Moderate / High / Critical, derived from Load %. |

The bar chart underneath plots Entry vs. Exit for each gate side by side —
a faster visual read than the table alone.

---

## 7. Crowd Flow Velocity Monitor

Line chart of C3's average movement speed, converted to **metres per
minute** (the unit used in the original safety mock-up). A red alert banner
appears automatically if speed drops below **0.5 m/min**, which is treated
as the stampede/crush-risk threshold — at that speed, the crowd is
effectively stationary while still under inbound pressure, which is the
most dangerous combination.

---

## 8. Zone Risk Radar

A five-axis radar chart for the C3 zone, each axis normalized 0–1 (higher
= riskier):

| Axis | Derived from |
|---|---|
| **Density** | Current density ÷ critical density threshold. |
| **Velocity Risk** | Inverted speed — slower movement = higher risk score. |
| **Pressure** | Current capacity utilization %. |
| **Turbulence** | The turbulence index described above. |
| **Exit Gap** | The imbalance between in-rate and out-rate at the zone boundary — a large gap either way signals the zone is filling or draining fast. |

The shape of the polygon, not any single axis, is the point — a radar
that's "spiky" on one axis only tells a different operational story than
one that's uniformly elevated across all five.

---

## 9. AI Crowd Intervention Recommendations

A rules-based (not ML-generated) list of suggested actions, triggered
directly by the real signals above:

| Trigger | Recommendation generated | Priority |
|---|---|---|
| Density ≥ critical threshold / breach active | Reduce inflow at Entry Gate | P1 |
| Boundary conflict (in & out rates both high) | Separate inbound/outbound flow | P1 |
| Velocity < 0.5 m/min | Open secondary egress | P1 |
| Turbulence ≥ 30% | Deploy crowd marshals | P2 |
| Stagnant count > 2 | Investigate stagnation cluster | P2 |
| Utilization ≥ 70% | Broadcast capacity advisory | P3 |

Every card carries a **Human-in-loop** note: this list is advisory only —
nothing here triggers automated action, an operator must approve and
execute manually. P1 = act now, P2 = act soon, P3 = informational/monitor.

---

## 10. Crowd Composition Analysis *(placeholder)*

Intended to show demographic mix (children, seniors, differently-abled,
etc.) for medical/accessibility planning. **Not wired to live data** — the
current vision pipeline only detects "person," with no age/mobility
classifier. The panel is left visible but explicitly labeled
"not yet connected" rather than showing invented numbers.

---

## 11. Environmental Conditions *(demo values)*

Temperature, humidity, wind speed, rain forecast. **No weather/IoT sensor
is connected** in this build — the values shown are static demo numbers
for layout/demo purposes only, each tagged "demo value." Wire a real
weather API or on-site sensor feed to make this panel live.

---

## 12. Crowd Flow — Actual vs Projected

- **Actual** (solid blue line + fill): C3's real in-zone people count over
  time, sample by sample.
- **Projected** (dashed purple line): a simple linear extrapolation of the
  last few samples' trend, projected forward — *not* a trained forecasting
  model, just a short-horizon "if this trend continues" line.
- **Current / Peak Est. / Peak Time / Peak Risk** stat strip: pulled
  straight off the actual+projected series — Peak Risk is a simple
  density × turbulence composite score (0–10), not a separate sensor.

---

## 13. Live Crowd Status Map (Corridor Map)

A schematic diagram — **not GPS/satellite** — of the physical flow path:

```
Main Road (C1) → Entry Gate (C2) → Ghat (C3) → Exit Gate (C4)
```

Each point has a **blinking status dot** (green/amber/red, ping animation)
reflecting that point's real current load, plus its live metric underneath
(e.g. vehicles/min, people/min, density). The connecting lines have a
moving gradient "flow" animation whose speed reflects how busy that segment
currently is (faster shimmer = busier). This replaced an earlier
placeholder that assumed real lat/long zone data, which doesn't exist for
this single-corridor layout — a schematic is the honest representation of
what's actually being monitored.

---

## 14. Camera Load Comparison (bar chart)

Side-by-side bar chart of all four cameras' current load, each normalized
to its **own** reasonable scale (vehicles/min for C1, people/min for C2,
occupancy % for C3, exits/min for C4). This is deliberately *not* one
shared scale — comparing "20 vehicles/min" to "85% occupancy" directly
wouldn't mean anything, so each bar is scored 0–100% against its own
realistic reference point, making "how loaded is each point right now,
relatively speaking" the actual comparison being shown.

---

## 15. Zone Status — All Cameras

A per-camera status list (Main Road, Entry Gate, Ghat, Exit Gate), each
with a load bar, a status pill, and the relevant real metric/rate. This is
the single place to scan all four monitoring points' health in one glance,
without needing to look at each camera card individually.

---

## Status Pill Logic (used throughout)

Most status pills (Gate Flow, Zone Status, Corridor Map) use the same
banding logic against a "load %" figure local to that metric:

| Load % | Status |
|---|---|
| ≥ 85% | **CRITICAL** (red) |
| 60–84% | **HIGH** (amber) |
| 35–59% | **MODERATE** (yellow/amber) |
| < 35% | **NORMAL** (green) |

For C3 specifically, "load %" = capacity utilization (count ÷ max safe
capacity). For C1/C2/C4, "load %" = current rate ÷ a reasonable reference
rate for that gate type (these reference rates are tunable, not hard
backend limits).

---

## Fruin Level of Service (LOS) — C3 density grading

| LOS | Density | Label | Colour |
|---|---|---|---|
| A | < 1.0 ppl/m² | Free Flow | Green |
| B | < 2.0 ppl/m² | Comfortable | Green |
| C | < 3.0 ppl/m² | Restricted | Amber |
| D | < 4.0 ppl/m² | Dense | Amber |
| E | < 6.0 ppl/m² | Very Dense | Red |
| F | ≥ 6.0 ppl/m² | Crush Risk | Dark Red |

This is a standard pedestrian-safety scale (Fruin), not a custom metric —
useful context if explaining the dashboard to someone unfamiliar with
crowd-safety terminology.

---

## A note on what's real vs. placeholder

To keep this dashboard trustworthy, every panel falls into one of three
buckets:

1. **Live, real data** — Gate Flow, Velocity, Radar, Recommendations,
   Predicted-vs-Actual, Corridor Map, Camera Comparison, Zone Status. All
   driven by the actual camera/backend pipeline (or its SIM-mode
   equivalent) — nothing here is invented.
2. **Explicitly flagged placeholder** — Crowd Composition (no demographic
   classifier exists), Environmental Conditions (no sensor feed exists,
   shown as static demo values). Both are labeled in the UI so they're
   never mistaken for live readings.
3. **SIM mode fallback** — if the backend isn't reachable, *all* panels
   show simulated data instead, and the top-right badge switches from
   `LIVE` to `SIM MODE` so it's always clear which one you're looking at.