# Week 6: evidence capture, event log, health heartbeat, alarm outputs and HUD

**Last updated:** 5 Dec 2026. Built from `W5_W6_PLAN_REVIEW.md` (5 Dec), Week 6 points 1–7.

## Scope (to confirm with the mentor)
The team plan quotes "relay / Ethernet / operator telemetry, interfaces unresolved". The Honeywell slides of 3 Nov list
W6 as **evidence capture, event logs, HUD**. This build covers the slide scope. It also covers the parts of the
telemetry scope that do not need hardware: the output definitions, the message fields and the heartbeat. The
physical relay or Ethernet port waits for the hardware choice. Parked (review point 7): smoke/steam model, two
cameras, fire growth trend. Running on the AM62A is a dependency (W8 board integration), not a W6 deliverable.

## What it does
`src/reporting/` reads the results of the flame alarm (Week 2), the camera checks (Week 5) and the zone monitor
(Week 4). It **never changes them**: on the integration clip, flame boxes were identical with and without Week 6 on
all 1,100 frames. Turn it on with `--events`:

```
python scripts/live_flame.py --model flame.onnx --source 0 --tamper --camera-id cam1 --zones zones.json --events
python scripts/tamper_monitor.py --source 0 --camera-id cam1 --events          # camera checks only, no model
```

Everything goes to `results/events/<camera-id>/` (or `--event-dir`), which is kept across runs and power cuts:

| File | Content |
|---|---|
| `events.csv` | append-only event log, one CSV per camera |
| `evidence/` | a clip before and after every FIRE, FAULT, ZONE_OBSTRUCTED and FIRE_HIDDEN |
| `heartbeat.jsonl` | a health line every 10 s |
| `outputs.csv` | every change of the FIRE and FAULT outputs |

## Event log (`events.csv`)
One row when an event **starts** and one when it **ends**, so an event that is still open when the power goes is not
lost. Instant events (no duration) have a single row.

| Field | Meaning |
|---|---|
| `event_id` | `<camera>-<session>-<n>`, unique |
| `phase` | `start`, `end`, `instant`, or `interrupted` (see power cuts) |
| `time_local`, `start_local`, `end_local` | wall-clock times with time zone |
| `start_s`, `end_s`, `duration_s` | session time (video time for files) |
| `camera_id` | |
| `event_type` | `FIRE`, `FAULT`, `UNCERTAIN`, `RECOVERING`, `ZONE_OBSTRUCTED`, `FIRE_HIDDEN`, `SYSTEM`, `REFERENCE_APPROVED`, `OPERATOR_ACK` |
| `reason` | for FAULT, the fault state (`LENS_COVERED`, `VIEW_CHANGED`, …); `UNCERTAIN too long: …` when UNCERTAIN turned into a fault |
| `box_or_zone` | fire box (frame pixels) or zone name |
| `fault_state_at_event` | the camera state when the event started (for example a FIRE during LENS_COVERED) |
| `software_version`, `model_version`, `settings_id`, `reference_version` | `git describe`; model name + SHA256; tamper settings ID + alarm rule hash; approved reference version |
| `operator` | who approved a reference or acknowledged a fault |
| `evidence_clip` | name of the clip in `evidence/` |
| `session_id` | |

**Power cuts:**
- Every row is flushed and fsynced before the call returns.
- On start-up, a row cut off by a power cut is closed with a newline, so the next row is never merged into it.
  Readers skip it and count it as damaged.
- Every event with a start but no end gets an `interrupted` row ("previous run stopped without ending this event").
- The `SYSTEM started` row says how many events were interrupted.

**CLEAR:** the end of an event is its `end` row. A camera fault ends with its `end` row, followed by a `RECOVERING`
spell and its `end` row.

## Evidence clips (`evidence/`)
- **Ring buffer:** a memory buffer of the last `--evidence-pre-s` (10 s) of processed frames, JPEG quality 80, at
  most 1280 px wide.
- **Trigger:** each FIRE, FAULT, ZONE_OBSTRUCTED or FIRE_HIDDEN start saves the buffer plus `--evidence-post-s`
  (20 s) after it.
- **Overlapping events share one clip:** a trigger while a clip is recording extends it (up to `--evidence-max-s`,
  120 s) and adds the event. For example, the fire and the lens cover in the integration clip share one clip.
- **Same format for real fires and false alarms,** so false alarms can be reviewed and fixed.
- **Files per clip:**
  - `<clip>.mjpg`: Motion JPEG, the JPEG frames one after another.
  - `<clip>.jsonl`: one line per frame with time, byte offset, flame boxes and scores, fire alarm, warning, camera
    state, degraded flag and obstructed zones.
  - `<clip>.json`: summary (frames, span, events, whether it was cut short).
- **Why Motion JPEG and not MP4:**
  - An MP4 cut off by a power cut is unreadable (its index is written last). In a Motion JPEG stream every complete
    frame stays readable (tested).
  - It costs no extra encoding on the device.
- **For review:** `python scripts/evidence_to_video.py evidence/<clip>.mjpg --draw` writes an MP4 with the logged
  boxes and states drawn on it.
- **Stored frames are undrawn;** what was shown can be redrawn from the `.jsonl`.
- **Disk guard:** below 500 MB free no clip is started, and the log records why.

## Heartbeat (`heartbeat.jsonl`)
Every `--heartbeat-s` (10 s), flushed and fsynced, one JSON line with:
- time and uptime;
- frames and fps in the interval; frames dropped by the camera reader (interval and total); median processing time;
- CPU % and memory (psutil); temperature where the platform reports one (Linux thermal zones on the board; none on
  Windows);
- camera state, degraded, fault, faults; fire alarm, flame warning; obstructed zones;
- visibility score (sharpness ratio × uncovered share, 0..1; a field only, review point 7);
- output states; stream connected and reconnects; evidence buffer size and encode time; open events;
- all versions.

A final line with `"stopping": true` is written on a normal stop.

**A missing heartbeat is a fault for the listener:** `python scripts/check_heartbeat.py <path> --max-age-s 30`
(`--watch 10` to repeat). It exits 1 when the file is missing, the last line is damaged, or the newest line is older
than the limit (default 3 × the interval).

## Outputs (`outputs.csv`)
| Output | Energised when | De-energised when |
|---|---|---|
| FIRE | the Week 2 fire alarm is on | alarm off, system stopped |
| FAULT | the system is **healthy** (normally energised) | any camera fault (Week 5 `fault`, including UNCERTAIN past 300 s), system stopped, power loss, crash |

- The FAULT output is separate from FIRE and normally energised, the usual practice for detector fault (trouble)
  relays. Power loss, a crash or a stopped program therefore also read as a fault.
- Every change is written to `outputs.csv` (flushed and fsynced).
- The port is an interface (`set(name, energised, t, reason)`). A relay or Ethernet port replaces the log port once
  the hardware and protocol are chosen. A network message uses the event log fields.
- A hung process that is still running cannot drop the output by itself. The heartbeat check (or a hardware
  watchdog on the board) covers that.

## HUD
The HUD extends the existing `live_flame.py` screen; there is no new window.
- **Status bar below the picture,** so it never hides part of the view:
  - fire alarm timer (mm:ss and the wall-clock start);
  - camera state, reason and **FIRE DETECTION DEGRADED**;
  - FIRE and FAULT output states;
  - evidence being recorded;
  - versions (software, model, settings, reference);
  - camera check details.
- **Fault banner** along the **top edge**, scaled to fit, plus a coloured frame around the picture. The first
  version put the banner in the centre, where it covered the flame box; this is now fixed and tested.
- **Without `--events`,** the screen is the same as Week 5.

## How each review point was done
| W6 review point | Done |
|---|---|
| 1. Confirm the scope | Open question for the mentor (above); built the slide scope plus hardware-free telemetry parts |
| 2. Evidence video | Ring buffer, N s before and M s after (10 s / 20 s, declared as options), per-frame scores and boxes, same format for every event; power-cut-safe format |
| 3. Event log fields | All listed fields; append-only, flushed per row; power-cut handling tested |
| 4. Heartbeat | fps, dropped frames, CPU, memory, temperature, fault states, uptime; listener check for a missing heartbeat |
| 5. Relay / Ethernet outputs | Separate FIRE and FAULT outputs, FAULT normally energised, message fields = event log fields; port interface for the later hardware |
| 6. HUD | State and reason, degraded flag, alarm timer, fault banner, version, in the existing overlay |
| 7. Remove or park | Parked; visibility score only as a heartbeat field |

## Measured so far
**Unit tests** (`tests/test_reporting.py`, 22 tests; full suite 169 pass, 2 skipped for training-only dependencies):
- event log: start/end rows with versions and duration; append-only across runs with unique IDs and one header;
  every row on disk while the log is open; power cut with an open event and a half-written row (interrupted row
  added, damaged row skipped, next row intact); close ends open events;
- evidence: clip spans pre to post; overlapping events share a clip; the length cap starts a new clip; a clip cut
  off mid-frame still gives every complete frame; no clip on a full disk; cut-short marking; the buffer keeps only
  pre_s;
- heartbeat: one line per interval with fps and dropped frames; the listener check (ok, missing, stale, damaged);
  visibility score;
- outputs: FAULT normally energised, drops on a fault and on stop; changes written only when they change;
- reporting: a 30 s scenario (fire, lens cover during the fire, zone, hidden fire, camera giving no frames) gives the
  expected events, shared clips, output changes and heartbeat lines; restart after a crash is logged; long UNCERTAIN
  becomes a FAULT event;
- HUD: status bar below the picture with the picture untouched; long lines wrap; the banner never covers the middle.

**Integration clip** (generated, 110 s, `live_flame.py --tamper --zones --events` with the **dummy** flame ONNX; a
wiring check, not evidence):
- events: REFERENCE_APPROVED (with the operator), SYSTEM started/stopped, three FIRE, FAULT LENS_COVERED,
  FAULT VIEW_CHANGED, the UNCERTAIN and RECOVERING spells, one ZONE_OBSTRUCTED, with 0 damaged rows;
- the FIRE during the lens cover has `fault_state_at_event = LENS_COVERED`;
- 3 evidence clips of 176 frames (5 s before, 10 s after, extended by the second event), each with two events;
  converted to MP4 and checked by eye (boxes and states redrawn);
- outputs: FIRE on and off with each alarm; FAULT dropped for both camera faults and on stop;
- heartbeat written; `check_heartbeat.py` reports ok;
- flame boxes identical to the run without Week 5 and 6 (1,100/1,100 frames).

The on-screen path of both runners ran on every frame with the OpenCV window calls stubbed, and saved frames were
checked by eye.

**Cost (laptop CPU, synthetic frames, not AM62A):**
- Week 6 per frame: 0.7 ms median at 640×480 and 4.7 ms at 1080p (reduced to 1280 px for evidence).
- Evidence buffer: 2.5 MB (640×480) and 5.4 MB (1080p) for 10 s at 10 fps.
- Real camera frames compress less well, so the buffer will be larger. Measure on the board with Monish (storage
  and encoding).

## Real-camera tests (to do)
- Power off/on several times during a fire and during a fault: no lost rows, `interrupted` rows for the open events,
  readable evidence up to the cut, no fire alarm caused by the restart.
- A long run (with the Week 5 long run): heartbeat every 10 s with no gaps, buffer memory stable, disk use per day.
- A real fire and a false alarm: both clips reviewed with `evidence_to_video.py --draw`.
- The board: JPEG encoding time, storage per clip, temperature field.

## Limits
- **Session times:** `start_s` and `end_s` restart at 0 in each run. Use the `*_local` wall-clock fields to compare
  across runs. Their accuracy depends on the device clock (no time sync yet).
- **Evidence after the trigger:** only the frames the pipeline processed are stored (about 5–10 fps on the board),
  not every camera frame.
- **Outputs are logical only:** no relay or network port yet, and the board needs a hardware watchdog for a hung
  process.
- **No retention policy:** evidence and logs only stop growing when the disk guard is reached. Deleting old clips
  needs a decision on how long evidence must be kept.
- **Operator names** come from the command line; there is no login.
