# Week 5: camera tamper and health monitoring

**Last updated:** 5 Dec 2026. Built from the team plan (3 Dec) as changed by `W5_W6_PLAN_REVIEW.md` (5 Dec).

## What it does
It watches the camera itself and reports when fire detection on that camera can no longer be trusted:
lens covered, camera moved, out of focus, picture frozen, stream lost, too bright, too dark.

- **Rules, not a model.** It uses simple image measurements (brightness, edge strength, detail per cell,
  frame-to-frame change, ORB feature matching) against an **approved reference view**. It needs no training.
- **The flame detector is never changed.** It runs on every frame during every fault, and its boxes and alarms are
  never suppressed or delayed. On the integration clip, flame boxes and the Week 2 alarm were identical with and
  without Week 5 on all 1,100 frames.
- **Every state other than NORMAL is degraded** (`degraded = 1` in the logs, a coloured frame on screen). Fault
  states also set `fault = 1`, which is meant to drive the fault output in Week 6.

```
camera ──► RobustCamera (reconnect, watchdog, auto settings locked)
              │ frame (or none)                 approved reference (disk, versioned, read only)
              ▼                                               │
     YOLOv9 flame ──► Week 2 alarm ──(flame active)──► TamperMonitor ──► state, reason, degraded, fault
              │ boxes, alarm: unchanged                       │ owns the view?
              ▼                                               ▼
           outputs                         Week 4 zone monitor (zone alarms paused while W5 owns the view)
```

## States
When several faults are true at once, the state is the highest one in this list. All of them are logged in
`tamper_faults`.

| State | Raised when (values from `configs/tamper/tamper_v1.json`) | Fault output |
|---|---|---|
| `STREAM_LOST` | no frame for 2 s | yes |
| `FROZEN` | 2 s of identical frames, **or** 2 s of new frames whose camera timestamp does not advance, **or** 10 s of frame-to-frame change below 15% of the reference's sensor noise | yes |
| `LENS_COVERED` | ≥ 30% of the cells that had detail in the reference have none now (edges < 20% of the reference, grey std < 12), in a region touching the frame border, for 3 s | yes |
| `VIEW_CHANGED` | shift > 1.0°, rotation > 1.0° or zoom > 2% against the reference, for 3 s | yes |
| `DEFOCUSED` | edge energy < 35% of the reference's, for 10 s | yes |
| `TOO_BRIGHT` | ≥ 40% of the pixels saturated or mean grey ≥ 235, for 10 s | yes |
| `TOO_DARK` | only with `dark_policy: "fault"` (see Darkness) | yes |
| `UNCERTAIN` | nothing confirmed, but the view cannot be trusted: a check has failed for ≥ 1 s but is not confirmed yet; no approved reference; too dark to judge; camera position unknown for 30 s; starting up | after 300 s |
| `RECOVERING` | every fault has cleared (2 s); all checks must pass for 10 s before NORMAL. Also at every start-up | no |
| `NORMAL` | the approved view is confirmed | no |

A check that fails for less than `pending_s` (1 s) does not change the state, for example a duplicated frame or a
hand passing. This was added after the tests showed that a single duplicated frame flipped the state and restarted
RECOVERING.

## How each review point was done
| Review point | Done |
|---|---|
| 1. Fire and smoke must not raise a tamper fault | While the Week 2 flame WARNING or ALARM is on (and for 5 s after), LENS_COVERED and DEFOCUSED are not **raised** from contrast loss. The frame gets the note `visibility reduced during fire`. A fault that was already active before the fire stays (hand on the lens, then a flame in the clear part). |
| 2. Every fault means degraded | `degraded` for every non-NORMAL state, in `frames.csv` and on screen ("FIRE DETECTION DEGRADED") |
| 3. Flame results during faults | Tested as rewritten: the flame code runs on every frame; flame results on the clear part match a run without Week 5 (identical on all frames); the output is marked degraded |
| 4. Fixed, declared values | One file, `configs/tamper/tamper_v1.json`, with a settings ID (`tamper_v1-<hash of the values>`) logged with every result. Movement limits are in degrees and converted with the declared field of view, so they do not depend on resolution. |
| 5. Darkness | Default declared, decision still open (see Darkness) |
| 6. Lock camera auto settings | `RobustCamera` asks the driver to switch off auto exposure, auto focus and auto white balance at approval and at every (re)connect, and records what the driver accepted and read back (`session.json`, reference JSON). It never claims a lock it cannot confirm. |
| 7. Reference survives power loss | The approved reference is loaded from disk at start-up and never learned, updated or adapted. Start-up goes through RECOVERING against the stored view. Each approval is a new version (PNG + JSON with SHA256), written with an atomic rename. A damaged latest version is refused, never silently replaced by an older one. |
| 8. W4 or W5 owns a blocked view | W5 LENS_COVERED needs **no detail** touching the border (at the lens). An object that still has texture is W4. While W5 is in STREAM_LOST, FROZEN, LENS_COVERED or VIEW_CHANGED, the W4 zone alarms are paused (`zone_state = tamper_hold`). On the integration clip, the cover gave one LENS_COVERED and no zone alarm (a zone alarm without W5). |
| 9. Frozen first | Identical-frame check, camera-timestamp check, then the noise check |
| 10. Tests | Unit tests below; the real-camera list is in "Real-camera tests" |
| 11. Standards for defaults | Lens covered reported in 3 s (ISO 7240-29 allows 300 s); persistent UNCERTAIN becomes a fault after 300 s; vibration must give no fault; TOO_BRIGHT is a real state when it lasts |

## Darkness (decision needed from the mentor)
Declared default (`dark_policy: "uncertain"`):
- A frame darker than mean grey 25, when the active reference is not itself dark, is **UNCERTAIN**: "too dark to
  judge: lights off or lens covered by something dark (cannot be told apart)". It is degraded but not a fault, so a
  normally dark night is not a permanent fault.
- Like any UNCERTAIN, it drives the fault output after 300 s. A camera that cannot see for 5 minutes is reported.
- A site that is normally dark approves a separate **night reference** (`--profile night --allow-dark`). The monitor
  uses the reference whose brightness is closest to the current frame, so dark is then judged normally.
- `dark_policy: "fault"` makes darkness a TOO_DARK fault after `dark_fault_after_s` instead.

Questions for the mentor: which policy; whether night needs its own approved reference and who approves it.
"Lights off" and "lens covered with something black" cannot be told apart by these rules; this is a known limit.

## How to use
1. **Approve the clear view**, once per camera and after every deliberate change. A named person approves:
   ```
   python scripts/approve_reference.py --source 0 --camera-id cam1 --operator "A. Kumar"
   ```
   SPACE captures 3 s of frames. The candidate is checked: still (largest frame change < 6 grey levels), bright
   enough, not saturated, enough features to check movement, enough detail for the cover check. Y approves.
   Night: add `--profile night --allow-dark`. From a recorded clip: `--source clip.mp4 --at-s 2 --yes`.
2. **Run with flame detection:**
   `python scripts/live_flame.py --model flame.onnx --source 0 --tamper --camera-id cam1 [--zones zones.json]`.
   Without `--tamper` every output is unchanged.
3. **Run the camera checks alone** (no model or ONNX; long runs, quick tests):
   `python scripts/tamper_monitor.py --source 0 --camera-id cam1 [--duration 43200 --headless]`.
   Keys 1–9 write test markers; K is the operator's OK (only with `recover_needs_operator`).
4. **Score recorded test clips:** copy `configs/tamper_eval_example.json`, enter the tamper times, then run
   `python scripts/evaluate_tamper_clips.py --manifest <file>`. It reports detection, time to detect, state, time to
   recover, false fault spells and false faults per day.

## Outputs
On screen: a coloured frame around the picture for every non-NORMAL state, and for a fault a banner along the top
edge (never over the middle of the picture). The status lines are drawn on the picture; with Week 6 `--events` they
move to the status bar below it.

| File | Content |
|---|---|
| `frames.csv` | per frame: `tamper_state`, `tamper_reason`, `tamper_degraded`, `tamper_fault`, all active faults, pending checks, notes, measurements (grey, saturation, frame difference, cover share, sharpness ratio, shift in degrees), stream status (connected, last-frame age, reconnects, hung reads, dropped frames). In `live_flame.py` these columns follow the unchanged flame and zone columns. |
| `tamper_events.csv` | one row when a non-NORMAL spell **starts** and one when it **ends**, each flushed and fsynced, with faults, reason, reference version and settings ID |
| `session.json` | settings ID and values, reference versions (operator, date, SHA256), problems loading them, camera lock report, stream status at the end |
| `references/<camera>/` | `day_v001.png/.json`, …, `approvals.log` (append-only). Git-ignored: site data. |

## Measured so far
**Unit tests** (`tests/test_tamper.py`, 46 tests; full suite 169 pass with Week 6, 2 skipped for training-only dependencies).
All are on synthetic scenes, so they check the logic, not real-camera accuracy:
- clear view stays NORMAL for 60 s; lens covered, then RECOVERING, then NORMAL (timings checked); a textured board
  in front is not LENS_COVERED (W4's case); a small cover and a cover not touching the border are not faults;
  defocus;
- moved and put back; rotation; vibration (±0.4°) gives no fault; slow drift is caught only once past 1°;
- frozen: identical frames, a re-encoded stuck stream (noise check), a stopped camera clock; a camera with no clock
  is not frozen; the noise check is off when there is no sensor noise;
- stream lost and back; camera moved during an outage is not NORMAL after the reconnect; no frame at all;
- too bright, then clears; dark with only a day reference is UNCERTAIN, then a fault after the limit;
  `dark_policy: fault`; a night reference makes a dark scene NORMAL;
- fire rule (no fault during fire, fault after it); a cover from before the fire stays;
- priority with several faults; degraded and owns_view on every frame; 5 and 10 fps give the same timing;
- no reference, other camera mode, operator acknowledgement, start-up through RECOVERING;
- reference store: versions, a damaged latest version refused, bad candidates refused, three "power cycles" leave
  the stored files byte-identical, start-up with a cover gives LENS_COVERED (never learned as normal);
- RobustCamera with a fake camera: reconnects; waits 0.05, 0.1, 0.2, 0.2 s (capped) on repeated failures; a hung
  read is abandoned by the watchdog and frames continue; honest lock report;
- W4 zone alarms pause (once) while W5 owns the view.

**Generated clips** (pipeline checks only, not evidence; 640×480, 10 fps, MP4):
- *Tamper clip* (cover, moved, frozen), monitor alone: LENS_COVERED and VIEW_CHANGED each found 3.0 s after the
  change, NORMAL again 12.0 s after removal (2 s clear + 10 s confirmation), 0 false faults. **The frozen segment
  was missed:** MP4 coding removes sensor noise (reference noise 0.10, a still scene changes by 0.03 grey levels
  per frame), so the noise check switched itself off, and a video file has no camera clock. A frozen picture in a
  noise-free, compressed stream without a working timestamp cannot be told apart from a perfectly still scene.
- *Integration clip* with `live_flame.py --tamper --zones` and a **dummy** flame ONNX (same contract as YOLOv9;
  "detects" a red patch; a wiring test only):
  - fire + smoke haze: flame alarm, no tamper fault, fire note on every frame;
  - right side covered, then a flame in the clear part: LENS_COVERED throughout, flame detected in 150/150 frames,
    W4 zone alarm paused (with W4 alone it raised one);
  - camera moved with a flame: VIEW_CHANGED, flame detected in 150/150 frames;
  - flame boxes and Week 2 alarm identical with and without Week 5 on all 1,100 frames.
  - The smoke haze also raised a **W4** zone alarm (with and without W5). This is the known W4 steam and smoke limit.
- *Unreachable stream* (`tamper_monitor.py` on a dead URL): STREAM_LOST at 2.6 s, the run continued and ended
  cleanly.

**Cost (laptop CPU, not AM62A):** 4 ms median per frame at 640×480 and 9 ms at 1080p for the monitor alone; 7.6 ms
median inside `live_flame.py`.

## Real-camera tests (to do; review section 10)
Record each with the camera on a fixed mount after approving its reference. Score with
`evaluate_tamper_clips.py`. Tune on half of the clips and report on the other half.

| Test | Expected |
|---|---|
| Long run, no tampering, 8–24 h, incl. a day/night or lights change | false faults per day (the only way to measure it) |
| Hand on the lens; cloth; lens cap | LENS_COVERED (cap in a lit room: see limits) |
| Textured board 1 m in front | W4 OBSTRUCTED, not LENS_COVERED |
| Spray, smear or clear tape on the lens | LENS_COVERED or DEFOCUSED |
| Torch shone into the lens | UNCERTAIN, then TOO_BRIGHT if it lasts, then clears |
| Vibration: tap the mount, fan on the same table | no fault, no fire alarm |
| Camera moved slowly over minutes | VIEW_CHANGED once past 1° |
| Camera moved, then put back | VIEW_CHANGED, RECOVERING, NORMAL |
| Real fire with smoke, no tampering | fire alarm, no tamper fault |
| Unplug the camera / stop the phone stream; plug back | STREAM_LOST, reconnect, RECOVERING, NORMAL |
| Power off/on, several times | no fire alarm; reference loaded, not relearned; RECOVERING then NORMAL |
| Lights off (with and without a night reference) | UNCERTAIN (no night reference) / NORMAL (night reference) |
| Flame during each fault | flame detected on the clear part; output degraded |

## Limits
- **Lights off and a black lens cap look the same** (both near-uniform black). The result is UNCERTAIN, and a fault
  after 300 s. With a night reference, a cap at night cannot be seen either.
- **A plain (untextured) board at 1 m that touches the frame edge** can count as LENS_COVERED: it has no detail, like
  a cover at the lens.
- **Frozen picture without noise or a timestamp** (see Measured): not detectable by these rules.
- **The fire rule** means a lens cover that starts *during* a fire is only raised 5 s after the flame detector goes
  quiet. Thick smoke without a flame detection can still look like DEFOCUSED or LENS_COVERED.
- **Camera auto settings:** many webcams ignore OpenCV's lock requests. The lock report says what the driver
  accepted; real auto exposure can still cause false faults. Check this in the long run. An IR night switch is untested.
- **Low-detail scenes:** the cover check needs cells with detail in the reference, and the movement check needs
  ORB features. The approval tool warns when they are missing.
- **Thresholds** are starting values checked on synthetic scenes only. They must be confirmed on the real-camera
  tests, with tuning and reporting on different clips.
- **Board:** cost on the AM62A is not measured.
