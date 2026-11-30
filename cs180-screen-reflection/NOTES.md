# Design notes & feasibility (for the report)

## The architecture: closed-world identify-then-render with a confidence gate

The project's thesis: **reconstruct the screen when the face carries enough
information; fall back to classification when it doesn't.** The fallback is the
mechanism, not a separate task.

```
face crop ──► multi-task CNN ──► (app probs, mean RGB, coarse thumbnail)
                                      │
                             confidence gate (tau, margin)
                           ┌──────────┴───────────┐
                   confident                    uncertain
             RENDER: pick the predicted      COARSE: show recovered
             app's best-matching canonical   color blob + blurry thumb
             screenshot, tint to recovered   + hedged label
             lighting  → recognizable        ("best guess: X?")
```

- **Reference library** (`src/references.py`): real hi-res screenshots per app,
  captured once. The RENDER step selects + tints one of these. This is what makes
  the reconstruction recognizable in the closed world of known apps.
- **The gate** (`src/reconstruct.py`): `conf >= tau and margin >= margin_min and
  references exist` → render, else coarse.
- **The result is the crossover curve** (`src/crossover.py`):
  - `coverage(tau)` = fraction of frames rendered,
  - `precision(tau)` = of those, fraction with the correct app,
  - `yield = coverage x precision`.
  As `tau` rises, coverage falls but precision rises — the plot shows exactly
  where to hand off from reconstruction to classification. **This curve is the
  headline figure.**

Why closed-world: an *arbitrary* screen's pixels are not recoverable from a face
(see below). Restricting to known app UIs turns "reconstruct the screen" into a
solvable retrieval+rendering problem, and the gate makes the open-world failure
mode (unknown/ambiguous screens) explicit instead of hidden.

## What's actually recoverable from a face (and what isn't)

| Target | Recoverable from a webcam face? | This project |
|---|---|---|
| Which app/category is on screen | **Yes** — color/brightness cue (FaceTell: 99%) | classifier head |
| Mean screen color / brightness over time | **Yes** — face integrates screen light | Tier-A regression head |
| Low-res screen layout (8–32px thumbnail) | **Weak** — one viewpoint, diffuse skin | Tier-B head (document the blur) |
| Readable screen *pixels* / text | **No** (from a face). Needs eyeglass/cornea close-ups | out of scope |

The honest framing: this is a **side-channel inference**, not screen capture.
The "reconstruction" is of the screen's *aggregate appearance*, validated against
the real screen we grab simultaneously.

## Why the time-based split matters

Webcam frames 0.5 s apart are near-duplicates. A random train/val split leaks
near-identical frames into both sides and reports inflated accuracy. We hold out
the **last 20% of each app's session by time** (`dataset.split_samples`), so the
model is tested on *later* usage than it trained on. Report this — it's the
difference between an honest number and a misleading one.

## Multi-task rationale

One backbone, three heads (app logits, mean RGB, thumbnail). The feature that
predicts the app (screen color/brightness on the face) is the same feature that
reconstructs the screen, so sharing weights regularizes both. Losses:
`cross_entropy(app) + w_rgb·MSE(rgb) + w_thumb·MSE(thumb)`.

## Gaze

MediaPipe FaceLandmarker (478 pts, incl. iris 468–477). Feature = iris position
*within* each eye box + eye-opening (6-D, robust to face position in frame). A
9-point calibration fits a ridge-regularized quadratic map feature→screen(x,y).
Gaze is geometric/calibrated, **not** learned from the screen — so it's an
independent signal we overlay, not circular with the classifier.

## Known limitations to state in the report
- Single subject, single room (same as FaceTell's per-subject setup; cross-user
  transfer is known to be poor — the signal is personal).
- CPU-only → small model; not chasing FaceTell's 99%, but demonstrating the effect.
- Tier-B reconstruction is expected to be blurry; that *is* a finding (the face
  is a diffuse, single-viewpoint reflector — contrast with eyeglass/cornea work).
- Bright ambient light, dark mode, large distance, skin-smoothing filters all
  degrade the signal (reproduce one of these as an ablation for credit).

## Good ablations / extensions for the writeup
- Accuracy vs. ambient light (record one bright vs one dim session).
- Accuracy vs. face→screen distance.
- Tier-B thumbnail resolution sweep (8 vs 16 vs 32) — where does it break down.
- Temporal label-correction on/off (timeline already smooths over ~3 s).
- Confusion structure: which apps are confused and why (similar screen color).

## Environment quirks resolved
- `mediapipe==1.2.3` has **no `mp.solutions`** — uses the Tasks API with a
  downloaded `face_landmarker.task` (see `src/mp_assets.py`).
- torch + mediapipe both ship OpenMP → `KMP_DUPLICATE_LIB_OK=TRUE` set in
  `src/__init__.py`.
- No system ffmpeg → video via OpenCV `mp4v` + GIF via imageio.
