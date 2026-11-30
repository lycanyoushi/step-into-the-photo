# Reading the Screen off a Face — CS180 Final Project

**Goal: reconstruct the screen** from the faint light it casts on a face in a
webcam feed — and, when the face carries too little information to reconstruct,
**fall back to classification.** The fallback isn't a separate task; it's the
architecture (closed-world *identify-then-render*):

1. A small CNN recovers from the face what physically survives: the screen's
   **mean color, brightness, and a coarse thumbnail**.
2. A **confidence gate** decides:
   - **confident** → **RENDER**: identify the app, pick the best-matching
     canonical screenshot from a reference library, tint it to the recovered
     lighting, and show that *recognizable* screen.
   - **uncertain** → **COARSE**: degrade gracefully to the recovered color blob
     + a hedged label ("too little info — best guess: X?").
3. A **crossover curve** quantifies the handoff: where the system should stop
   reconstructing and just classify.
4. **Gaze** (iris tracking) is overlaid to build a "navigation" video of the
   session: reconstructed screen + where the eyes went.

> **Why the gate exists (physics).** Skin is a *diffuse* reflector — it low-pass
> filters the screen, so an arbitrary screen's pixels are **not** recoverable from
> a face (FaceTell, USENIX Sec '26, does classification only; Private Eye reads
> large text from **eyeglass** mirrors; the CVPR '24 cornea work needs DSLR
> bursts). So we reconstruct within a **closed world** of known apps (render a
> matched reference) and fall back to coarse/label otherwise. Everything is
> validated against the real screen, grabbed simultaneously as ground truth.
> See `NOTES.md`.

## Why this works

Your screen is a colored area-light. A bright white doc, a dark IDE, a saturated
video each throw a different color/brightness onto your face. A small CNN learns
that cue. Because we grab the **real screen** at the same time as the webcam, every
face frame is auto-paired with (app label, screen thumbnail) — no manual labeling,
and reconstruction becomes supervised regression with ground-truth error numbers.

## Setup

```bash
pip install -r requirements.txt
```

This machine is **CPU-only**; the model is deliberately small (~0.5M params).
MediaPipe 1.x uses the Tasks API — the needed model bundles are auto-downloaded
to `outputs/mp_models/` on first use (already present here).

## Configure your apps

Edit **`config.yaml`** → `apps:`. Pick visually *different* apps for a strong
signal (dark IDE / bright doc / saturated video / colorful app). Find your exact
window titles:

```bash
python -m src.capture --list-titles
```

Put distinctive words from those titles into each app's `match:` list. List the
specific app (e.g. `video`) above the general one (e.g. `chrome`) — first match wins.

## Workflow

```bash
# 1. Record paired data. Use each app normally; labeling follows window focus.
#    Do a few minutes per app (switch freely). Press 'q' to stop.
python -m src.capture                 # or: --seconds 300, --no-preview
#    Besides the 128 px face crop + 32x32 screen thumbnail it also keeps, per
#    sample, the glasses area at camera resolution (data/eyes/<stem>.png) and a
#    320 px screenshot (data/screens_hi/<stem>.png) for the lens-reflection work.

# 1b. (glasses wearers) GLASSES-REFLECTION reconstruction pipeline:
#   (i)  40 s calibration: known patterns full-screen, lens area at camera res.
python -m src.lens_calib              # record at your camera's NATIVE resolution
#   (ii) fit the screen->lens geometry from that calibration (one time).
python -m src.lens_geom --check       # writes outputs/lens/geom.json + check.png
#   (iii) record held-still bright screens at a higher frame rate, then reconstruct.
python -m src.capture --fps 6 --seconds 300 --no-preview
python -m src.lens_recon --session <session-id>       # stacks -> outputs/lens/recon_*.png
# NOTE: the reflection carries only ~25-30 px of real screen detail (an optical/sensor
# limit -- 1080p on a 720p-class webcam does NOT help), so this recovers COARSE layout /
# colour blocks (useful to identify the app), NOT readable text. Bright screens only.
# Record the real sessions at the SAME resolution as the calibration you fit from.

# 2. Build the reference library: real canonical screenshots per app (for the
#    RENDER step). Navigate each app to a few distinct states.
python -m src.references              # auto; or --manual to snapshot with SPACE

# 3. Train the multi-task model (classification + reconstruction).
python -m src.train                   # or: --epochs 40

# 4. Evaluate classification + reconstruction fidelity.
python -m src.evaluate                # confusion matrix + recon figures + metrics.json

# 5. The reconstruction results:
python -m src.reconstruct --gallery   # face | reconstruction | actual screen grid
python -m src.crossover               # the reconstruct<->classify handoff curve

# 6. (optional) Calibrate gaze — 9-dot fullscreen calibration.
python -m src.gaze calibrate
python -m src.gaze test               # live sanity check

# 7. Compose the navigation video (reconstructed screen + app + gaze).
python -m src.timeline --seconds 30   # writes outputs/figures/navigation.mp4 + .gif
```

### Tuning the gate

In `config.yaml` → `reconstruct:` — `tau_confidence` and `margin_min` set how
sure the model must be before it RENDERs (vs. coarse fallback). Raise them for
higher render precision / less coverage; lower them for the reverse. The
`crossover` plot shows exactly where to set them.

### Try it without a webcam (pipeline test / demo)

```bash
python -m src.make_synthetic --per-class 120 --references 5   # fake pairs + refs
python -m src.train --epochs 15
python -m src.evaluate
python -m src.reconstruct --gallery
python -m src.crossover
```

This fakes the reflection physics so you can verify the whole chain runs and see
plausible output (synthetic references are noise fields, not real UIs). **Delete
`data/` before real captures** so synthetic and real frames don't mix.

## Outputs

| File | What |
|---|---|
| `outputs/models/model.pt` | trained multi-task model + label names + history |
| `outputs/figures/confusion_matrix.png` | per-app classification confusion |
| `outputs/figures/recon_rgb.png` | actual vs reconstructed mean screen color |
| `outputs/figures/recon_thumb.png` | actual vs reconstructed screen thumbnails |
| `outputs/figures/reconstruction_gallery.png` | face \| reconstruction (render/coarse) \| actual screen |
| `outputs/figures/crossover.png` | **the reconstruct↔classify handoff curve** |
| `outputs/figures/metrics.json` | accuracy, per-class, reconstruction RMSE |
| `outputs/figures/navigation.mp4` / `.gif` | the composed navigation video |
| `outputs/figures/gaze_heatmap.png` | where you looked over the session |
| `outputs/calibration.json` | saved gaze calibration |

## Code map

```
config.yaml            your apps + all settings
src/
  config.py            load config.yaml
  winfocus.py          foreground-window title (Windows, ctypes) -> auto labels
  capture.py           webcam + screen grab + focus label -> paired PNGs
  lens.py              eye-band box (both glasses lenses) from the eye landmarks
  lens_calib.py        full-screen pattern sequence for the lens-reflection study
  lens_geom.py         fit + store the screen->lens homography from a calibration
  lens_recon.py        un-warp + quality-weighted multi-frame stacking -> screen recon
  references.py        capture canonical hi-res screenshots per app (RENDER lib)
  faces.py             face detect/crop (MediaPipe Tasks; Haar fallback)
  mp_assets.py         download/cache MediaPipe .task models
  dataset.py           build train/val with an HONEST time-based split
  model.py             small multi-task CNN (app + mean-RGB + thumbnail heads)
  train.py             joint training
  evaluate.py          metrics + figures
  reconstruct.py       the confidence GATE + renderer (identify-then-render)
  crossover.py         the reconstruct<->classify handoff curve
  gaze.py              iris -> calibrated screen gaze (9-pt calibration)
  timeline.py          compose reconstruction + app + gaze into a video
  make_synthetic.py    synthetic data + references to exercise the pipeline
```

## Tips for good results

- **Lighting:** FaceTell degrades badly in bright ambient light (>300 lux) and
  outdoors. Record in normal indoor room light; the screen must be a visible
  light source on your face. Avoid a bright lamp washing out the screen's cast.
- **Distance:** sit a normal 50–80 cm from the webcam.
- **Dark mode** weakens the signal (less light emitted) — mix content if you can.
- **Balance:** capture a similar amount per app. Check with `python -m src.dataset`.
- Re-run **gaze calibration** if you shift position a lot.

## Ethics

This reproduces a **privacy side-channel** on *your own* screen and face for a
course. Don't point it at anyone else's video feed. The takeaway mirrors the
papers': a webcam leaks more about your screen than people expect — which is the
argument for defenses (blurring, dimming, awareness).

## References
- FaceTell — *Turn Your Face Into An Attack Surface* (USENIX Security '26): [arXiv 2604.06729](https://arxiv.org/abs/2604.06729), [code](https://zenodo.org/records/16925324)
- Private Eye (IEEE S&P '23): [arXiv 2205.03971](https://arxiv.org/abs/2205.03971)
- Seeing the World through Your Eyes (CVPR '24): [project](https://world-from-eyes.github.io)
