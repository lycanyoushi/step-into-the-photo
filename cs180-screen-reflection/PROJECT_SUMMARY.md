# Reading a Screen off a Face — Project Summary

**The question:** from an ordinary camera pointed at a person's face, how much can you tell
about what's on their screen? There are two independent signals:

1. the **light the screen casts on their skin** (color + brightness), and
2. the **mirror image of the screen in their eyeglasses** (an actual picture of the screen).

The project is built in **three stages**. Stages 1 and 2 are two different ways to recover the
screen; Stage 3 adds *where on the screen* the person is looking.

---

## Stage 1 — Reconstruct the screen from the glasses reflection

**Goal.** The lens of your glasses is a curved mirror. The screen shows up inside it. If we can
flip that reflection (a mirror reverses left–right) and geometrically un-warp it, we get back a
picture of the actual screen.

**What I found so far.**
- With the **laptop webcam**, the reflection is only ~**40 px** for the whole screen — an
  unreadable smear. Reconstruction fails.
- With a **phone camera** (close-up, ~200 MP), the reflection is ~**518 px** and the screen text
  is **readable** — I recovered an eye-chart ("E F P", "T O Z L P") off the lens after flipping
  and de-tinting. This is the key result: **camera resolution is the make-or-break factor.**
- A plain mirror-flip already makes it legible; de-tinting (the lens tints everything green) gives
  back the screen's real black-and-white.

**Pitfalls (each one bit me at least once).**
- **Head movement.** A fixed geometry only works if the head stays put. Leaning in/out breaks it.
- **Camera powers off on black screens.** My webcam returns a "camera off" placeholder on a fully
  black screen, which killed the calibration dots and means **dark screens can't be captured at all.**
- **Partial coverage.** The reflection usually shows only *part* of the screen (not all four edges),
  so you must recover the visible region only — don't assume a full rectangle.
- **The lens is curved**, so a flat 4-corner transform (homography) is only approximate; it also
  adds a large rotation (~150°) you must account for.
- **Automatic corner detection is the hard, unsolved-for-me part.** Auto-fitting the quad on a
  curved, partial, low-contrast reflection kept failing; manual corner-picking works.

**What to reference / learn from.**
- **Private Eye** (Long et al., IEEE S&P 2023; arXiv 2205.03971) — *the* paper for this. Learn:
  their **optical model** of reflection size and **multi-frame super-resolution** over video.
- **Backes et al., "Compromising Reflections"** (IEEE S&P 2008) — reconstructing monitors from
  reflections in everyday objects (including glasses and the eye) with a telescope.
- **Nishino & Nayar, corneal imaging** ("The World in an Eye", CVPR 2004; IJCV 2006) — models the
  eye/lens + camera as a **catadioptric (mirror+lens) system**. Learn: estimate the surface **pose**
  and compute the mapping from geometry **instead of detecting corners in the image**.
- **"Seeing the World through Your Eyes"** (2023, arXiv 2306.09348) — eye-pose + NeRF; note their
  warning that separating iris texture from the reflection is hard.
- **Practical takeaway for automation:** put **ArUco markers** (or a bright border) in the screen
  corners as fiducials — their reflections are detectable, turning "find the corners" into a solved
  marker-detection problem; then stack many frames (super-resolution).

---

## Stage 2 — Classify the app from screen-light on the face (the fallback)

**Goal.** When the reflection can't identify the app (dark screen, bad angle), fall back to the
**color and brightness the screen casts on the skin**. This is the FaceTell idea.

**What I found so far.**
- A small multi-task CNN reaches **97.4%** telling YouTube / Google Docs / Spotify apart on held-out
  frames (honest, stable level ~95%).
- All errors are **Spotify → YouTube** (both dark/colorful); the bright white Docs page is never
  confused.

**Pitfalls.**
- **Dark mode weakens the signal** — a dark screen emits little light (FaceTell's accuracy drops to
  ~64% in dark mode). Spotify is the weakest class for exactly this reason.
- **Bright rooms wash it out** (FaceTell: accuracy <30% above ~300 lux). Record in a dim room.
- **Over-optimistic evaluation.** My validation frames come from the *same sitting* as training
  (same lighting, clothes), so 97% is optimistic. **The real test is a session the model has never
  seen** — record one and test on it before training on it.
- **Single subject / single room** — this signal is personal; it won't transfer to other people.

**What to reference / learn from.**
- **FaceTell** (USENIX Security 2026; released code/models at Zenodo 16925324) — the method
  (two-tier category→app classifier, attention), and their lighting/dark-mode limits. Note: their
  released pre-trained models scored at chance in my hands, so treat their numbers, not their
  weights, as the reference.

---

## Stage 3 — Gaze: which part of the screen are they looking at

**Goal.** Track the irises and map gaze to a screen region, overlaid on the reconstructed screen
("they're looking at the top-left").

**What I found so far.** Code exists (iris landmarks + 9-point calibration) but **hasn't been run /
validated**. I expect it to be rough in this setup.

**Pitfalls.**
- **Glasses glare sits over the pupils** — the brighter the screen reflection (good for Stage 1),
  the more it hides the iris (bad for gaze). The two stages fight each other.
- **Calibration drifts** with head movement; re-calibrate if you shift.
- **Too few calibration points** make the reported error look good even when it isn't — add
  **held-out check dots** the fit never sees.

**What to reference / learn from.**
- Public gaze datasets: **MPIIFaceGaze**, **ETH-XGaze**, **GazeCapture**.
- **"Appearance-Based Gaze Estimation: A Review"** (Cheng et al.) — calibration-based vs.
  learning-based methods, and how to evaluate honestly.

---

## Cross-cutting lessons

- **Resolution is the threshold for Stage 1.** The same reflection is a useless smear on a webcam
  and readable on a phone — exactly Private Eye's point that better cameras read more.
- **Know your camera's quirks.** Mine powers off on black screens; that single fact shaped the whole
  calibration design (markers must sit on a *gray*, not black, background to keep the camera awake).
- **Evaluate honestly.** Same-session validation flatters you; always keep an unseen session for the
  real number.
- **Two signals, opposite failure modes.** Dark screens kill the reflection (Stage 1) *and* the
  skin-light (Stage 2) but each for different reasons — a good thing to discuss in the write-up.

## Where the code and data live

- **Code:** this folder (pushed to the `step-into-the-photo` GitHub repo under
  `cs180-screen-reflection/`).
- **Data and figures:** kept **local only** — they are face/eye images (biometric), deliberately not
  pushed to the public repo. Regenerate them with the capture/train pipeline in `README.md`.
