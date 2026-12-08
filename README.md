# Step Into the Photo

A local browser studio for inserting a visitor into a photograph, replacing a selected person, and changing a cutout’s pose. The starting composition pairs an Apollo 11 astronaut with the Wright brothers’ first flight. Both source layers can be changed.

## Launch

On this Windows laptop, start in this directory and run:

```powershell
.\launch.ps1
```

Open [the composition studio](http://127.0.0.1:5181/) in Edge or Chrome. The [illustrated field notes](http://127.0.0.1:5181/notes.html) show the effects and their limitations. The launcher uses the project environment if present, then the existing neighboring SAM 2 environment, then the active Python. The browser models, demonstration media and fonts are served locally. Uploaded pictures are processed in browser memory and the local Flask service. Save any desired images, videos or measurements before closing the tab.

### Present a live photograph

Open the [live camera demo](http://127.0.0.1:5181/?live=1) on the display the audience will see. It opens on the original picnic photograph with the camera off. **Choose photograph** loads your own picture, and **Scene library** offers prepared alternatives.

1. Click **Start camera** and allow camera access, or choose **Use a photo of a person** to place someone from a still picture. A moving person appears inside the photo as soon as the camera sees them. The studio uses video only.
2. The demo measures the photograph first: depth, the ground, and the size of the faces already in it. It then chooses a spot where a person of the right size could really be. To direct the visitor, type **behind the woman**, **beside the child**, **to the left of the table**, or **on the right** under **Place the visitor**, then choose **Place me**. You can enter the prompt before the visitor arrives or afterwards. For “behind”, the photographed subject covers the visitor wherever their silhouettes overlap. Multiple plausible matches appear as thumbnail choices. **Pick subject in photo** lets you click a missed match.
3. Click **Present full screen**. The audience sees the composite as the person walks, leans or waves. If the person leaves the camera frame, the underlying photograph remains on screen. Press **Esc** to adjust the setup while capture continues, or choose **Stop camera** to release it and return to the original photograph.

Clear the prompt and choose **Place me** to return to automatic placement. Drag the visitor or open **Adjust the composition** to refine a result. The camera keeps that position as the performer moves. The app estimates scale and ground position from a single view, so unusual viewpoints may need an adjustment.

Under **Adjust the composition**, **Visitor lighting → Exposure** lets you brighten or darken the visitor without changing the photo. A window on the same side as the light in the photograph helps when the real room and the photograph have very different lighting.

### How the visitor is blended

Whatever spot the prompt selects, the same four steps make the visitor belong there.

- **Size and footing.** A face is about the same size on everyone, so the faces in the photograph calibrate how large a person appears at each depth. Level ground comes steadily nearer toward the bottom of a picture, which gives the row where someone at a given depth stands. A visitor with visible feet is set on that row. A kitchen counter also recedes like ground, so the studio rejects a surface that people are visibly standing behind.
- **A cropped camera view.** A waist-up visitor has a straight lower edge where the camera stopped. The studio only accepts a spot where something nearer in the photograph covers that edge, such as a person, a basket or a counter. Nearer ground does not count, because it would bury the visitor. With nothing to stand behind, the visitor moves to the near foreground and is cropped by the photograph’s own bottom edge. Step back until the camera sees your feet for more freedom.
- **Color and light.** A local harmonization network, PCT-Net, looks at the untreated visitor inside the photograph and predicts how that picture would have rendered them. The studio keeps the answer as a color table, so it stays valid while a live visitor moves, and refreshes it every couple of seconds. When most people in the scene have dark faces and torsos against a much brighter background, the studio can further darken a visitor who still looks overexposed.
- **Edges, focus and shadow.** The visitor is softened to the width of the sharpest edges the photograph has at that depth, receives a rim of light from what is behind them, and casts a soft shadow whose direction and depth are read from the shadows beside the photographed people. Scene depth, sharpened along the photograph’s own edges, decides what stands in front.
- **Grain.** The studio samples smooth areas of the scene and visitor at their displayed size. When the scene has measurably more grain, it adds fine luminance variations inside the visible visitor and keeps the pattern steady during live motion.

### Blending space

Canvas 2D blends the values it stores, which are roughly the 1/2.2 power of the light they stand for, so a partly covered pixel comes out too dark. Finish → **Composite in linear light** routes the same layers through a WebGL2 pass that decodes to linear, composites, and encodes once at the end. Both paths are kept so the same frame can be rendered either way.

The size of the error depends on the contrast the matte is straddling: 60 levels out of 255 at a half-covered pixel between white and black, 73 at the worst combination, about 18 across a lit face against a dark interior, and only a few across a low-contrast edge. A fully opaque pixel is identical under both paths, so this changes soft edges only, which is where hair, glasses and any softened outline live. `tests/test_linear_compositor.mjs` states those figures as assertions and `tests/browser_linear_compositing.py` checks the shader agrees with them.

### Edge matting

The segmenter runs at 256 square, so its edge arrives upsampled and soft by the same few pixels whatever it crosses: a sleeve and a head of hair are treated alike. The multiclass model already labels hair and accessories apart from skin and clothing, and that label was being discarded. Finish → **Widen the band at hair** keeps it, widens the uncertain band to 3.4 model pixels at hair and 2.2 at an accessory while leaving skin and clothing at about one, and then solves coverage inside that band against the camera pixels with a guided filter. Only the band is written, so a pixel the model was sure about keeps exactly the coverage the baseline gave it.

Two details matter more than the filter itself. Guided feathering is posed with a binary mask, and handing the filter the model's own ramp instead asks it to preserve a softness that came from upsampling rather than from the picture — it answers with a halo at about three quarters contrast. And one pass is not enough: the hard decision calls a faint strand background, so the first pass's own fit is what tells the second pass the strand was there. On a synthetic hairline with one-pixel strands reaching eighteen pixels into a textured room, coverage on a strand goes from 0.07 under the model's ramp to 0.60 after one pass, 0.79 after two and 0.87 after three, while the gaps between the strands stay below 0.03. Two passes is the shipped setting.

The fit is computed at quarter scale and applied at full scale, which is the fast guided filter, and the two coefficients are interpolated only inside the band. That costs about 21 ms per frame at 520×700 on this laptop — 9 ms for the trimap and 12 ms for two passes — where the same work with the fit at full scale costs 65 ms, 56 ms of it in the filter. The reduced fit also scored better on the same hairline, because averaging the statistics conditions it better.

This affects the camera matte only. A photograph isolated with the SAM outline short-circuits before this runs; **Unmix the edge colour** below is what serves that path. This switch changes coverage and nothing else, leaving colour to whichever of the two colour methods is selected. `tests/test_band_matte.mjs` states the figures above as assertions and `tests/browser_band_matte.py` confirms the model really does label hair on a studio frame, that the band runs in the live path, and that nothing outside the band moves.

### Edge colour

A partly covered pixel holds one recorded colour standing for two things: the visitor, and the room that was behind them. Composite it over a new photograph and the old room travels with it, which is the dark rim around hair and the pale halo along a softened outline. The shipped treatment pulls such a pixel toward the single clean foreground sample it finds along the matte normal. That works where there is one to find, and declines to act otherwise — it requires a neighbour at over 92% coverage, a neighbour under 8%, and enough colour difference between them, so the thin strands the widened band just recovered are exactly what it skips.

Finish → **Unmix the edge colour** solves for both colours instead. `I = aF + (1-a)B` is three equations in six unknowns, so the shortfall is made up by assuming F and B each vary smoothly, coupled most strongly across a step in coverage — which is where the pixel's own colour says least about either. It is solved coarse to fine, so the body's colour reaches the tip of a strand in a few sweeps rather than in as many sweeps as the strand is long. This is the multi-level scheme of Germer, Uelwer, Conrad and Harmeling (ICPR 2020), as in pymatting's `estimate_foreground_ml`, with a bilinear rather than nearest prolongation.

On composites whose two colours are known, the error at a mixed pixel falls from about 50 of 255 per channel to 5.3 on a soft outline, and from 46 to 16.6 on hair. The hair figure is the honest limit of the method: a one-pixel strand at half coverage contributes only half its own colour to what was recorded, so its neighbours outvote it, and strand interiors six pixels out improve only from 45 to 32. That is the correct trade — it is what makes a strand come out hair-coloured rather than room-coloured — but it is not a reconstruction. Recomposing `aF + (1-a)B` returns the recorded pixel to within 0.32 of 255 on a soft outline and 6.9 on hair, which measures directly how far the smoothness assumption had to override the evidence.

Only a genuine mixture is rewritten, so an opaque pixel keeps the colour the baseline gave it. Sweeping only the pixels whose coverage is not already settled is exact rather than an approximation: a pixel whose four neighbours share its coverage has a closed form, and skipping it changes no mixed pixel's estimate by more than 0.005 of 255. It is also where the cost is — not in the solve, which is about 8 ms, but in interpolating two colour planes over every pixel of every level. Restricting that brings 520×700 from 74 ms to 20 ms.

The same switch replaces the erosion on the photograph's own foreground layer. A selection outline usually takes a thin rim of the room with it, and those rim pixels are whole room rather than a mixture, so no colour method recovers a subject from them — the erosion was covering a coverage error, not a colour one. Instead the outline's neighbourhood becomes an uncertain band and the photograph decides where inside it the edge falls, reusing the guided fit above, after which the rim holds a real mixture that can be unmixed. On a disc of radius 60 outlined at 62, the erosion leaves the half-covered contour 2.5 px out; matting it lands 0.5 px out, and the room the layer carries at usable coverage goes from 233 pixels to none.

`tests/test_foreground_estimate.mjs` states these figures as assertions and `tests/browser_foreground_unmix.py` checks both paths in the app. One thing it records rather than asserts away: the shipped path writes each decontaminated colour back into the buffer it is still scanning, so a later pixel fits its colour line against neighbours already altered and its coverage is order dependent. The unmixed path writes no colour during that sweep, so the two disagree on about a tenth of a percent of mixed pixels.

### Camera processing

A webcam does not hand over radiance. It hands over a picture it has already finished: white balanced to its own guess at the room light, tone mapped, and sharpened, because a sharpened picture looks better on a video call. Compositing that into a photograph stacks one camera's opinion on another's, and the sharpening is the part that gives the insertion away even when the exposure matches — a photograph has no haloes around a person's shoulders.

Finish → **Undo the webcam's processing** measures both and takes them back out, in linear light, before anything else runs. The cast is estimated with the Minkowski-norm estimator of Finlayson and Trezzi at p = 6, which sits between grey world and the white patch and so survives a face filling the frame; it is normalised on green, so the cast goes and the exposure stays, which remains `PhotographicMatch`'s business. A known cast is recovered to within 0.008 and a neutral picture is left alone to within 0.001.

Sharpening is read off the overshoot it leaves. An unsharp mask sends `I` to `I + k(I - G*I)`, which at a step of height `h` peaks at about `h/2`, so the bright side should overshoot its plateau by about `k/2` of the step and `k` should be twice the overshoot ratio. Measured against known strengths that reads about 27% low, consistently, because the peak is sampled at a pixel rather than at the continuous maximum and the plateau it is compared against was lifted by the same mask — so the constant is calibrated rather than derived, and the test holds it to the strengths it was calibrated on. Undoing it is the fixed point of `I = I_s + k(G*I - I)`, which converges only for strengths below one; six sweeps rather than three, since at `k = 0.6` three leave a sixth of the halo and six leave a twenty-fifth. Given strengths of 0.2 to 0.8 the estimate lands within 0.03 and removes 78% to 99% of the error, measured end to end with no knowledge of the true strength.

Two honest limits. The estimate assumes a one-pixel radius, so a camera that sharpened more broadly reads as a stronger narrow mask: it removes the overshoot it can see and leaves the rest. And on the bundled recording the estimator reports no sharpening at all, which is correct — it is a compressed video file rather than a live stream — so that half of the switch only shows on a real camera. The cast half shows either way, and on that recording it falls from 0.240 to 0.001.

`PhotoProfile` in the same module measures the other chain: the photograph's black and white points in radiance, its own cast, and the power law through its median, which is the simplest curve that inverts in closed form. It corrects nothing — it is the description the forward model reads. `tests/test_imaging_profile.mjs` states the figures above as assertions and `tests/browser_undo_isp.py` checks the switch reaches the live matte and rewrites colour without disturbing coverage.

### Forward imaging

Having undone the webcam's chain, put the visitor through the photograph's. Two parts of it leave a signature a viewer reads immediately.

**Defocus.** A lens out of focus does not blur with a Gaussian; it convolves with the shape of its aperture, which is close enough to a disc. The two are not interchangeable: a Gaussian of equal width leaves a soft shoulder on every edge, where a disc holds contrast almost to the edge of the circle of confusion and then stops. Finish → **Defocus and grain as the photograph made them** convolves with a disc of radius `2σ`, which has the same second moment as the Gaussian it replaces, so the amount already measured from the photograph's own edges is honoured. It runs premultiplied and in linear light, because defocus is a sum of light: on a white-to-black step the two differ by 56 levels, and the result lands within 2 of the value the disc's own geometry predicts. A point of light becomes a uniform plateau with a hard rim — 441 pixels covered against a disc area of 441, every one carrying the same value — which is what a Gaussian cannot do.

**Grain.** Film grain is not noise of one amplitude. It is a count of developed crystals, so its variance depends on how exposed the emulsion was: strong in the midtones, vanishing where the negative is clear and where it is saturated. Modelling it as a Boolean model of grains, after Newson, Delon and Galerne, makes the local indicator Bernoulli at probability `u`, so the standard deviation goes as `√(u(1−u))`. The project already assumed a density dependence — a triangle with a floor at 0.36, divided out inside `patchStats` — so what this changes is an assumed shape for a measured one. The amplitude is fitted from the photograph's own patches, every flat patch rather than the quietest 60%, since the quietest are preferentially the shadows and highlights the curve is about.

The empirical answer is that no single shape wins. Across the twenty library photographs, eighteen yield a curve, and of those the triangle fits eight best, the Boolean model six, and four have no measurable dependence at all. Some are emphatic: `spacelab-crew` fits the triangle at R² 0.95 while the Boolean model manages 0.56, and `grace-hopper` rejects both so firmly (−2.4 and −10.4) that flat is plainly right. Others are marginal. That spread is the argument for fitting per photograph rather than committing to one model, and the fit is selected on residual rather than R², because a photograph with no density dependence has no variation for R² to be a fraction of — the flat case is exactly the one the usual measure is undefined on, and it is a real answer rather than a tie.

One honest limit, found by testing rather than assumed: the defocus half rarely engages on this library. Every scene in it has edges sharper than an upscaled webcam frame, so the correct action is to do nothing, and that is what happens — on `spacelab-crew` the print measures 0.57 px against the visitor's 0.81. The browser check therefore demonstrates the disc against a deliberately softened print, where it convolves with a radius of 4.02 for the 2.01 px of Gaussian it replaces. `tests/test_optics.mjs` states the synthetic figures as assertions and `tests/browser_forward_optics.py` reports the fit for every library scene and checks both halves engage where they apply.

### Geometry

Two places where the project settles a question with a clamp and could use what it knows instead. Finish → **Weigh the evidence for size and overlap** changes both.

**How tall to draw the visitor.** A face is about the same size on everyone, so the ratio of face height to standing height converts one into the other. The shipped code measures that ratio off the cutout and clamps it to between 0.085 and 0.115, which discards two separate things: how reliable the measurement was, and how much the ratio really varies between people. The replacement keeps them apart. Measurement precision follows from the two pixel counts it is made of — the detector's face box, good to about a pixel and a half, and the silhouette height, good to about two — so a 13-pixel face is known ten times less precisely than a 130-pixel one (sd 0.013 against 0.0013). That is combined with the adult population distribution, mean 0.1 and spread 6%, by the usual conjugate update.

The effect is that evidence is weighed rather than truncated. A ratio measured at 0.128 on a small cutout comes back at 0.104, with the measurement carrying 14% of the weight; the same ratio on a large cutout comes back at 0.126 with 94%. Against a simulated population of four thousand people with real variation and the measurement noise their pixel counts imply, the posterior's RMS error is 40% below the clamp's on a small cutout (0.0053 against 0.0088) and no worse on a large one (0.00107 against 0.00111). With nothing measured it returns the population mean and says so, rather than landing on a clamp edge. A cropped or reclining figure has no standing height for the ratio to be of, so the prior stands aside and the measurement is used alone.

Two honest notes. The band the clamp used is not badly placed — only about 1.2% of the population falls outside it — so most of the gain is from weighing noisy measurements, not from reaching outliers. And the prior is an adult one: children carry proportionally larger heads, which biases a child's estimate toward adult proportions unless the measurement is precise enough to outvote it, which a close-up child's would be.

**Who covers whom.** The occlusion mask is a hard threshold on depth, and the comment where it is built is right about why: widen the threshold *in depth* and a flat surface inside a gradual ramp half-covers the visitor everywhere, turning them into a ghost. But the softness that is wanted is not in depth, it is in space — a pixel or two across a silhouette's edge and nothing at all on a flat wall. Dividing the depth margin by the local depth gradient gives exactly that, because where depth changes by `g` levels per pixel, a depth window of `g × feather` spans `feather` pixels of space whatever `g` is; and where `g` is zero the window closes and the step is hard again, with no special case needed.

Measured on ramps of four different slopes, the hard threshold produces no transition at all and the soft one spans one to two pixels at every slope. The half-covered contour does not move, to within a pixel, which is what keeps the planner and the renderer agreeing about who is visible — the constraint `OCCLUDING_LEVELS` exists to enforce. A wall at any level is still wholly in front or wholly behind, and on a real depth field the softening touches 0.79% of the picture, along the contour. `tests/test_geometry_prior.mjs` states these figures as assertions and `tests/browser_geometry_prior.py` checks both on a depth field in the app.

### What each change is worth

Six switches were added, each defaulting off. This is the measurement of whether they help.

The plan called for RealismCNN (Zhu, Krahenbuhl, Shechtman and Efros, ICCV 2015), which scores a composite with a fine-tuned VGG-16. Its weights are still published, but it runs on BVLC Caffe through that project's MATLAB bindings, and neither is maintained -- a dependency this project cannot carry, and one that would have to be ported before it said anything at all. So the metric here is deliberately not a single opaque score. Each cue stands for something a viewer reads, and each is the cue one of the switches claims to fix, so the result says *which* change moved *which* cue rather than only that a number went up. Every cue is a distance from the photograph's own value measured on the same composite, so zero means indistinguishable on that cue and lower is always better.

| cue | what it measures | whose cue it is |
|---|---|---|
| `seam` | how brightness crosses the visitor's outline: monotone, or past a plateau and back | 1, 2, 3 |
| `detail` | high-frequency amplitude against the photograph's | 5 |
| `halo` | edge overshoot inside the visitor against the photograph's | 4 |
| `exposure` | median light level against the photograph near them | - |
| `contrast` | spread of light against the photograph near them | - |

The `seam` cue is the one that took work. The other four are measured over pixels that are wholly the visitor or wholly the photograph, so they step over the boundary -- and the boundary is exactly where a matte and an unmixing act. The first version of this table showed steps 2, 3, 5 and 6 producing bit-identical numbers for that reason. What gives a pasted edge away there is not the size of the step but its shape: crossing a real edge, brightness moves from one plateau to the other and stops, where a rim of the old background overshoots past one of them and comes back. So the cue walks the outward normal of the coverage and asks how far the pixels between the two plateaus stray outside the interval they span. It reports the ninth decile rather than the median, because a rim is local: most of a silhouette crosses cleanly whatever is wrong with the rest, and the median sits at zero for every composite.

`python tests/ablation.py` renders the same composite under each switch alone, plus all off and all on, and prints the table. One switch at a time rather than all sixty-four combinations, because with six switches the full lattice says more about interactions than about any single change. Three of the switches act when the visitor is cut out and three when they are composited, so each configuration re-cuts as well as re-renders, with a fresh renderer each time -- clearing the caches by hand left the first configuration measurably different from every later one, which is a warm-cache artefact and not a result. The baseline is run twice, far apart, and has to reproduce exactly; it does, to zero.

On `spacelab-crew`, a clean print:

| configuration | seam | detail | halo | exposure | contrast | combined |
|---|---|---|---|---|---|---|
| baseline | 0.5279 | 0.3656 | 0.0437 | 0.2230 | 0.2294 | 0.2779 |
| 1. linear light | 0.5555 | 0.3652 | **0.0267** | 0.2230 | 0.2299 | 0.2801 |
| 2. band at hair | 0.5282 | 0.3796 | 0.0457 | **0.2071** | 0.2288 | 0.2779 |
| 3. unmix the edge | **0.5052** | 0.3657 | 0.0437 | 0.2230 | 0.2294 | 0.2734 |
| 4. undo the webcam | 0.5123 | 0.3638 | **0.0266** | 0.2244 | 0.2248 | **0.2704** |
| 5. aperture and grain | 0.5279 | 0.3656 | 0.0437 | 0.2230 | 0.2294 | 0.2779 |
| 6. size and overlap | 0.5279 | 0.3656 | 0.0437 | 0.2230 | 0.2294 | 0.2779 |
| **all six** | **0.3971** | 0.3765 | 0.0504 | 0.2113 | 0.2218 | **0.2514** |

And on `kindergarten-garden`, the grainiest photograph in the library, which is the only kind where step 5's grain has anything to do:

| configuration | seam | detail | exposure | contrast | combined |
|---|---|---|---|---|---|
| baseline | 1.8867 | 0.4274 | 0.8648 | 0.2794 | 0.8646 |
| 2. band at hair | **1.5462** | 0.4267 | 0.8673 | 0.3010 | **0.7853** |
| 4. undo the webcam | 1.8229 | 0.4289 | 0.8648 | 0.2794 | 0.8490 |
| 5. aperture and grain | 2.6260 | **0.1518** | 0.8591 | 0.2895 | 0.9816 |
| **all six** | 2.7709 | 0.1549 | 0.8616 | 0.3108 | 1.0245 |

What that actually says, including the parts that are not flattering:

- **All six together are worth 9.5% on the clean print** (0.2779 to 0.2514), almost all of it in the seam, which improves by 25%. That is the headline, and it is a modest number.
- **Each change mostly moves its own cue.** Undoing the webcam's processing cuts the halo cue by 39%; unmixing the edge colour is the only single switch to improve the seam on the clean print; the forward model cuts the detail mismatch by 64% on the grainy print. Those are the cues each was built for.
- **Linear compositing makes the seam cue worse** (+5%) while improving halo and detail. Compositing a partly covered pixel as light is correct, but it brightens the transition, and a cue that looks for strays outside the plateau interval counts that as a rim. The cue is measuring something real and attributing it wrongly.
- **The forward model makes the seam worse too, and by more** (+39% on the grainy print), because grain is added right up to the silhouette. That is a genuine interaction worth fixing rather than a measurement artefact: grain should probably fade over the last pixel or two of coverage.
- **Step 6 moves no cue at all, on either print.** It is about getting the visitor's size and the overlap boundary right, and none of these five cues looks at either. That is a gap in the metric, not evidence the change does nothing -- the node test measures it directly instead, against ground truth.
- **On the grainy print the combined figure gets worse when everything is on**, driven by that seam interaction. Reporting one scene would have hidden this.

Three limits worth stating plainly. These cues are not a model of human judgement: a composite could score well on all five and still be obviously wrong for a reason none of them examines -- a shadow falling the wrong way, a person standing inside a wall. The `seam` cue is inflated on very grainy prints, where the plateaus it measures against are not flat, which is why its values exceed one on `kindergarten-garden` and why the two scenes' numbers should not be compared with each other. And `halo` is unmeasurable on that scene at all, for want of enough clean interior edges, which the table shows as `--` rather than as a zero.

`tests/test_realism_metrics.mjs` checks each cue against composites whose fault is known -- too little detail, a halo, wrong exposure, flattened contrast -- confirming that the cue meant to catch each one does, that a matched composite scores near zero on all of them, and that too small a sample is reported as unmeasured rather than as a number. `public/demo/ablation.json` and `ablation-grainy.json` hold the full results.

Finish → **Blend into the photograph** is this method and is the default. The earlier treatments remain for comparison. Without PyTorch or the harmonization weights, the studio falls back to the exposure and white-balance estimate at the visitor’s position.

### Set up another machine

For basic operation, install Python 3.11 or 3.12, run `python -m pip install -r requirements.txt`, then `python app.py`. This configuration includes point-assisted GrabCut, manual outlines, Telea inpainting, MediaPipe person cutouts, tone matching and the geometric pose editor. The studio identifies the active selection method.

To install the harmonization network independently, run `python -m server.weights --model harmonize` in an environment with PyTorch. It is a 19 MB checkpoint and runs on a processor or a graphics card. [PCT-Net](https://github.com/rakutentech/PCT-Net-Image-Harmonization) · [checkpoint](https://huggingface.co/BCMIZB/Libcom_pretrained_models/tree/2aad2ae5bcd17054dfa6f40d6f58f3d3411f2e9c)

To install the photograph's subject detector independently, run `python -m server.weights --model placement`. The app uses this local model to find the people and objects named by the presenter. [Grounding DINO Tiny checkpoint](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/tree/ff690b0a8050566c290287545bd059350f3e9096)

For the full Windows setup, select a Python environment with compatible Torch and Torchvision installed and run `.\install-models.ps1`. Restart the launcher. Model weights are verified by SHA-256 and cached locally. To enable the optional generative pose editor on an NVIDIA CUDA machine, run `.\generative\install.ps1`. The generative environment and weights are separate from the camera and geometric editing paths. [Generative setup, licenses and CLI example](generative/README.md)

### Generative comparison: keep the original people

A generative editor (FLUX.1 Kontext, Qwen-Image-Edit, Gemini, …) given the photograph, the visitor and a placement usually draws the visitor well but redraws everyone else too. **Generate with AI, keep the people** in the demo setup or under **Finish** opens [the generation page](http://127.0.0.1:5181/generate.html) with the current photograph, visitor and placement. It sends them to the editor you pick when the server was started with that service's key in the environment — `FAL_KEY` ([fal.ai](https://fal.ai): FLUX.1 Kontext, Qwen-Image-Edit), `OPENAI_API_KEY` (gpt-image) or `GEMINI_API_KEY` (Gemini) — or accepts a picture generated elsewhere. The photographs leave the machine only in the first case.

The generated picture is aligned to the photograph (SIFT and a RANSAC homography) and the people in both are outlined (DETR panoptic). What is kept from each picture is one setting on the page, **People already in the photo**, with two choices:

- **Restore their faces** (the default; `protect_faces`, `--mode faces`). The model's whole picture is kept — bodies, poses, the added people — and every real face goes back onto it. Each original person's whole head (hair, ears, jaw) is taken from the photograph and set on the figure the model drew for them, wherever it put them; a head that cannot be outlined falls back to the face alone. With **Restore the original background**, the photograph's background is also put back everywhere outside the people, and the people are regraded to its light. How much the model changed the background is measured either way (structural similarity, colour shift, share redrawn) and shown as a heat map.
- **Keep them as photographed** (`protect`, `--mode people`). Only the added people and a thin band around them are taken from the model; every original person they do not cover keeps their original pixels exactly. A person the model moved or resized keeps the model's arrangement and gets their real face back.

In both, with **Use the added people's real faces**, each added person's face is replaced with their own from the visitor photo, which may show several people; each face goes to the figure the model drew for that person. The face is aligned on five face landmarks, relit to the scene and Poisson-blended. It goes across whole: everything inside both faces' outlines (106 landmarks each), from the jawline to the upper forehead, minus hair. Hair, ears and the outline of the head stay the model's. For every original person the page reports ArcFace identity similarity with and without protection, and for each added person how much they resemble their photo.

Install the four local models (about 365 MB) with `python -m server.weights --model protect`. The face detector, the face landmarks and ArcFace come from InsightFace and are licensed for non-commercial research only. The landmark model is optional: without it the face paste falls back to a smaller region drawn from the five landmarks, brows to chin. The same pipeline runs from the command line and writes the figures and `metrics.json`:

```sh
python -m server.protect --scene photo.jpg --visitor visitor.jpg --generated generated.png --out outputs/protect/run
python tests/test_protect.py   # simulated generative drift, no API needed
```

The generation page is a small app of its own, with an **Edit** tab and a **How it works** tab that
walks through every stage of the pipeline. **Restyle the scene** is the inverse protection: the
model's edit — a relight, a background swap — is kept everywhere, and every original person is
written back over it (`protect_scene`, or `--scene-mode` on the command line). By default the
restored people are **graded into the new look**, a per-channel histogram map from their original
pixels to the model's rendering of them, so they stand in the new light while keeping their own
geometry and texture; on a real golden-hour edit their identity stayed at ArcFace 0.98–0.99.
Untick the grade switch for bit-exact restoration. Pixels outside the model's field after alignment
fall back to the original rather than a smeared border.

Two opacity guards close the artefacts live use found: the visitor's segmentation mask is closed
and hole-filled with its interior pinned opaque, so an original person's shoe cannot ghost through
a trouser leg; and the real-face paste cuts out of its region what is plainly not face in either
picture (hair coming in from the edge, a sticker), relights the face by a ratio before cloning, and
bounds how far the clone may move chroma. `tests/test_face_paste.py`
and `tests/test_scene_protect.py` hold all of this to figures. The OpenAI editor now defaults to
high quality (a blind A/B preferred it; set `OPENAI_IMAGE_QUALITY` to change it).

## Make a composition

### Step into a family picture live

The [family gallery](http://127.0.0.1:5181/families.html) has four playable examples. **Open in studio** loads the pictured family, foreground outlines, and a moving visitor at the demonstrated placement. Click **Use webcam** to take the visitor’s place. Upload a background at **Scene photograph** to try your own picture. Changing scenes from the library or upload control keeps the current webcam or recording playing.

For unfamiliar scenes, **Follow my movement** runs Depth Anything V2 Small locally once on the background. Place the visitor with their feet on a visible floor. That point anchors the starting depth. As the person moves in the camera, the live matte carries their body motion into the scene. Changes in foot position and apparent size together move them forward or backward relative to photographed objects. Dragging the visitor sets a new anchor. When replacing someone, the studio estimates depth from the reconstructed background. [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [ONNX checkpoint](https://huggingface.co/onnx-community/depth-anything-v2-small)

A position chosen from a prompt already knows its depth, including behind a subject and for a waist-up view. Use **Set depth** to override it, or for a hand-placed visitor without visible feet. **Foreground outline only** gives direct control over who stays in front. An explicit foreground outline stays in front in all three modes. Contact shadows and optional floor reflections follow visible feet. The shore example enables reflection on wet sand. The model estimates relative depth from one fixed image. Reflections, transparent surfaces, complex lighting and a limb reaching around an object can need a hand-adjusted composition.

JPEG, PNG and WebP open in the browser. A local decoder also accepts supported HEIC/HEIF and TIFF sources, applies their orientation, and retains transparency when present. The fallback works with uploads up to 48 MB and 64 megapixels. A basic install can enable scene depth independently with `python -m server.weights --model depth`.

1. **Choose the scene and visitor.** In **Layers**, use the upload controls beside **Scene photograph** and **Active person**, choose a photograph from **Scene library**, or start **Use webcam**. A transparent PNG keeps its existing alpha. For a group photograph, upload the image and choose **Select person** to isolate one individual.
2. **Add someone.** In **Add person**, drag the visitor on the preview, then adjust size, rotation or horizontal flip. With the canvas focused, arrow keys move by one pixel and Shift plus an arrow moves by ten. **Edit foreground outline** lets you tap or hand trace the subject who should stand in front of the visitor. Use exclusion taps or the correction brush for hair, glasses or a neighboring person. **Zoom** magnifies the editor up to eight times so the small brushes can be aimed; scroll or drag with the middle button to move around, or hold Ctrl and use the wheel to zoom about the pointer. The brush is measured in the photograph's own pixels, so zooming changes what you see and never what you have selected. The same editor, with the same tools and zoom, opens on the active person under **Select person**.
3. **Replace someone.** Choose **Replace** and tap the person in the scene. Inspect the outline and adjust **Removal margin** if the person has a dark fringe or stands close to a neighbor. Orange shows the additional pixels used to clear the background. Choose **Use outline**. The local inpainter reconstructs that area and the editor fits the visitor to the original subject. An independent foreground outline can put another person or object in front of the replacement. [Illustrated replacement example](http://127.0.0.1:5181/notes.html#replacement)
4. **Change the pose.** Open **Pose → Open pose editor**. Drag the body landmarks, choose a preset, or choose **Use reference photo**. **Adjust source joints** corrects where the editor attaches the texture. **Use selected scene person’s pose** borrows the outgoing subject’s pose. For an actual turn, crouch or unusual hand position, import a photograph/video in that pose or perform it on the webcam. **Freeze current frame** makes it editable as a still.
5. **Generate pose details.** In the pose editor, expand **Generate pose details**, optionally describe the clothing and click **Generate variation**. The studio sends the original appearance reference, posed texture and target joints to the local generator. Inspect both versions before applying the generated cutout. Fine facial features, hands, clothing and accessories can change.
6. **Finish.** **Blend into the photograph** is the default look. Untouched colors, a simple grayscale or brightness/contrast correction, and masked color transfer are available for comparison under **Finish**. **Keep person in scene** fixes the current composite as the background for another addition or replacement. You can undo up to eight kept layers. **Save photo** exports the rendered PNG. **Record clip** records the rendered canvas. To capture reusable *input* motion, start the webcam, use **Pose → Record webcam take**, then stop to download the take and replay it in the editor.

Uploaded scene edges are limited to 1,600 pixels for interactive editing. The live photo demo requests up to 1280 × 960 as its preferred camera capture and processes the visitor at up to 960 pixels on the long edge. The gallery clips were rendered ahead of time with the earlier exposure-and-white-balance treatment at hand-set positions; opening a family in the studio or the live demo uses the current method. The original evaluation workflows retain their 640-pixel video processing limit. Exports use the working scene resolution. The explicit foreground layer restores original pixels inside its mask. Hands passing on opposite sides of the same person require a different mask or another compositing pass. Backgrounds hidden by the original person have to be estimated.

## Compare the proposal treatments

The [original-or-inserted comparison](http://127.0.0.1:5181/notes.html#realism-test) holds the subject and pose fixed. Choose the original exposure, reveal the answer, then inspect the untreated insertion to see which lighting and texture cues changed.

The library contains eight development photographs and twelve held-out photographs. The [manifest](public/scenes.json) records the source, credit, split and checksum for each image. A **held-out** entry is reserved for the final comparison. Loading a scene starts a new composition with the current visitor.

Use one visitor recording for each comparison and settle its position and size. In Add mode, save the first one-tap outline and a separate hand trace in the foreground editor. **Finish → Evaluation tools → Build comparison** reuses the same placement and cutout frames. The two outline conditions are a hand trace and the first automatic selection. The color conditions are untreated, simple and matched. A separate flat overlay illustrates the effect of foreground restoration. The viewer can choose a view or a tie and describe what attracted attention. Save the ballot, then export session measurements as JSON.

An uploaded take supplies up to ten seconds at 12 sampled frames per second for the comparison export. This offline trial rate is independent of live preview performance. **Measure 30 seconds** counts fresh, segmented, composited and displayed input frames on the current setup. Record whether the source was a physical webcam or a replay, its resolution, the device, and the browser. Human preference, uncoached setup time and a physical-webcam frame-rate measurement require actual sessions.

For the setup-time study, open **Finish → Evaluation tools**, enter anonymous participant and scene codes, choose a method and start a timed trial. The trial starts from a blank outline and reset placement. Save the finished photo to mark completion. Add any assistance or correction notes and export the JSON. The editor keeps the first completed automatic and hand-traced comparison masks even when the working outline is later repaired.

Two [ten-second examples](http://127.0.0.1:5181/notes.html#motion) use the same licensed dance performance in a black-and-white print and a color crew photograph. Each export has 250 decoded frames at 25 fps. The four panels show the original scene, the untreated visitor, the simple correction, and matched tones. The [recorded frame checks](public/demo/verification.json) and [media credits](public/demo/credits.txt) accompany the clips. To use that recording yourself, choose **Pose → Try the recorded dancer**.

In the integrated camera test, Edge processed and displayed 752 distinct camera timestamps in 30.051 seconds, or **25.02 fps**, using a file-backed camera replaying the recording at its native 25 fps. The 250 unique source frames loop every ten seconds. This run used the blended treatment, the detailed matte and an 850 × 505 scene. `python tests/browser_capture.py --benchmark` reproduces the measurement. [Device and timing data](public/demo/live-benchmark.json)

## Reproduction

The backend checks run with `python -m unittest discover -s tests`. Browser checks require Python Playwright and a Chromium browser. On this laptop, the following commands use the installed Edge browser. The studio workflow check uses a running local server.

```powershell
$env:BROWSER_CHANNEL = 'msedge'
python tests/browser_engine.py
python tests/browser_linear_compositing.py
node tests/test_linear_compositor.mjs
python tests/browser_band_matte.py
node tests/test_band_matte.mjs
python tests/browser_foreground_unmix.py
node tests/test_foreground_estimate.mjs
python tests/browser_undo_isp.py
node tests/test_imaging_profile.mjs
python tests/browser_forward_optics.py
node tests/test_optics.mjs
python tests/browser_geometry_prior.py
node tests/test_geometry_prior.mjs
node tests/test_realism_metrics.mjs
python tests/ablation.py
python tests/browser_mask_zoom.py
python tests/check_pose_browser.py
python tests/browser_study.py
python tests/browser_timing.py
python tests/browser_removal_margin.py
python tests/browser_studio.py
python tests/browser_capture.py
python tests/browser_live_depth.py
python tests/browser_family_scenes.py
python tests/browser_presentation.py
python tests/browser_photographic_matte.py
python tests/browser_auto_placement.py
python tests/browser_auto_placement.py --real
node tests/test_placement_plan.mjs
python tests/browser_camera_lifecycle.py
python tests/browser_audience.py
python scripts/check_family_scenes.py
python scripts/fetch_scene_bank.py --verify
```

`python tests/browser_engine.py --benchmark` also measures the matched renderer on a 640 × 480 synthetic camera stream for thirty seconds. The browser checks cover foreground pixel restoration, fixed color transfer, source alpha, real local segmentation and pose detection, reference-pose transfer, replacement through the editor, undo, synchronized export and blind voting. Browser runtime assets can be rebuilt with `python scripts/fetch_browser_runtime.py`. The illustrated methods and photo credits are in [Field notes](public/notes.html).
