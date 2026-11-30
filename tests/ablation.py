"""Measure what each change is worth, one switch at a time.

Six switches were added, each defaulting off so the baseline stays reachable.
This renders the same composite under each of them alone, plus all off and all
on, and measures the realism cues on every result. One switch at a time rather
than all sixty-four combinations: with six switches the full lattice would say
more about interactions than about any single change, and the question being
asked here is what each change contributes over the shipped behaviour.

Three of the switches act when the visitor is cut out and three when they are
composited, so each configuration re-cuts as well as re-renders.

Writes public/demo/ablation.json and prints the table. Run:

    python tests/ablation.py
"""

import argparse
import json
import os
import pathlib
from playwright.sync_api import sync_playwright

# Each switch, the module holding it, and the two settings. Mirrors ABLATION in
# public/realism-metrics.js; the browser side asserts they agree.
SWITCHES = [
    ("compositing", 1, "composite in linear light"),
    ("matting", 2, "widen the band at hair"),
    ("unmixing", 3, "unmix the edge colour"),
    ("imaging", 4, "undo the webcam's processing"),
    ("optics", 5, "aperture defocus and density grain"),
    ("geometry", 6, "weigh size and overlap"),
]

MEASURE = """async ({ scene, configurations, time }) => {
  const { PersonCutout } = await import('/media.js');
  const { SceneRenderer } = await import('/engine.js');
  const { makeCanvas } = await import('/canvas.js');
  const { measureRealism, ABLATION } = await import('/realism-metrics.js');
  const { matting } = await import('/band-matte.js');
  const { unmixing } = await import('/foreground-estimate.js');
  const { imaging } = await import('/imaging-profile.js');
  const { optics } = await import('/optics.js');
  const { geometry } = await import('/geometry-prior.js');

  const settings = { matting, unmixing, imaging, optics, geometry };
  // The table in the metrics module and the switches here have to be the same
  // set, or the report names changes that were never made.
  const named = ABLATION.map((entry) => entry.key).sort().join(',');

  const load = (src) => new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('could not load ' + src));
    image.src = src;
  });
  const photograph = await load(scene);
  const video = document.createElement('video');
  video.muted = true;
  video.src = '/demo/movement.mp4';
  await new Promise((resolve, reject) => { video.onloadeddata = resolve; video.onerror = reject; });
  video.currentTime = time;
  await new Promise((resolve) => { video.onseeked = resolve; });

  const results = [];
  let size = [0, 0];
  for (const configuration of configurations) {
    // Cutting and compositing both read these, so set them before either.
    for (const [key, holder] of Object.entries(settings)) {
      const entry = ABLATION.find((item) => item.key === key);
      holder.mode = configuration.on.includes(key) ? entry.on : entry.off;
    }
    const compositing = configuration.on.includes('compositing') ? 'linear' : 'srgb';

    const cutter = new PersonCutout({ live: true, photographic: true });
    const cut = await cutter.frame(video, { time });

    // A fresh renderer per configuration. Clearing the caches by hand left the
    // first configuration measurably different from every later one, which is
    // a warm-cache artefact and not a result; starting over costs a second and
    // removes the question.
    const output = makeCanvas();
    const engine = new SceneRenderer(output);
    engine.setScene(photograph);
    size = [output.width, output.height];
    engine.render(cut, { look: 'natural', width: 0.34, x: 0.5, y: 0.62, compositing });

    const ctx = output.getContext('2d', { willReadFrequently: true });
    const composite = ctx.getImageData(0, 0, output.width, output.height);
    // engine.liveLayer holds the visitor alone, in output coordinates, so its
    // coverage says exactly which pixels are theirs.
    const layer = engine.liveLayer
      .getContext('2d', { willReadFrequently: true })
      .getImageData(0, 0, output.width, output.height).data;
    const at = (x, y) => layer[4 * (y * output.width + x) + 3];
    let left = output.width, right = -1, top = output.height, bottom = -1;
    for (let y = 0; y < output.height; y++) {
      for (let x = 0; x < output.width; x++) {
        if (at(x, y) < 250) continue;
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    }
    if (right < left) { results.push({ ...configuration, error: 'the visitor was not drawn' }); continue; }
    // The photograph is sampled from a band around the visitor rather than the
    // whole picture, so exposure and contrast are compared against the light
    // where they are standing and not against the average of the scene.
    const padX = Math.round(0.6 * (right - left + 1));
    const padY = Math.round(0.3 * (bottom - top + 1));
    const near = (x, y) =>
      x >= left - padX && x <= right + padX && y >= top - padY && y <= bottom + padY;
    // The seam cue needs the coverage itself, not a predicate, since it walks
    // the outward normal of it.
    const coverage = new Uint8Array(output.width * output.height);
    for (let i = 0; i < coverage.length; i++) coverage[i] = layer[4 * i + 3];
    const report = measureRealism(composite, {
      visitor: (x, y) => at(x, y) >= 250,
      scene: (x, y) => near(x, y) && at(x, y) === 0,
      coverage
    });
    results.push({
      ...configuration,
      method: cutter.method,
      compositing: output.dataset?.compositing ?? compositing,
      box: { left, top, right, bottom },
      cues: report.cues,
      combined: report.combined,
      detail: {
        visitor: report.detail.visitor?.amplitude ?? null,
        scene: report.detail.scene?.amplitude ?? null
      },
      halo: {
        visitor: report.halo.visitor?.overshoot ?? null,
        scene: report.halo.scene?.overshoot ?? null,
        edges: [report.halo.visitor?.edges ?? 0, report.halo.scene?.edges ?? 0]
      },
      tone: {
        visitor: report.tone.visitor?.median ?? null,
        scene: report.tone.scene?.median ?? null
      },
      seam: report.seam
        ? { rim: report.seam.rim, worst: report.seam.worst, pixels: report.seam.seam }
        : null,
      // What the renderer says it did, so a configuration that changed
      // nothing can be told apart from one that was never asked to.
      applied: {
        grain: engine.grain ? { model: engine.grain.model, sigma: engine.grain.sigma, pixels: engine.grain.grained } : null,
        defocus: engine.defocus ? { sigma: engine.defocus.sigma, radius: engine.defocus.radius } : null,
        isp: cutter.isp ? { strength: cutter.isp.strength, gains: cutter.isp.gains } : null,
        band: cutter.band ? { radius: cutter.band.radius, unknown: cutter.band.unknown } : null,
        unmix: cutter.unmix ? { unmixed: cutter.unmix.unmixed } : null
      }
    });
  }
  for (const [key, holder] of Object.entries(settings)) {
    holder.mode = ABLATION.find((item) => item.key === key).off;
  }
  return { named, results, size };
}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="/scene-bank/spacelab-crew.jpg")
    parser.add_argument("--time", type=float, default=4.8)
    parser.add_argument(
        "--out",
        default=str(pathlib.Path(__file__).resolve().parent.parent / "public" / "demo" / "ablation.json"),
    )
    args = parser.parse_args()

    keys = [key for key, _, _ in SWITCHES]
    configurations = [{"label": "baseline", "on": []}]
    configurations += [{"label": key, "on": [key]} for key in keys]
    configurations.append({"label": "all", "on": keys})
    # The same configuration twice, far apart in the run, to show the numbers
    # are the render's and not the order's.
    configurations.append({"label": "baseline-again", "on": []})

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/ablation",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/ablation"
        )
        page.set_default_timeout(180000)
        payload = page.evaluate(
            MEASURE,
            {"scene": args.scene, "configurations": configurations, "time": args.time},
        )
        browser.close()

    assert payload["named"] == ",".join(sorted(keys)), (
        f"the harness and the metrics module disagree about the switches: "
        f"{payload['named']} against {','.join(sorted(keys))}"
    )
    results = payload["results"]
    errors = [r for r in results if r.get("error")]
    assert not errors, f"configurations failed: {errors}"

    baseline = next(r for r in results if r["label"] == "baseline")
    titles = {key: title for key, _, title in SWITCHES}
    steps = {key: step for key, step, _ in SWITCHES}
    cues = ["seam", "detail", "halo", "exposure", "contrast"]

    print(f"Scene {args.scene} at {payload['size'][0]}x{payload['size'][1]}, frame {args.time}s.")
    print("Each cue is a distance from the photograph's own value; lower is better.\n")
    header = f"{'configuration':<24}" + "".join(f"{cue:>10}" for cue in cues) + f"{'combined':>11}{'vs base':>10}"
    print(header)
    print("-" * len(header))

    def row(result):
        label = result["label"]
        name = "baseline" if label == "baseline" else (
            "all six" if label == "all" else f"{steps[label]}. {titles[label]}"
        )
        cells = "".join(
            f"{result['cues'][cue]:>10.4f}" if result["cues"][cue] is not None else f"{'--':>10}"
            for cue in cues
        )
        combined = result["combined"]
        delta = ""
        if label != "baseline" and combined is not None and baseline["combined"] is not None:
            change = combined - baseline["combined"]
            delta = f"{change:+10.4f}"
        print(f"{name[:24]:<24}{cells}{combined:>11.4f}{delta:>10}")

    row(baseline)
    for key in keys:
        row(next(r for r in results if r["label"] == key))
    row(next(r for r in results if r["label"] == "all"))

    repeat = next((r for r in results if r["label"] == "baseline-again"), None)
    if repeat:
        drift = max(
            abs((repeat["cues"][cue] or 0) - (baseline["cues"][cue] or 0))
            for cue in cues
            if repeat["cues"][cue] is not None and baseline["cues"][cue] is not None
        )
        assert drift < 1e-6, (
            f"the baseline did not reproduce when run again ({drift:.2e} drift); "
            "the measurements depend on run order"
        )
        print()
        print(f"  the baseline reproduces exactly when run again (drift {drift:.1e}).")

    # What moved, and what did not. A switch that changes nothing on these cues
    # is reported as such: the cues are narrow, and several of these changes
    # are about correctness at the edge rather than about any of them.
    print()
    expected = {"seam": [1, 2, 3], "detail": [5], "halo": [4]}
    for key in keys:
        result = next(r for r in results if r["label"] == key)
        moved = [
            cue
            for cue in cues
            if result["cues"][cue] is not None
            and baseline["cues"][cue] is not None
            and abs(result["cues"][cue] - baseline["cues"][cue]) > 1e-4
        ]
        improved = [
            cue for cue in moved if result["cues"][cue] < baseline["cues"][cue] - 1e-4
        ]
        # Each change was built to move a particular cue. Saying which, and
        # whether it did, is the difference between an ablation and a list of
        # numbers -- and a change that moves everything except its own cue is
        # the interesting case.
        target = next((cue for cue, owners in expected.items() if steps[key] in owners), None)
        verdict = ""
        if target:
            before = baseline["cues"][target]
            after = result["cues"][target]
            if before is None or after is None:
                verdict = f"  [{target}: not measurable on this scene]"
            else:
                change = after - before
                share = f"{100 * change / before:+.0f}%" if before else "n/a"
                verdict = f"  [{target} {before:.4f} -> {after:.4f}, {share}]"
        if not moved:
            print(f"  {steps[key]}. {titles[key]}: no measured cue moved.{verdict}")
        else:
            print(
                f"  {steps[key]}. {titles[key]}: moved {', '.join(moved)}"
                + (f"; improved {', '.join(improved)}" if improved else "; none improved")
                + verdict
            )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "scene": args.scene,
                "time": args.time,
                "size": payload["size"],
                "note": (
                    "Per-cue distances from the photograph's own value; lower is better. "
                    "Cues are narrow and do not measure everything these changes do."
                ),
                "results": results,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
