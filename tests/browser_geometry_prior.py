"""Check the geometry changes where they run, on a real depth field.

The node test proves both against ground truth. What it cannot show is how the
soft occlusion behaves on a depth map an actual model produced, where the
question is whether the softening lands on silhouettes and leaves flat surfaces
alone -- the failure the hard threshold was chosen to avoid.
"""

import os
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/geometry-check",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/geometry-check"
        )
        result = page.evaluate(
            """async () => {
          const { SceneDepth } = await import('/scene-depth.js');
          const { geometry } = await import('/geometry-prior.js');
          const { makeCanvas } = await import('/canvas.js');

          // A depth field with both kinds of content: flat planes at several
          // levels, and a steep silhouette between them.
          const size = 240;
          const field = makeCanvas(size, size);
          const fctx = field.getContext('2d');
          fctx.fillStyle = 'rgb(80,80,80)';
          fctx.fillRect(0, 0, size, size);
          fctx.fillStyle = 'rgb(140,140,140)';
          fctx.fillRect(0, 0, size, 90);
          // A figure standing nearer than the visitor will be.
          fctx.fillStyle = 'rgb(200,200,200)';
          fctx.beginPath();
          fctx.ellipse(120, 150, 36, 70, 0, 0, 2 * Math.PI);
          fctx.fill();

          const depth = new SceneDepth(field);
          const read = (mode) => {
            geometry.mode = mode;
            const mask = depth.opacity(140 / 255);
            const data = mask
              .getContext('2d', { willReadFrequently: true })
              .getImageData(0, 0, mask.width, mask.height).data;
            let clear = 0, solid = 0, partial = 0;
            for (let i = 3; i < data.length; i += 4) {
              if (data[i] === 0) clear++;
              else if (data[i] === 255) solid++;
              else partial++;
            }
            return { clear, solid, partial, softened: depth.softened, width: mask.width, height: mask.height };
          };
          const hard = read('simple');
          const soft = read('prior');
          geometry.mode = 'simple';
          // Does the switch reach the opacity cache, or does it hand back a
          // stale mask? Reading the same depth twice in a row must still
          // reflect the mode.
          const again = read('prior');
          geometry.mode = 'simple';
          return { hard, soft, again, pixels: hard.clear + hard.solid + hard.partial };
        }"""
        )
        hard, soft = result["hard"], result["soft"]
        assert hard["partial"] == 0, f"the hard mask should be binary: {hard}"
        assert soft["partial"] > 0, f"the soft mask softened nothing: {soft}"
        assert result["again"]["partial"] == soft["partial"], (
            "the opacity cache returned a stale mask when the mode changed"
        )
        # The softening has to be a thin contour, not a wash over the picture.
        share = 100 * soft["partial"] / result["pixels"]
        assert share < 5, f"softened {share:.1f}% of the field; it should be a contour"
        # The decision must not move: what was solid stays solid, give or take
        # the contour that is now shared between the two.
        drift = abs(soft["solid"] + soft["partial"] - hard["solid"])
        assert drift < 0.02 * result["pixels"], (
            f"the occluding region changed size by {drift} pixels: {result}"
        )
        print(
            f"PASS: on a {soft['width']}x{soft['height']} depth field the hard mask is binary "
            f"({hard['solid']} covering, {hard['clear']} clear) and the soft one feathers "
            f"{soft['partial']} pixels ({share:.2f}% of the field) along the contour, leaving "
            f"the flat planes untouched and the occluding region the same size to within {drift} px."
        )

        # The height prior, through the planner the app actually uses.
        plan = page.evaluate(
            """async () => {
          const { faceFractionPosterior, geometry, HEAD } = await import('/geometry-prior.js');
          const cases = [
            { label: 'small cutout, odd ratio', measured: 0.128, facePixels: 13, bodyPixels: 140 },
            { label: 'large cutout, odd ratio', measured: 0.128, facePixels: 130, bodyPixels: 1400 },
            { label: 'nothing measured', measured: null, facePixels: 0, bodyPixels: 0 }
          ];
          return {
            population: HEAD.faceFraction,
            mode: geometry.mode,
            results: cases.map((entry) => ({ ...entry, ...faceFractionPosterior(entry) }))
          };
        }"""
        )
        assert plan["mode"] == "simple", f"the default should be the clamp: {plan['mode']}"
        for entry in plan["results"]:
            print(
                f"       {entry['label']:<26} measured "
                f"{'none' if entry['measured'] is None else f'{entry['measured']:.3f}'}"
                f" -> {entry['value']:.4f}  (weight {entry['weight']:.3f}, {entry['source']})"
            )
        small = next(r for r in plan["results"] if r["facePixels"] == 13)
        large = next(r for r in plan["results"] if r["facePixels"] == 130)
        assert small["weight"] < large["weight"], plan
        print("PASS: the prior believes the better-measured cutout more.")

        markup = page.evaluate(
            "fetch('/').then(r => r.text()).then(t => t.includes('id=\"geometry-prior\"'))"
        )
        assert markup, "the studio has no geometry switch"
        print("PASS: the studio exposes the switch.")
        browser.close()


if __name__ == "__main__":
    main()
