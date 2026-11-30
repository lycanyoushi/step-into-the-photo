"""Check foreground unmixing against the single-sample pull in the real app.

Two things are worth proving here rather than in node. That the switch reaches
the live camera matte and rewrites only mixed pixels, and that the photograph's
own foreground layer keeps its whole outline instead of being eroded away from
it -- the erosion being the thing this step exists to remove.
"""

import os
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/unmix-check",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/unmix-check"
        )
        result = page.evaluate(
            """async () => {
          const { PersonCutout } = await import('/media.js');
          const { unmixing } = await import('/foreground-estimate.js');
          const video = document.createElement('video');
          video.muted = true;
          video.src = '/demo/movement.mp4';
          await new Promise(resolve => video.onloadeddata = resolve);
          video.currentTime = 4.80;
          await new Promise(resolve => video.onseeked = resolve);

          // The same frame cut both ways, from the same still video.
          const shots = {};
          for (const mode of ['sample', 'multilevel']) {
            unmixing.mode = mode;
            const cutter = new PersonCutout({ live: true, photographic: true });
            const cut = await cutter.frame(video, { time: 4.8 });
            const ctx = cut.getContext('2d');
            shots[mode] = {
              method: cutter.method,
              unmix: cutter.unmix,
              pixels: Array.from(ctx.getImageData(0, 0, cut.width, cut.height).data),
              width: cut.width,
              height: cut.height
            };
          }
          unmixing.mode = 'sample';

          const a = shots.sample, b = shots.multilevel;
          let colorMoved = 0, opaqueMoved = 0, clearMoved = 0, alphaMoved = 0, partial = 0;
          let pulled = 0, drift = 0;
          for (let i = 0; i < a.pixels.length; i += 4) {
            const coverage = a.pixels[i + 3];
            if (b.pixels[i + 3] !== coverage) alphaMoved++;
            const moved = a.pixels[i] !== b.pixels[i] ||
                          a.pixels[i + 1] !== b.pixels[i + 1] ||
                          a.pixels[i + 2] !== b.pixels[i + 2];
            if (moved) colorMoved++;
            if (coverage === 255 && moved) opaqueMoved++;
            if (coverage === 0 && moved) clearMoved++;
            if (coverage > 0 && coverage < 255) {
              partial++;
              if (moved) pulled++;
              drift += Math.abs(a.pixels[i] - b.pixels[i]) +
                       Math.abs(a.pixels[i + 1] - b.pixels[i + 1]) +
                       Math.abs(a.pixels[i + 2] - b.pixels[i + 2]);
            }
          }
          return {
            sampleMethod: a.method, unmixMethod: b.method, unmix: b.unmix,
            sampleUnmix: a.unmix, partial, colorMoved, opaqueMoved, clearMoved,
            alphaMoved, pulled, drift: partial ? drift / (3 * partial) : 0
          };
        }"""
        )
        assert result["sampleUnmix"] is None, result["sampleUnmix"]
        assert result["unmix"] and result["unmix"]["unmixed"] > 200, result["unmix"]
        assert result["sampleMethod"] == "MediaPipe multiclass", result["sampleMethod"]
        assert result["unmixMethod"].endswith("+ unmixed"), result["unmixMethod"]
        # Coverage is computed from the same code either way, but not quite to
        # the same answer, and the reason is worth recording: the baseline
        # writes each decontaminated colour back into the very buffer it is
        # still scanning, so a later pixel fits its colour line against
        # neighbours that have already been altered. Its coverage is therefore
        # order dependent. The unmixed path writes no colour during the sweep,
        # so it gets the uncoupled answer. The two differ on a handful of
        # pixels out of a frame -- small, but not zero, and not noise.
        drifted = 100 * result["alphaMoved"] / (result["partial"] or 1)
        assert result["alphaMoved"] < 0.05 * result["partial"], (
            f"{result['alphaMoved']} of {result['partial']} mixed pixels changed coverage "
            f"({drifted:.1f}%), far more than the feedback in the baseline explains"
        )
        assert result["opaqueMoved"] == 0, f"{result['opaqueMoved']} opaque pixels changed colour"
        assert result["clearMoved"] == 0, f"{result['clearMoved']} clear pixels changed colour"
        assert result["colorMoved"] - result["pulled"] <= result["alphaMoved"], result
        assert result["pulled"] > 200, result
        print(
            f"PASS: unmixing rewrote {result['unmix']['unmixed']} mixed pixels "
            f"({result['pulled']} of {result['partial']} differ from the single-sample pull, "
            f"mean {result['drift']:.1f}/255 per channel), swept "
            f"{result['unmix']['swept']} over {result['unmix']['levels']} levels; "
            f"no certain pixel moved, and {result['alphaMoved']} pixels "
            f"({drifted:.2f}%) shifted coverage through the baseline's own feedback."
        )

        # The photograph's own foreground layer. A selection outline takes a
        # thin rim of whatever stood behind the subject with it, and those rim
        # pixels are whole room, not a mixture, so no amount of colour work
        # recovers a subject from them. The baseline pulls the outline in by a
        # pixel and hopes; the replacement makes the outline's neighbourhood
        # uncertain and lets the photograph say where the edge is.
        #
        # So the measurement is where the half-covered contour lands. The
        # subject here is a disc of radius 60 and the outline is drawn at 62,
        # two pixels too generous, exactly the error the erosion exists for.
        layer = page.evaluate(
            """async () => {
          const { SceneRenderer } = await import('/engine.js');
          const { makeCanvas } = await import('/canvas.js');
          const { unmixing } = await import('/foreground-estimate.js');
          const SIZE = 240, CENTRE = 120, SUBJECT = 60, OUTLINE = 62;
          const scene = makeCanvas(SIZE, SIZE);
          const sctx = scene.getContext('2d');
          sctx.fillStyle = 'rgb(16,48,160)';
          sctx.fillRect(0, 0, SIZE, SIZE);
          sctx.fillStyle = 'rgb(255,208,64)';
          sctx.beginPath();
          sctx.arc(CENTRE, CENTRE, SUBJECT, 0, 2 * Math.PI);
          sctx.fill();
          const mask = makeCanvas(SIZE, SIZE);
          const mctx = mask.getContext('2d');
          mctx.fillStyle = '#000';
          mctx.fillRect(0, 0, SIZE, SIZE);
          mctx.fillStyle = '#fff';
          mctx.beginPath();
          mctx.arc(CENTRE, CENTRE, OUTLINE, 0, 2 * Math.PI);
          mctx.fill();

          const engine = new SceneRenderer(makeCanvas());
          engine.setScene(scene);
          const measure = (mode) => {
            unmixing.mode = mode;
            engine.setForeground(mask);
            const layer = engine.foreground;
            const data = layer
              .getContext('2d', { willReadFrequently: true })
              .getImageData(0, 0, layer.width, layer.height).data;
            // Walk out along the four axes and find where coverage passes a
            // half. Averaging the four removes any bias from one direction.
            const crossings = [];
            for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
              for (let r = 40; r < 80; r++) {
                const x = CENTRE + dx * r, y = CENTRE + dy * r;
                if (data[4 * (y * SIZE + x) + 3] < 128) { crossings.push(r); break; }
              }
            }
            let covered = 0, partial = 0, roomKept = 0;
            for (let y = 0; y < SIZE; y++) {
              for (let x = 0; x < SIZE; x++) {
                const coverage = data[4 * (y * SIZE + x) + 3];
                if (coverage > 0) covered++;
                if (coverage > 0 && coverage < 255) partial++;
                // Room that the layer still carries at better than half
                // coverage: strictly outside the subject, inside the outline.
                const radius = Math.hypot(x - CENTRE, y - CENTRE);
                if (radius > SUBJECT + 1 && coverage > 128) roomKept++;
              }
            }
            return {
              contour: crossings.reduce((s, v) => s + v, 0) / crossings.length,
              crossings, covered, partial, roomKept
            };
          };
          const baseline = measure('sample');
          const matted = measure('multilevel');
          unmixing.mode = 'sample';
          return { baseline, matted, matte: engine.foregroundMatte, subject: SUBJECT, outline: OUTLINE };
        }"""
        )
        baseline, matted = layer["baseline"], layer["matted"]
        subject, outline = layer["subject"], layer["outline"]
        assert layer["matte"] and layer["matte"]["unknown"] > 100, layer["matte"]
        assert baseline["partial"] > 0 and matted["partial"] > 0, layer
        # The baseline lands between the subject and the outline, because a
        # fixed inward pull cannot know which it is aiming at.
        assert subject < baseline["contour"] <= outline + 1, baseline
        # The matted contour has to land closer to the subject's real edge.
        baseline_miss = abs(baseline["contour"] - subject)
        matted_miss = abs(matted["contour"] - subject)
        assert matted_miss < baseline_miss, (
            f"matted contour at {matted['contour']:.2f} is no closer to the subject's "
            f"edge at {subject} than the eroded one at {baseline['contour']:.2f}"
        )
        # And it has to carry less of the room at usable coverage.
        assert matted["roomKept"] < baseline["roomKept"], layer
        print(
            f"PASS: outline drawn at {outline} around a subject of {subject}. "
            f"The erosion leaves the contour at {baseline['contour']:.2f} "
            f"(off by {baseline_miss:.2f}); matting puts it at {matted['contour']:.2f} "
            f"(off by {matted_miss:.2f}), over a band of {layer['matte']['unknown']} pixels. "
            f"Room kept at usable coverage {baseline['roomKept']} -> {matted['roomKept']}."
        )

        markup = page.evaluate(
            "fetch('/').then(r => r.text()).then(t => t.includes('id=\"unmix-foreground\"'))"
        )
        assert markup, "the studio has no unmixing switch"
        print("PASS: the studio exposes the switch.")
        browser.close()


if __name__ == "__main__":
    main()
