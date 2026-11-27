"""Check band matting against the baseline cutout on a real studio frame.

The premise of the whole step is that the bundled multiclass model labels hair
apart from skin and clothing, so that is checked here on an actual frame rather
than assumed.
"""

import os
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/band-check",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/band-check"
        )
        result = page.evaluate(
            """async () => {
          const { PersonCutout } = await import('/media.js');
          const { matting, fineCategories, BAND, CLASS, UNKNOWN } = await import('/band-matte.js');
          const video = document.createElement('video');
          video.muted = true;
          video.src = '/demo/movement.mp4';
          await new Promise(resolve => video.onloadeddata = resolve);
          video.currentTime = 4.80;
          await new Promise(resolve => video.onseeked = resolve);

          // Does the model actually report hair on this frame?
          const { FilesetResolver, ImageSegmenter } =
            await import('/vendor/mediapipe/vision_bundle.mjs');
          const files = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');
          const segmenter = await ImageSegmenter.createFromOptions(files, {
            baseOptions: {
              modelAssetPath: '/vendor/mediapipe/selfie_multiclass_256x256.tflite',
              delegate: 'GPU'
            },
            runningMode: 'IMAGE',
            outputCategoryMask: true,
            outputConfidenceMasks: false
          });
          const plate = document.createElement('canvas');
          plate.width = 256;
          plate.height = 256;
          plate.getContext('2d').drawImage(video, 0, 0, 256, 256);
          let histogram = null, widths = null;
          segmenter.segment(plate, (out) => {
            const labels = out.categoryMask.getAsUint8Array();
            histogram = Array.from({ length: 6 }, () => 0);
            for (const label of labels) if (label < 6) histogram[label]++;
            const fine = fineCategories(labels, 256, 256, new Float32Array(labels.length));
            const seen = new Set();
            for (const value of fine) seen.add(Math.round(10 * value) / 10);
            widths = [...seen].sort((a, b) => a - b);
          });

          // The same frame cut both ways, from the same still video.
          const shots = {};
          for (const mode of ['colorline', 'band']) {
            matting.mode = mode;
            const cutter = new PersonCutout({ live: true, photographic: true });
            const cut = await cutter.frame(video, { time: 4.8 });
            const ctx = cut.getContext('2d');
            shots[mode] = {
              method: cutter.method,
              band: cutter.band && { radius: cutter.band.radius, unknown: cutter.band.unknown },
              trimap: cutter.band ? Array.from(cutter.band.trimap) : null,
              bounds: { ...cut.foregroundBounds },
              pixels: Array.from(ctx.getImageData(0, 0, cut.width, cut.height).data),
              width: cut.width,
              height: cut.height
            };
          }
          matting.mode = 'colorline';

          const a = shots.colorline, b = shots.band;
          const box = b.bounds;
          let changed = 0, outsideBand = 0, colorMoved = 0, gained = 0, lost = 0;
          for (let y = 0; y < a.height; y++) {
            for (let x = 0; x < a.width; x++) {
              const i = 4 * (y * a.width + x);
              const difference = b.pixels[i + 3] - a.pixels[i + 3];
              if (!difference) continue;
              changed++;
              if (difference > 0) gained++; else lost++;
              const inside = x >= box.x && x < box.x + box.width &&
                             y >= box.y && y < box.y + box.height;
              const label = inside
                ? b.trimap[(y - box.y) * box.width + (x - box.x)]
                : 0;
              if (!inside || label !== UNKNOWN) outsideBand++;
            }
          }
          // Color is refineCameraEdge's business either way, but it reads the
          // coverage this step wrote, so it is allowed to differ; what must not
          // differ is any fully covered pixel's own color.
          for (let i = 0; i < a.pixels.length; i += 4) {
            if (a.pixels[i + 3] !== 255 || b.pixels[i + 3] !== 255) continue;
            if (a.pixels[i] !== b.pixels[i] || a.pixels[i + 1] !== b.pixels[i + 1] ||
                a.pixels[i + 2] !== b.pixels[i + 2]) colorMoved++;
          }
          const opacity = (shot, x, y, w, h) => {
            let sum = 0;
            for (let v = y; v < y + h; v++)
              for (let u = x; u < x + w; u++) sum += shot.pixels[4 * (v * shot.width + u) + 3];
            return sum / (w * h);
          };
          return {
            histogram, widths, hairWidth: BAND[CLASS.hair],
            baselineMethod: a.method, bandMethod: b.method, band: b.band,
            pixels: a.width * a.height, changed, outsideBand, colorMoved, gained, lost,
            cornerBaseline: opacity(a, a.width - 40, a.height - 40, 32, 32),
            cornerBand: opacity(b, b.width - 40, b.height - 40, 32, 32)
          };
        }"""
        )
        histogram = result["histogram"]
        assert histogram, result
        # 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 accessory.
        assert histogram[1] > 200, f"no hair labelled on this frame: {histogram}"
        assert histogram[4] > 1000, f"no clothing labelled on this frame: {histogram}"
        assert round(result["hairWidth"], 1) in result["widths"], result["widths"]
        print(f"PASS: model labels hair on this frame. class pixels {histogram}")

        assert result["baselineMethod"] == "MediaPipe multiclass", result["baselineMethod"]
        assert result["bandMethod"] == "MediaPipe multiclass + band matte", result["bandMethod"]
        assert result["band"] and result["band"]["unknown"] > 1000, result["band"]
        assert result["changed"] > 500, result
        assert result["outsideBand"] == 0, f"{result['outsideBand']} pixels changed outside the band"
        assert result["colorMoved"] == 0, f"{result['colorMoved']} opaque pixels changed color"
        assert result["cornerBaseline"] < 0.5 and result["cornerBand"] < 0.5, result
        share = 100 * result["changed"] / result["pixels"]
        print(
            f"PASS: band matting changed {result['changed']} pixels "
            f"({share:.1f}% of the frame, {result['gained']} gained, {result['lost']} lost), "
            f"none outside the band, radius {result['band']['radius']}."
        )

        markup = page.evaluate(
            "fetch('/').then(r => r.text()).then(t => t.includes('id=\"band-matte\"'))"
        )
        assert markup, "the studio has no band matting switch"
        print("PASS: the studio exposes the switch.")
        browser.close()


if __name__ == "__main__":
    main()
