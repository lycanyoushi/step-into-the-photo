"""Check the forward imaging model in the app, and on the real photographs.

The node test proves the disc and the grain shape against synthetic cases.
The question that can only be answered here is empirical: do the photographs
in the library actually have grain that depends on density, and which of the
candidate shapes do they follow? A model that fits nothing is worth knowing
about, so this reports the fit for every scene rather than asserting one.
"""

import json
import os
import pathlib
from playwright.sync_api import sync_playwright


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    scenes = json.loads((root / "public" / "scenes.json").read_text(encoding="utf-8"))
    sources = [
        {"id": scene["id"], "url": "/" + scene["image"].lstrip("./")}
        for scene in scenes
        if scene.get("image")
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/optics-check",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/optics-check"
        )

        # What the library's grain actually does with density.
        curves = page.evaluate(
            """async (sources) => {
          const { PrintTexture } = await import('/print-texture.js');
          const { pictureFrame } = await import('/finish.js');
          const load = (src) => new Promise((resolve, reject) => {
            const image = new Image();
            image.onload = () => resolve(image);
            image.onerror = () => reject(new Error('could not load ' + src));
            image.src = src;
          });
          const out = [];
          for (const source of sources) {
            let scene;
            try { scene = await load(source.url); } catch (error) { out.push({ ...source, error: String(error) }); continue; }
            const texture = new PrintTexture(scene, pictureFrame(scene));
            out.push({
              ...source,
              amplitude: texture.photo ? texture.photo.fine : null,
              correlation: texture.photo ? texture.photo.correlation : null,
              patches: texture.photo?.patches?.length ?? 0,
              model: texture.density?.model ?? null,
              fit: texture.density?.fit ?? null,
              scores: texture.density?.scores ?? null,
              samples: texture.density?.samples ?? null
            });
          }
          return out;
        }""",
            sources,
        )

        usable = [c for c in curves if c.get("model") and c["model"] != "none"]
        assert usable, f"no scene produced a grain curve: {curves}"
        print(f"PASS: fitted a grain curve on {len(usable)} of {len(curves)} library scenes.")
        tally = {}
        for curve in usable:
            tally[curve["model"]] = tally.get(curve["model"], 0) + 1
        for curve in sorted(usable, key=lambda c: -(c["fit"] or 0)):
            scores = " ".join(f"{k} {v:+.2f}" for k, v in curve["scores"].items())
            print(
                f"       {curve['id']:<18} {curve['model']:<9} fit {curve['fit']:+.2f}  "
                f"({len(curve['samples'])} levels, {curve['patches']} patches)  {scores}"
            )
        print(f"       tally: {tally}")
        # The honest claim is only that the dependence is measurable and the
        # choice is data-driven, not that one shape always wins.
        assert any(c["fit"] is not None and c["fit"] > 0.3 for c in usable), (
            "no scene's grain was explained by any shape; the density model does not apply here"
        )

        # And that both halves engage in a real render. They apply to
        # different pictures: grain needs a photograph with measurable grain,
        # and defocus only has work to do where the photograph is softer than
        # the visitor -- which, for this library, is seldom. Every scene here
        # is sharper than an upscaled webcam frame, so the defocus half is
        # shown against a deliberately soft print instead of pretending
        # otherwise.
        render = page.evaluate(
            """async () => {
          const { SceneRenderer } = await import('/engine.js');
          const { makeCanvas } = await import('/canvas.js');
          const { optics } = await import('/optics.js');
          const load = (src) => new Promise((resolve, reject) => {
            const image = new Image();
            image.onload = () => resolve(image);
            image.onerror = reject;
            image.src = src;
          });
          const photograph = await load('/scene-bank/spacelab-crew.jpg');
          const soften = (image, radius) => {
            const canvas = makeCanvas(image.naturalWidth, image.naturalHeight);
            const ctx = canvas.getContext('2d');
            ctx.filter = 'blur(' + radius + 'px)';
            ctx.drawImage(image, 0, 0);
            ctx.filter = 'none';
            return canvas;
          };
          // Large and hard-edged, so it stays sharp once scaled down.
          const visitor = makeCanvas(600, 1200);
          const vctx = visitor.getContext('2d');
          vctx.fillStyle = 'rgb(210,180,150)';
          vctx.fillRect(60, 60, 480, 1080);
          vctx.fillStyle = 'rgb(40,40,50)';
          for (let i = 0; i < 26; i++) vctx.fillRect(60, 120 + 40 * i, 480, 16);
          visitor.foregroundBounds = { x: 60, y: 60, width: 480, height: 1080 };

          const measure = (scene) => {
            const output = makeCanvas();
            const engine = new SceneRenderer(output);
            engine.setScene(scene);
            const shot = (mode) => {
              optics.mode = mode;
              if (engine.printTexture) engine.printTexture.sample = null;
              engine.visitorFocus = null;
              engine.render(visitor, { look: 'natural', width: 0.3, x: 0.5, y: 0.6, compositing: 'srgb' });
              const ctx = output.getContext('2d', { willReadFrequently: true });
              return Array.from(ctx.getImageData(0, 0, output.width, output.height).data);
            };
            const simple = shot('simple');
            const full = shot('full');
            optics.mode = 'simple';
            let moved = 0, drift = 0;
            for (let i = 0; i < simple.length; i += 4) {
              const d = Math.abs(simple[i] - full[i]) + Math.abs(simple[i + 1] - full[i + 1]) +
                        Math.abs(simple[i + 2] - full[i + 2]);
              if (d) { moved++; drift += d; }
            }
            return {
              width: output.width, height: output.height, moved,
              drift: moved ? drift / (3 * moved) : 0,
              pixels: simple.length / 4,
              grain: engine.grain, defocus: engine.defocus,
              sceneFocus: engine.sceneFocus(null),
              visitorFocus: engine.visitorFocus?.sigma ?? null
            };
          };
          return { sharp: measure(photograph), soft: measure(soften(photograph, 3)) };
        }"""
        )
        sharp, soft = render["sharp"], render["soft"]

        assert sharp["grain"], f"no grain was applied on a scene that fitted a curve: {sharp}"
        assert sharp["moved"] > 0, "the forward model changed nothing in the render"
        share = 100 * sharp["moved"] / sharp["pixels"]
        assert share < 60, (
            f"the forward model changed {share:.0f}% of the frame; it should be local to the visitor"
        )
        print(
            f"PASS: grain -- the switch changed {sharp['moved']} pixels "
            f"({share:.1f}% of a {sharp['width']}x{sharp['height']} frame) by "
            f"{sharp['drift']:.1f}/255 per channel; applied as {sharp['grain']['model']} "
            f"(fit {sharp['grain']['fit']:+.2f}) over {sharp['grain']['grained']} pixels at "
            f"sigma {sharp['grain']['sigma']}."
        )
        # On the sharp print there is nothing to defocus, and saying so is the
        # correct behaviour rather than a gap.
        assert sharp["defocus"] is None, (
            f"defocus engaged on a photograph sharper than the visitor: {sharp}"
        )
        print(
            f"       and correctly declined to defocus it: the print's edges measure "
            f"{sharp['sceneFocus']:.2f} px against the visitor's {sharp['visitorFocus']:.2f}, "
            f"so there is nothing to blur."
        )

        assert soft["defocus"], f"no defocus on a print softer than the visitor: {soft}"
        assert soft["moved"] > 0, "the forward model changed nothing on the soft print"
        print(
            f"PASS: defocus -- on a print blurred to {soft['sceneFocus']:.2f} px against the "
            f"visitor's {soft['visitorFocus']:.2f}, it convolves with a disc of radius "
            f"{soft['defocus']['radius']:.2f} for the {soft['defocus']['sigma']:.2f} px of "
            f"Gaussian it replaces, changing {soft['moved']} pixels by "
            f"{soft['drift']:.1f}/255 per channel."
        )

        markup = page.evaluate(
            "fetch('/').then(r => r.text()).then(t => t.includes('id=\"forward-optics\"'))"
        )
        assert markup, "the studio has no forward-imaging switch"
        print("PASS: the studio exposes the switch.")
        browser.close()


if __name__ == "__main__":
    main()
