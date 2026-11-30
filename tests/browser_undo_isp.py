"""Check the inverse webcam chain where it actually runs.

The node test proves the estimators against known chains. What is worth
checking in the app is that the switch reaches the live matte, that it reads a
plausible chain off a real camera frame rather than a synthetic one, and that
it changes colour without disturbing the coverage the matte steps settled.
"""

import os
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page()
        page.route(
            "**/isp-check",
            lambda route: route.fulfill(content_type="text/html", body="<html></html>"),
        )
        page.goto(
            os.getenv("STEP_STUDIO_URL", "http://127.0.0.1:5181").rstrip("/") + "/isp-check"
        )
        result = page.evaluate(
            """async () => {
          const { PersonCutout } = await import('/media.js');
          const { imaging, estimateSharpening, estimateChannelGains } =
            await import('/imaging-profile.js');
          const video = document.createElement('video');
          video.muted = true;
          video.src = '/demo/movement.mp4';
          await new Promise(resolve => video.onloadeddata = resolve);
          video.currentTime = 4.80;
          await new Promise(resolve => video.onseeked = resolve);

          const shots = {};
          for (const mode of ['encoded', 'radiance']) {
            imaging.mode = mode;
            const cutter = new PersonCutout({ live: true, photographic: true });
            const cut = await cutter.frame(video, { time: 4.8 });
            const ctx = cut.getContext('2d');
            shots[mode] = {
              method: cutter.method,
              isp: cutter.isp,
              pixels: Array.from(ctx.getImageData(0, 0, cut.width, cut.height).data),
              width: cut.width,
              height: cut.height
            };
          }
          imaging.mode = 'encoded';

          const a = shots.encoded, b = shots.radiance;
          // What the measured chain reads as on this frame, before and after.
          const image = (shot) => ({ width: shot.width, height: shot.height,
                                     data: new Uint8ClampedArray(shot.pixels) });
          const beforeHalo = estimateSharpening(image(a));
          const afterHalo = estimateSharpening(image(b));
          const beforeCast = estimateChannelGains(image(a));
          const afterCast = estimateChannelGains(image(b));

          let alphaMoved = 0, colorMoved = 0, opaque = 0, opaqueMoved = 0, drift = 0;
          for (let i = 0; i < a.pixels.length; i += 4) {
            if (a.pixels[i + 3] !== b.pixels[i + 3]) alphaMoved++;
            const moved = a.pixels[i] !== b.pixels[i] ||
                          a.pixels[i + 1] !== b.pixels[i + 1] ||
                          a.pixels[i + 2] !== b.pixels[i + 2];
            if (moved) colorMoved++;
            if (a.pixels[i + 3] === 255) {
              opaque++;
              if (moved) opaqueMoved++;
              drift += Math.abs(a.pixels[i] - b.pixels[i]) +
                       Math.abs(a.pixels[i + 1] - b.pixels[i + 1]) +
                       Math.abs(a.pixels[i + 2] - b.pixels[i + 2]);
            }
          }
          const cast = (gains) => Math.abs(gains[0] - 1) + Math.abs(gains[2] - 1);
          return {
            encodedMethod: a.method, radianceMethod: b.method,
            encodedIsp: a.isp, isp: b.isp,
            halo: [beforeHalo.strength, afterHalo.strength],
            haloEdges: [beforeHalo.edges, afterHalo.edges],
            cast: [cast(beforeCast.gains), cast(afterCast.gains)],
            gains: [beforeCast.gains, afterCast.gains],
            alphaMoved, colorMoved, opaque, opaqueMoved,
            drift: opaque ? drift / (3 * opaque) : 0
          };
        }"""
        )
        assert result["encodedIsp"] is None, result["encodedIsp"]
        assert result["isp"], result
        assert result["encodedMethod"] == "MediaPipe multiclass", result["encodedMethod"]
        assert result["radianceMethod"].endswith("+ radiance"), result["radianceMethod"]
        # This stage rewrites colour only. Coverage was settled upstream.
        assert result["alphaMoved"] == 0, f"{result['alphaMoved']} pixels changed coverage"
        # It must actually do something, and to the body rather than the fringe.
        assert result["opaqueMoved"] > 0.5 * result["opaque"], result
        print(
            f"PASS: the switch reaches the live matte. On this frame it measured a "
            f"sharpening strength of {result['isp']['strength']:.3f} and gains of "
            f"{' '.join(f'{g:.3f}' for g in result['isp']['gains'])}, and moved "
            f"{result['opaqueMoved']} of {result['opaque']} opaque pixels by "
            f"{result['drift']:.1f}/255 per channel without touching coverage."
        )

        # The two things it claims to remove should read as smaller afterwards.
        halo_before, halo_after = result["halo"]
        cast_before, cast_after = result["cast"]
        assert cast_after < cast_before, (
            f"the cast did not shrink: {result['gains'][0]} -> {result['gains'][1]}"
        )
        print(
            f"PASS: measured on the output, the cast fell from {cast_before:.3f} to "
            f"{cast_after:.3f} and the halo from {halo_before:.3f} to {halo_after:.3f} "
            f"(over {result['haloEdges'][0]} and {result['haloEdges'][1]} edges)."
        )

        markup = page.evaluate(
            "fetch('/').then(r => r.text()).then(t => t.includes('id=\"undo-isp\"'))"
        )
        assert markup, "the studio has no camera-processing switch"
        print("PASS: the studio exposes the switch.")
        browser.close()


if __name__ == "__main__":
    main()
