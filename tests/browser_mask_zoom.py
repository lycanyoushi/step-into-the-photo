"""Zooming the outline editor magnifies the view and nothing else.

The mask is drawn at the photograph's own resolution, so the thing that can
break when the canvas is displayed larger is where a click lands. These checks
paint a small brush dot at a measured point on screen and confirm it reaches
the photograph pixel underneath it, at fit and magnified four times.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright


PUBLIC = Path(__file__).resolve().parents[1] / "public"
SAMPLES = PUBLIC / "samples"

# Where the painted pixels sit on the editor's own canvas. The tint is
# rgb(183, 252, 82) at just under half opacity, which no pixel of a sepia
# print comes close to on both differences at once.
CENTROID = """(c) => {
  const w = c.width, h = c.height;
  const d = c.getContext('2d').getImageData(0, 0, w, h).data;
  let n = 0, sx = 0, sy = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (d[i + 1] - d[i] > 20 && d[i + 1] - d[i + 2] > 20) { n++; sx += x; sy += y; }
    }
  return n ? [sx / n, sy / n, n] : null;
}"""

SET_RANGE = "(el, v) => { el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); }"

SCROLL = """() => {
  const s = document.getElementById('mask-stage');
  return [s.scrollLeft, s.scrollTop];
}"""

BOXES = """() => {
  const c = document.getElementById('mask-canvas').getBoundingClientRect();
  const s = document.getElementById('mask-stage');
  const b = s.getBoundingClientRect();
  return {
    canvas: {left: c.left, top: c.top, width: c.width, height: c.height},
    stage: {left: b.left, top: b.top, width: b.width, height: b.height,
            scrollWidth: s.scrollWidth, scrollHeight: s.scrollHeight,
            clientWidth: s.clientWidth, clientHeight: s.clientHeight},
    pixels: [document.getElementById('mask-canvas').width,
             document.getElementById('mask-canvas').height]
  };
}"""


class QuietFiles(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def paint_probe(page, label):
    """Clear the outline, paint one dot at a visible point, report where it landed."""
    page.locator("#mask-clear").click()
    page.locator("#mask-tools [data-tool=paint]").click()
    page.locator("#brush").evaluate(SET_RANGE, "3")
    view = page.locator("#mask-canvas")
    assert view.evaluate(CENTROID) is None, f"{label}: the cleared outline is not empty"

    box = page.evaluate(BOXES)
    canvas, stage = box["canvas"], box["stage"]
    # The middle of whatever part of the picture is on screen right now, so the
    # point is reachable without the browser scrolling under the click.
    left = max(canvas["left"], stage["left"])
    right = min(canvas["left"] + canvas["width"], stage["left"] + stage["clientWidth"])
    top = max(canvas["top"], stage["top"])
    bottom = min(canvas["top"] + canvas["height"], stage["top"] + stage["clientHeight"])
    x, y = (left + right) / 2, (top + bottom) / 2
    # Where that is in the photograph, from the rendered box rather than from
    # any number the page computed for itself.
    want = (
        (x - canvas["left"]) * box["pixels"][0] / canvas["width"],
        (y - canvas["top"]) * box["pixels"][1] / canvas["height"],
    )
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.up()
    got = view.evaluate(CENTROID)
    assert got, f"{label}: the brush painted nothing"
    return want, got, canvas, stage


def run(browser, origin):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.route("**/api/status", lambda r: r.fulfill(json={"segmenter": "Fixture", "remover": "Fixture"}))
    page.route("**/api/segment", lambda r: r.fulfill(path=SAMPLES / "wilbur-mask.png", content_type="image/png"))
    page.goto(origin)
    page.wait_for_function("document.querySelector('#feedback').textContent.includes('Sample ready')")

    page.locator("#outline").click()
    zoom, out = page.locator("#mask-zoom"), page.locator("#mask-zoom-out")
    assert zoom.is_visible() and zoom.input_value() == "1", "the editor does not open at fit"
    assert out.text_content() == "Fit", f"the readout says {out.text_content()!r} at fit"

    # 1. At fit the picture is inside the viewport and nothing scrolls.
    want, got, canvas, stage = paint_probe(page, "fit")
    fit_width = canvas["width"]
    assert stage["scrollWidth"] <= stage["clientWidth"] + 1, "the picture overflows its viewport at fit"
    assert canvas["width"] <= stage["clientWidth"] + 1 and canvas["height"] <= stage["clientHeight"] + 1
    fit_miss = max(abs(got[0] - want[0]), abs(got[1] - want[1]))
    assert fit_miss < 3, f"at fit the dot landed {fit_miss:.2f} px from the click"

    # 2. Four times larger, and the viewport now scrolls to reach the rest.
    zoom.evaluate(SET_RANGE, "4")
    assert out.text_content() == "4×", f"the readout says {out.text_content()!r} at four times"
    want, got, canvas, stage = paint_probe(page, "4x")
    ratio = canvas["width"] / fit_width
    assert abs(ratio - 4) < 0.02, f"four times zoom rendered {ratio:.3f} times the fitted width"
    assert stage["scrollWidth"] > stage["clientWidth"], "the magnified picture cannot be scrolled"
    miss = max(abs(got[0] - want[0]), abs(got[1] - want[1]))
    assert miss < 3, f"magnified, the dot landed {miss:.2f} px from the click"

    # 2b. Magnified, the picture has to be movable, and the only button free to
    #     do it is the middle one — the left one is drawing.
    pan_note = page.locator("#mask-pan")
    assert pan_note.is_visible(), "magnified, nothing says the picture can be moved"
    before = page.evaluate(SCROLL)
    box = page.evaluate(BOXES)["stage"]
    page.mouse.move(box["left"] + box["clientWidth"] / 2, box["top"] + box["clientHeight"] / 2)
    page.mouse.down(button="middle")
    page.mouse.move(box["left"] + box["clientWidth"] / 2 - 120, box["top"] + box["clientHeight"] / 2 - 80)
    page.mouse.up(button="middle")
    after = page.evaluate(SCROLL)
    assert abs((after[0] - before[0]) - 120) < 2 and abs((after[1] - before[1]) - 80) < 2, (
        f"the middle drag moved the view by {after[0] - before[0]}, {after[1] - before[1]} "
        "rather than by the 120, 80 it was dragged"
    )
    # And it must not have painted anything while doing it.
    assert page.locator("#mask-canvas").evaluate(CENTROID)[2] == got[2], "the middle drag painted on the mask"

    # 3. Magnified past 1:1 the view stops smoothing, so pixels stay countable.
    pixelated = page.evaluate("() => document.getElementById('mask-canvas').classList.contains('pixelated')")
    assert pixelated, "the magnified view is still being smoothed"

    # 4. A small brush covers more of the screen, which is the point of all of
    #    this. The same radius in photo pixels, displayed four times larger.
    big = got[2]
    zoom.evaluate(SET_RANGE, "1")
    small_want, small_got, _, _ = paint_probe(page, "fit again")
    assert abs(small_got[2] - big) / big < 0.25, (
        f"the brush covered {small_got[2]} photo pixels at fit against {big} magnified; "
        "zoom is supposed to change the view, not the mask"
    )

    # 5. Fit puts it back.
    zoom.evaluate(SET_RANGE, "6")
    page.locator("#mask-zoom-reset").click()
    assert zoom.input_value() == "1" and out.text_content() == "Fit"
    back = page.evaluate(BOXES)["canvas"]["width"]
    assert abs(back - fit_width) < 1.5, f"Fit returned {back:.1f} px against {fit_width:.1f} px"

    page.locator("#mask-dialog form button").click()

    # 6. The same editor serves the active person, so the clipping tools and
    #    the zoom are there too once a still has been imported.
    page.locator("#person-file").set_input_files(SAMPLES / "traveler.png")
    page.wait_for_function("!document.querySelector('#source-select').disabled")
    page.locator("#source-select").click()
    assert page.locator("#mask-title").text_content() == "Choose a person from the source"
    for tool in ("tap", "exclude", "paint", "erase", "trace"):
        assert page.locator(f"#mask-tools [data-tool={tool}]").is_visible(), f"{tool} is missing"
    assert page.locator("#mask-zoom").is_visible(), "the active person editor has no zoom"
    person_fit = page.evaluate(BOXES)["canvas"]["width"]
    page.locator("#mask-zoom").evaluate(SET_RANGE, "3")
    person = page.evaluate(BOXES)
    person_ratio = person["canvas"]["width"] / person_fit
    assert abs(person_ratio - 3) < 0.02, f"the person zoomed {person_ratio:.3f} times instead of 3"
    # This cutout is taller than it is wide, so at fit it is the height that
    # fills the viewport and the height that overflows once it is magnified.
    assert (
        person["stage"]["scrollHeight"] > person["stage"]["clientHeight"]
        or person["stage"]["scrollWidth"] > person["stage"]["clientWidth"]
    ), "the magnified cutout cannot be scrolled in either direction"
    page.locator("#mask-dialog form button").click()

    page.close()
    print(
        f"Fit {fit_width:.0f} px wide, click landed {fit_miss:.2f} px out; "
        f"4x rendered {ratio:.3f} times that, click landed {miss:.2f} px out; "
        f"brush covered {big} photo pixels magnified and {small_got[2]} at fit. "
        "Browser checks passed."
    )


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietFiles, directory=str(PUBLIC))) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"), args=["--disable-gpu"])
                run(browser, f"http://127.0.0.1:{server.server_port}/")
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
