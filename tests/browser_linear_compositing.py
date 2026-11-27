"""Run with python tests/browser_linear_compositing.py after installing Playwright + Chromium.

Checks that the WebGL2 path blends as light and that it changes only what it
should. The arithmetic itself is covered without a GPU in
tests/test_linear_compositor.mjs; this verifies the shader agrees with it.
"""

from functools import partial
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


CHECK = r"""
async () => {
  const {SceneRenderer} = await import('/engine.js');
  const {LinearCompositor} = await import('/linear-compositor.js');
  const {makeCanvas} = await import('/canvas.js');
  if (!LinearCompositor.supported) throw Error('WebGL2 unavailable in this browser');
  const fill = (c, color, x=0, y=0, w=c.width, h=c.height) => {
    const ctx = c.getContext('2d'); ctx.fillStyle = color; ctx.fillRect(x,y,w,h);
  };
  const pixel = (c,x,y) => [...c.getContext('2d').getImageData(x,y,1,1).data];
  const near = (actual, expected, tol, step) => {
    if (Math.abs(actual-expected) > tol) throw Error(step+': expected '+expected+', got '+actual);
  };
  const equal = (a,b,step) => {
    if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(step+': '+a+' != '+b);
  };

  // A 10x10 visitor at width 0.5 on a 20x20 output maps one to one into the
  // middle, so nothing below depends on resampling.
  const scene = makeCanvas(20,20), visitor = makeCanvas(10,10), output = makeCanvas();
  fill(scene,'#000000');
  fill(visitor,'rgba(255,255,255,0.5)');
  const engine = new SceneRenderer(output);
  engine.setScene(scene);

  engine.render(visitor,{look:'untreated',width:0.5,compositing:'srgb'});
  equal(output.dataset.compositing,'srgb','baseline path reported');
  const srgbEdge = pixel(output,10,10)[0];
  near(srgbEdge, 128, 2, 'Canvas 2D averages the encoded values');

  engine.render(visitor,{look:'untreated',width:0.5,compositing:'linear'});
  equal(output.dataset.compositing,'linear','linear path reported');
  const linearEdge = pixel(output,10,10)[0];
  near(linearEdge, 188, 3, 'half coverage of white over black is half the light');
  if (linearEdge - srgbEdge < 50) throw Error('linear path did not brighten the edge');

  // Nothing the visitor does not cover may move.
  equal(pixel(output,1,1),[0,0,0,255],'outside the visitor');

  // A fully opaque visitor has no partly covered pixels, so both paths have
  // to agree. This is what makes the comparison about edges and not exposure.
  fill(visitor,'#ffcc00');
  engine.render(visitor,{look:'untreated',width:0.5,compositing:'srgb'});
  const opaqueSrgb = pixel(output,10,10);
  engine.render(visitor,{look:'untreated',width:0.5,compositing:'linear'});
  const opaqueLinear = pixel(output,10,10);
  for (let i=0;i<3;i++)
    near(opaqueLinear[i], opaqueSrgb[i], 2, 'opaque interior must match between paths');

  // Foreground restoration still puts original photograph pixels back on top.
  const mask = makeCanvas(20,20);
  fill(scene,'#111111'); fill(scene,'#ff0000',0,0,10,20);
  fill(mask,'black'); fill(mask,'white',0,0,10,20);
  engine.setScene(scene); engine.setForeground(mask);
  engine.render(visitor,{look:'untreated',width:0.5,compositing:'linear'});
  equal(pixel(output,7,8),[255,0,0,255],'restored original through the linear path');
  equal(pixel(output,12,8),[255,204,0,255],'visitor still visible beside it');
  equal(pixel(output,19,19),[17,17,17,255],'untouched scene through the linear path');

  // A replacement plate must reach the compositor too, and the cached upload
  // token must not serve the previous scene after setCleanPlate.
  const plate = makeCanvas(20,20);
  fill(plate,'#334455');
  engine.setCleanPlate(plate);
  engine.render(visitor,{mode:'replace',look:'untreated',width:0.5,compositing:'linear'});
  equal(pixel(output,19,19),[51,68,85,255],'clean plate through the linear path');

  // Switching scenes must invalidate the cached plate rather than reuse it.
  const second = makeCanvas(20,20);
  fill(second,'#00ff00');
  engine.setScene(second); engine.setForeground(null);
  engine.render(visitor,{look:'untreated',width:0.5,compositing:'linear'});
  equal(pixel(output,1,1),[0,255,0,255],'scene change invalidates the plate cache');

  return {srgbEdge, linearEdge, difference: linearEdge - srgbEdge};
}
"""


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    handler = partial(QuietHandler, directory=str(ROOT / "public"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    channel=os.environ.get("BROWSER_CHANNEL"),
                    args=["--enable-unsafe-swiftshader"],
                )
                page = browser.new_page()
                origin = f"http://127.0.0.1:{server.server_port}/"
                page.route("**/*", lambda route: route.continue_()
                           if route.request.url.startswith(origin) else route.abort())
                page.goto(origin + "vendor/")
                result = page.evaluate(CHECK)
                browser.close()
        finally:
            server.shutdown()
    print(f"Linear compositing checks passed. {result}")


if __name__ == "__main__":
    main()
