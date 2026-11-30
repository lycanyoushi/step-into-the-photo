// At a partly covered pixel the camera recorded one colour standing for two
// things: the visitor, and the room that was behind them. Composite that
// colour over a new photograph and the old room travels with it. That is the
// dark rim around hair and the pale halo along a softened outline.
//
// I = a F + (1 - a) B is three equations in six unknowns, so the shortfall has
// to be made up from somewhere. The assumption used here is that F and B each
// vary smoothly, coupled most strongly across a step in alpha, which is
// exactly where the pixel's own colour says least about either of them. The
// system is solved coarse to fine, so the body's colour can reach the tip of a
// strand in a few passes rather than in as many passes as the strand is long.
//
// Germer, Uelwer, Conrad and Harmeling, "Fast Multi-Level Foreground
// Estimation" (ICPR 2020); the same scheme as pymatting's
// estimate_foreground_ml, with a bilinear rather than nearest prolongation.

// A module setting, like matting.mode, so the switch reaches the next live
// frame rather than the next camera session.
export const unmixing = { mode: 'sample' };

const clamp01 = (value) => (value < 0 ? 0 : value > 1 ? 1 : value);

// Halving stops once the short side is inside smallSize, where a dozen cheap
// passes settle the long-range colour that the finer levels only sharpen.
function levelSizes(width, height, smallSize) {
  const sizes = [{ width, height }];
  while (Math.min(sizes[0].width, sizes[0].height) > smallSize) {
    sizes.unshift({
      width: Math.max(1, Math.ceil(sizes[0].width / 2)),
      height: Math.max(1, Math.ceil(sizes[0].height / 2))
    });
  }
  return sizes;
}

// Ten floats per pixel across the pyramid, so a live frame reuses them.
const workspace = { key: '', levels: null };

function pool(width, height, smallSize) {
  const key = width + 'x' + height + ':' + smallSize;
  if (workspace.key === key) return workspace.levels;
  workspace.levels = levelSizes(width, height, smallSize).map(({ width: w, height: h }) => ({
    width: w,
    height: h,
    image: new Float32Array(3 * w * h),
    alpha: new Float32Array(w * h),
    foreground: new Float32Array(3 * w * h),
    background: new Float32Array(3 * w * h),
    active: new Uint8Array(w * h),
    needed: new Uint8Array(w * h),
    scratch: new Uint8Array(w * h)
  }));
  workspace.key = key;
  return workspace.levels;
}

// Box mean of up to 2x2. An odd row or column clamps, which double-weights its
// own value rather than inventing one past the border.
function halve(source, sw, sh, target, tw, th, channels) {
  for (let y = 0; y < th; y++) {
    const y0 = Math.min(sh - 1, 2 * y),
      y1 = Math.min(sh - 1, 2 * y + 1);
    for (let x = 0; x < tw; x++) {
      const x0 = Math.min(sw - 1, 2 * x),
        x1 = Math.min(sw - 1, 2 * x + 1);
      const a = channels * (y0 * sw + x0),
        b = channels * (y0 * sw + x1),
        c = channels * (y1 * sw + x0),
        d = channels * (y1 * sw + x1);
      const o = channels * (y * tw + x);
      for (let k = 0; k < channels; k++) {
        target[o + k] = 0.25 * (source[a + k] + source[b + k] + source[c + k] + source[d + k]);
      }
    }
  }
}

// Bilinear, on half-pixel centres. The reference implementation repeats the
// nearest sample; interpolating costs one level's worth of arithmetic and
// hands the next level a starting guess without the coarse grid's staircase.
function grow(source, sw, sh, target, tw, th, channels) {
  const sx = sw / tw,
    sy = sh / th;
  for (let y = 0; y < th; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy),
      y1 = Math.min(sh - 1, y0 + 1),
      wy = fy - y0;
    for (let x = 0; x < tw; x++) {
      const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx),
        x1 = Math.min(sw - 1, x0 + 1),
        wx = fx - x0;
      const a = channels * (y0 * sw + x0),
        b = channels * (y0 * sw + x1),
        c = channels * (y1 * sw + x0),
        d = channels * (y1 * sw + x1);
      const o = channels * (y * tw + x);
      for (let k = 0; k < channels; k++) {
        const top = source[a + k] + wx * (source[b + k] - source[a + k]);
        const bottom = source[c + k] + wx * (source[d + k] - source[c + k]);
        target[o + k] = top + wy * (bottom - top);
      }
    }
  }
}

// The same prolongation, carrying only the pixels that will be read, and
// settling the rest in closed form as it goes. Interpolating two colour planes
// over every pixel of every level is what the full method actually spends its
// time on — far more than the solve — so this is where the restriction pays.
function prolongBand(coarse, level) {
  const { width: w, height: h, image, alpha, foreground, background, active, needed } = level;
  const { width: sw, height: sh, foreground: coarseF, background: coarseB } = coarse;
  const sx = sw / w,
    sy = sh / h;
  for (let y = 0; y < h; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy),
      y1 = Math.min(sh - 1, y0 + 1),
      wy = fy - y0;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x,
        p = 3 * i;
      if (!needed[i]) {
        // Nothing within reach will solve against this pixel. Whichever side
        // it belongs to is the colour that was seen, and the other side is
        // never read, so both can simply take it.
        foreground[p] = background[p] = image[p];
        foreground[p + 1] = background[p + 1] = image[p + 1];
        foreground[p + 2] = background[p + 2] = image[p + 2];
        continue;
      }
      const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx),
        x1 = Math.min(sw - 1, x0 + 1),
        wx = fx - x0;
      const a = 3 * (y0 * sw + x0),
        b = 3 * (y0 * sw + x1),
        c = 3 * (y1 * sw + x0),
        d = 3 * (y1 * sw + x1);
      for (let k = 0; k < 3; k++) {
        const topF = coarseF[a + k] + wx * (coarseF[b + k] - coarseF[a + k]);
        const bottomF = coarseF[c + k] + wx * (coarseF[d + k] - coarseF[c + k]);
        foreground[p + k] = topF + wy * (bottomF - topF);
        const topB = coarseB[a + k] + wx * (coarseB[b + k] - coarseB[a + k]);
        const bottomB = coarseB[c + k] + wx * (coarseB[d + k] - coarseB[c + k]);
        background[p + k] = topB + wy * (bottomB - topB);
      }
      if (!active[i]) {
        // In the ring, but settled: its own side is known exactly, and only
        // the other side needs the interpolated guess.
        const target = alpha[i] >= 0.5 ? foreground : background;
        target[p] = image[p];
        target[p + 1] = image[p + 1];
        target[p + 2] = image[p + 2];
      }
    }
  }
}

// Where the answer is not already known. A pixel whose coverage matches all
// four neighbours' is either solidly the visitor or solidly the room, and
// there the two by two system has a closed form: whichever side it belongs to
// is simply the colour that was seen. Only a step or a slope in coverage needs
// solving, so only that is swept.
//
// The flag test already catches a ring of certain pixels on each side of a
// step, so `reach` only widens an already sufficient set: measured at 0, 1, 2,
// 3 and 4 it changes no estimate to three decimals, and costs about 2.5 ms a
// frame per step. It stays as a setting because that is worth being able to
// re-check, not because the margin is load bearing. What is load bearing is
// `needed`, one ring wider still, since a swept pixel reads its neighbours.
function dilate(source, target, w, h) {
  for (let y = 0; y < h; y++) {
    const row = y * w,
      above = Math.max(0, y - 1) * w,
      below = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const left = row + (x > 0 ? x - 1 : 0),
        right = row + (x + 1 < w ? x + 1 : w - 1);
      target[i] =
        source[i] | source[left] | source[right] | source[above + x] | source[below + x];
    }
  }
}

function mark(level, reach) {
  const { width: w, height: h, alpha, active, needed, scratch } = level;
  for (let y = 0; y < h; y++) {
    const row = y * w,
      above = Math.max(0, y - 1) * w,
      below = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const i = row + x,
        a = alpha[i];
      const left = row + (x > 0 ? x - 1 : 0),
        right = row + (x + 1 < w ? x + 1 : w - 1);
      active[i] =
        (a > 0 && a < 1) ||
        alpha[left] !== a ||
        alpha[right] !== a ||
        alpha[above + x] !== a ||
        alpha[below + x] !== a
          ? 1
          : 0;
    }
  }
  let from = active,
    to = scratch;
  for (let pass = 0; pass < reach; pass++) {
    dilate(from, to, w, h);
    const swap = from;
    from = to;
    to = swap;
  }
  if (from !== active) active.set(from);
  // One ring wider than the swept set, because a swept pixel reads its four
  // neighbours and those have to hold a real estimate rather than a stale one.
  dilate(active, needed, w, h);
  let count = 0;
  for (let i = 0; i < w * h; i++) count += active[i];
  return count;
}

// One level's worth of Gauss-Seidel. Each pixel solves a two by two system for
// its own F and B given its four neighbours' current values; writing in place
// means the sweep carries information across the level instead of waiting for
// the next pass, which is what makes two passes enough once the coarse levels
// have supplied the long-range answer.
function relax(level, iterations, regularization, gradientWeight, restricted) {
  const { width: w, height: h, image, alpha, foreground, background, active } = level;
  const neighbour = new Int32Array(4);
  for (let pass = 0; pass < iterations; pass++) {
    for (let y = 0; y < h; y++) {
      const row = y * w,
        above = Math.max(0, y - 1) * w,
        below = Math.min(h - 1, y + 1) * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        if (restricted && !active[i]) continue;
        neighbour[0] = row + (x > 0 ? x - 1 : 0);
        neighbour[1] = row + (x + 1 < w ? x + 1 : w - 1);
        neighbour[2] = above + x;
        neighbour[3] = below + x;
        const a0 = alpha[i],
          a1 = 1 - a0;
        const a01 = a0 * a1;
        let a00 = a0 * a0,
          a11 = a1 * a1;
        const p = 3 * i;
        let fRed = a0 * image[p],
          fGreen = a0 * image[p + 1],
          fBlue = a0 * image[p + 2];
        let bRed = a1 * image[p],
          bGreen = a1 * image[p + 1],
          bBlue = a1 * image[p + 2];
        for (let k = 0; k < 4; k++) {
          const j = neighbour[k];
          const weight = regularization + gradientWeight * Math.abs(a0 - alpha[j]);
          a00 += weight;
          a11 += weight;
          const q = 3 * j;
          fRed += weight * foreground[q];
          fGreen += weight * foreground[q + 1];
          fBlue += weight * foreground[q + 2];
          bRed += weight * background[q];
          bGreen += weight * background[q + 1];
          bBlue += weight * background[q + 2];
        }
        // The determinant works out to S * (a0^2 + a1^2 + S), where S is the
        // summed neighbour weight and so never below four regularisers. The
        // system is therefore never singular, however certain the pixel is.
        const inverse = 1 / (a00 * a11 - a01 * a01);
        foreground[p] = clamp01((a11 * fRed - a01 * bRed) * inverse);
        foreground[p + 1] = clamp01((a11 * fGreen - a01 * bGreen) * inverse);
        foreground[p + 2] = clamp01((a11 * fBlue - a01 * bBlue) * inverse);
        background[p] = clamp01((a00 * bRed - a01 * fRed) * inverse);
        background[p + 1] = clamp01((a00 * bGreen - a01 * fGreen) * inverse);
        background[p + 2] = clamp01((a00 * bBlue - a01 * fBlue) * inverse);
      }
    }
  }
}

// Separate the two colours behind every pixel.
//
// pixels    RGBA bytes, or any stride with the colour first.
// alpha     coverage in 0..1 per pixel; taken from the pixels' own alpha when
//           omitted, which is how both callers use it.
// region    'band' sweeps only where coverage is not already settled, which is
//           what makes this affordable on a live frame. 'full' sweeps every
//           pixel at every level, as the reference implementation does, and is
//           kept for the comparison; the two agree to three decimals.
// out       { foreground, background } to copy the result into. Without it the
//           returned planes are views on the shared workspace and the next
//           call overwrites them, which has now caught out two measurements of
//           mine. Pass it whenever two estimates have to be alive at once.
export function estimateForeground({
  pixels,
  width,
  height,
  alpha = null,
  stride = 4,
  regularization = 1e-5,
  gradientWeight = 1,
  smallSize = 32,
  smallIterations = 10,
  bigIterations = 2,
  region = 'band',
  reach = 0,
  out = null
}) {
  const levels = pool(width, height, smallSize);
  const finest = levels[levels.length - 1];
  const count = width * height;
  for (let i = 0; i < count; i++) {
    const p = stride * i,
      q = 3 * i;
    finest.image[q] = pixels[p] / 255;
    finest.image[q + 1] = pixels[p + 1] / 255;
    finest.image[q + 2] = pixels[p + 2] / 255;
    finest.alpha[i] = alpha ? alpha[i] : pixels[p + 3] / 255;
  }
  for (let l = levels.length - 2; l >= 0; l--) {
    const fine = levels[l + 1],
      coarse = levels[l];
    halve(fine.image, fine.width, fine.height, coarse.image, coarse.width, coarse.height, 3);
    halve(fine.alpha, fine.width, fine.height, coarse.alpha, coarse.width, coarse.height, 1);
  }
  const restricted = region === 'band';
  let swept = 0;
  for (let l = 0; l < levels.length; l++) {
    const level = levels[l];
    swept = restricted ? mark(level, reach) : level.width * level.height;
    if (l === 0) {
      // Nothing is known about either colour yet, so both start at what was
      // seen. On the coarsest level that is also the settled answer.
      level.foreground.set(level.image);
      level.background.set(level.image);
    } else if (restricted) {
      prolongBand(levels[l - 1], level);
    } else {
      const coarse = levels[l - 1];
      grow(coarse.foreground, coarse.width, coarse.height, level.foreground, level.width, level.height, 3);
      grow(coarse.background, coarse.width, coarse.height, level.background, level.width, level.height, 3);
    }
    const small = Math.min(level.width, level.height) <= smallSize;
    relax(level, small ? smallIterations : bigIterations, regularization, gradientWeight, restricted);
  }
  if (out) {
    out.foreground.set(finest.foreground);
    out.background.set(finest.background);
  }
  return {
    foreground: out ? out.foreground : finest.foreground,
    background: out ? out.background : finest.background,
    levels: levels.length,
    swept
  };
}

// Replace a mixed pixel's colour with the visitor's own, in place.
//
// Only pixels that are actually a mixture are rewritten. An opaque pixel is
// already the visitor's colour and a transparent one's colour is never read,
// so leaving both exactly as they were keeps the comparison against the
// single-sample pull honest, and means this can run after any matte.
export function unmixEdge(image, options = {}) {
  const { width, height, data } = image;
  const { foreground, levels, swept } = estimateForeground({
    pixels: data,
    width,
    height,
    ...options
  });
  let unmixed = 0;
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    const coverage = data[p + 3];
    if (coverage === 0 || coverage === 255) continue;
    const q = 3 * i;
    data[p] = 255 * foreground[q];
    data[p + 1] = 255 * foreground[q + 1];
    data[p + 2] = 255 * foreground[q + 2];
    unmixed++;
  }
  return { unmixed, levels, swept };
}
