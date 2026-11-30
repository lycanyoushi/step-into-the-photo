// Two pieces of geometry, both of which the project currently settles with a
// clamp where it could use what is actually known.
//
// How tall to draw the visitor. A face is about the same size on everyone, so
// the ratio of face height to standing height converts one into the other. The
// existing code measures that ratio off the cutout and then clamps it into a
// narrow band, which throws away two different things at once: how reliable
// the measurement was, and how much the ratio really varies between people. A
// precision-weighted estimate keeps both, so a confident measurement is
// trusted and a poor one falls back on the population rather than on the edge
// of a clamp.
//
// Who covers whom. The occlusion mask is a hard threshold on depth, and the
// comment where it is built is right about why: widen the threshold in depth
// and a flat surface inside a gradual ramp half-covers the visitor everywhere,
// turning them into a ghost. But the softness that is wanted is not in depth,
// it is in space -- a pixel or two across a silhouette's edge and nothing on a
// flat wall. Dividing the depth margin by the local depth gradient gives
// exactly that: the transition spans a fixed number of pixels wherever the
// depth is changing, and collapses to a hard step wherever it is not.

export const geometry = { mode: 'simple' };

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

// Proportions of a standing adult in units of their own height. The face
// figure is brow to chin as the detector boxes it, matching FACE in
// placement-plan.js, and the spread is the population standard deviation of
// that ratio among adults -- about 6% of it. Children carry proportionally
// larger heads, which is a known bias of this prior rather than a hidden one:
// a child measured confidently is still believed, because the measurement
// outweighs the prior once it is precise.
export const HEAD = Object.freeze({ faceFraction: 0.1, spread: 0.006 });

// How well the face fraction is known from one cutout.
//
// Two measurements go into it and each contributes its own relative error: the
// detector's face box, good to something like a pixel and a half, and the
// silhouette's height, good to a couple of pixels once the matte has settled.
// Both are relative, so a small cutout is known far less precisely than a
// large one, which is the thing a clamp cannot express.
export function faceFractionUncertainty({ measured, facePixels, bodyPixels }) {
  if (!(measured > 0) || !(facePixels > 0) || !(bodyPixels > 0)) return Infinity;
  const face = 1.5 / facePixels;
  const body = 2 / bodyPixels;
  return measured * Math.sqrt(face * face + body * body);
}

// Combine the measurement with the population, each weighted by its precision.
//
// This is the usual conjugate update for two Gaussians: the posterior mean is
// the precision-weighted average and the posterior precision is the sum. With
// no usable measurement it returns the prior, which is the right answer and
// not a failure.
export function faceFractionPosterior({
  measured = null,
  facePixels = 0,
  bodyPixels = 0,
  prior = HEAD.faceFraction,
  priorSpread = HEAD.spread,
  cropped = false,
  upright = true
} = {}) {
  // A cropped or reclining figure has no standing height to be a fraction of,
  // so the ratio is not what this prior is about and the measurement stands
  // alone -- there is nothing to combine it with.
  if (cropped || !upright) {
    return { value: measured, sd: Infinity, weight: 1, source: 'measurement' };
  }
  const sd = faceFractionUncertainty({ measured, facePixels, bodyPixels });
  if (!Number.isFinite(sd) || !(measured > 0)) {
    return { value: prior, sd: priorSpread, weight: 0, source: 'prior' };
  }
  const measurementPrecision = 1 / (sd * sd);
  const priorPrecision = 1 / (priorSpread * priorSpread);
  const total = measurementPrecision + priorPrecision;
  return {
    value: (measured * measurementPrecision + prior * priorPrecision) / total,
    sd: Math.sqrt(1 / total),
    weight: measurementPrecision / total,
    source: 'posterior'
  };
}

// The occlusion mask, soft across a silhouette and hard across a flat surface.
//
// `margin` is how much nearer than the visitor a pixel has to be to cover
// them, in the same 8-bit levels the planner uses, so the half-covered contour
// sits exactly where the hard threshold put it and a visitor planned as
// visible is still drawn visible.
//
// `feather` is in pixels. Dividing the depth margin by the local depth
// gradient converts it: where depth changes by g levels per pixel, a depth
// window of g*feather spans feather pixels of space, whatever g is. Where g is
// zero the window closes and the step is hard again.
export function occlusionRamp(depth, width, height, level, { margin = 8, feather = 1.5, out = null } = {}) {
  const alpha = out || new Uint8ClampedArray(width * height);
  const threshold = level + margin;
  let softened = 0;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const above = Math.max(0, y - 1) * width;
    const below = Math.min(height - 1, y + 1) * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const left = row + (x > 0 ? x - 1 : 0);
      const right = row + (x + 1 < width ? x + 1 : width - 1);
      // Central differences, halved because they span two pixels.
      const gx = (depth[right] - depth[left]) / 2;
      const gy = (depth[below + x] - depth[above + x]) / 2;
      const gradient = Math.sqrt(gx * gx + gy * gy);
      const span = gradient * feather;
      const difference = depth[i] - threshold;
      if (!(span > 1e-6)) {
        alpha[i] = difference >= 0 ? 255 : 0;
        continue;
      }
      const t = clamp(0.5 + difference / span, 0, 1);
      if (t > 0 && t < 1) softened++;
      alpha[i] = 255 * t * t * (3 - 2 * t);
    }
  }
  alpha.softened = softened;
  return alpha;
}

// The hard mask the project ships, written the same way so the two can be
// compared on the same footing.
export function hardRamp(depth, width, height, level, { margin = 8, out = null } = {}) {
  const alpha = out || new Uint8ClampedArray(width * height);
  const threshold = level + margin;
  for (let i = 0; i < width * height; i++) alpha[i] = depth[i] - threshold >= 0 ? 255 : 0;
  return alpha;
}
