// A webcam does not hand over radiance. It hands over a picture it has already
// finished: white balanced to its own guess at the room light, tone mapped,
// and sharpened, because a sharpened picture looks better on a video call.
// Dropping that into a photograph composites one camera's opinion on top of
// another's, and the sharpening in particular is why an inserted person can
// read as pasted even when the exposure matches -- a photograph has no haloes.
//
// So there are two imaging chains in play, and this module describes both. The
// webcam's is undone to get back to something proportional to scene radiance,
// neutral in colour; the photograph's is measured so the next step can put the
// visitor back through it instead.
//
// Only the webcam's chain is inverted here. Matching exposure and colour to
// the photograph is already PhotographicMatch's job and is left alone, so this
// runs as a preconditioning stage and can be judged on its own.

import { srgbToLinear, linearToSrgb } from './linear-compositor.js';

export const imaging = { mode: 'encoded' };

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

// Overshoot ratio to unsharp strength. Two in theory; this is what it measures
// as. The ceiling is below one because the inverse iteration below only
// converges for strengths under one, and a webcam does not sharpen that hard.
const OVERSHOOT_TO_STRENGTH = 2.74;

// sRGB decode for all 256 stored values, since every path here needs it.
const DECODE = new Float32Array(256);
for (let i = 0; i < 256; i++) DECODE[i] = srgbToLinear(i / 255);

// Three box passes approximate a Gaussian closely enough for an unsharp mask,
// and unlike a true Gaussian they cost the same at any radius.
function boxPass(source, target, width, height, radius, horizontal) {
  const span = 2 * radius + 1;
  const outer = horizontal ? height : width;
  const inner = horizontal ? width : height;
  const stride = horizontal ? 1 : width;
  for (let line = 0; line < outer; line++) {
    const base = horizontal ? line * width : line;
    let total = 0;
    for (let k = -radius; k <= radius; k++) {
      total += source[base + clamp(k, 0, inner - 1) * stride];
    }
    for (let i = 0; i < inner; i++) {
      target[base + i * stride] = total / span;
      const leaving = clamp(i - radius, 0, inner - 1);
      const arriving = clamp(i + radius + 1, 0, inner - 1);
      total += source[base + arriving * stride] - source[base + leaving * stride];
    }
  }
}

export function blurPlane(plane, width, height, radius, scratch, out) {
  const target = out || new Float32Array(plane.length);
  const temp = scratch || new Float32Array(plane.length);
  let from = plane;
  for (let pass = 0; pass < 3; pass++) {
    boxPass(from, temp, width, height, radius, true);
    boxPass(temp, target, width, height, radius, false);
    from = target;
  }
  return target;
}

// How much sharpening was applied, read off the overshoot it leaves behind.
//
// An unsharp mask sends I to I + k(I - G*I). At a step of height h the
// correction peaks at about h/2 right at the edge, so the bright side should
// overshoot its own plateau by about k/2 of the step, making k twice the
// overshoot ratio. Measured against known strengths that reads about 27% low,
// consistently across k, because the peak is sampled at a pixel rather than at
// the continuous maximum and the plateau it is measured against has been
// lifted by the same mask. So the constant is calibrated, not derived, and the
// test holds it to the strengths it was calibrated on.
//
// It assumes a one-pixel radius. A webcam that sharpened more broadly will
// read as a stronger narrow mask, which removes the overshoot it can see and
// leaves the rest.
//
// Only strong, isolated, axis-aligned steps are counted. Texture has
// overshoot of its own that means nothing, and a photograph of a photograph
// has haloes that were there before the webcam saw them.
export function estimateSharpening(image, { minimum = 0.08, alpha = 8 } = {}) {
  const { width, height, data } = image;
  const ratios = [];
  const value = (x, y) => DECODE[data[4 * (y * width + x) + 1]];
  const covered = (x, y) => data[4 * (y * width + x) + 3] >= alpha;
  for (let y = 4; y < height - 4; y++) {
    for (let x = 4; x < width - 4; x++) {
      for (const horizontal of [true, false]) {
        const at = (k) => (horizontal ? value(x + k, y) : value(x, y + k));
        const inside = (k) => (horizontal ? covered(x + k, y) : covered(x, y + k));
        if (!inside(-4) || !inside(4)) continue;
        const low = at(-1);
        const high = at(0);
        const step = high - low;
        if (step < minimum) continue;
        // The plateau has to be flat, or this is texture and not a step.
        const plateau = (at(3) + at(4)) / 2;
        const shoulder = (at(-3) + at(-4)) / 2;
        if (Math.abs(at(3) - at(4)) > 0.08 * step) continue;
        if (Math.abs(at(-3) - at(-4)) > 0.08 * step) continue;
        if (plateau <= shoulder) continue;
        const peak = Math.max(at(0), at(1));
        const overshoot = (peak - plateau) / (plateau - shoulder);
        if (overshoot > -0.05 && overshoot < 1.2) ratios.push(overshoot);
      }
    }
  }
  if (ratios.length < 24) return { strength: 0, edges: ratios.length };
  ratios.sort((a, b) => a - b);
  const median = ratios[ratios.length >> 1];
  return { strength: clamp(OVERSHOOT_TO_STRENGTH * median, 0, 0.95), edges: ratios.length };
}

// Undo it. I_s = I + k(I - G*I) rearranges to I = I_s + k(G*I - I), which is a
// fixed point: start from the sharpened picture and re-apply the correction
// backwards a few times. It converges because (I - G*I) is small wherever the
// picture is smooth, which is most of it.
// Six passes rather than three: at a strength of 0.6 three leaves a sixth of
// the sharpening in place and six leaves a twenty-fifth, for one more blur
// each. The iteration converges only while the strength is under one, which is
// why the estimate above is capped there.
export function removeSharpening(planes, width, height, strength, radius = 1, iterations = 6) {
  if (strength <= 0.01) return planes;
  const n = width * height;
  const blurred = new Float32Array(n);
  const scratch = new Float32Array(n);
  for (const plane of planes) {
    const sharpened = Float32Array.from(plane);
    for (let pass = 0; pass < iterations; pass++) {
      blurPlane(plane, width, height, radius, scratch, blurred);
      for (let i = 0; i < n; i++) {
        plane[i] = sharpened[i] + strength * (blurred[i] - plane[i]);
      }
    }
  }
  return planes;
}

// The gain the webcam applied to each channel when it guessed the room light.
//
// Grey world assumes the average of a scene is neutral, which a face filling
// the frame breaks badly. The Minkowski estimator of Finlayson and Trezzi
// weights bright pixels more as p grows, and at p = 6 it sits between grey
// world and the white patch, which is what their paper found works on real
// pictures. Normalised on green, so only the cast is removed and not the
// exposure -- exposure is PhotographicMatch's business.
export function estimateChannelGains(image, { power = 6, alpha = 250, limit = 0.995 } = {}) {
  const { data } = image;
  const totals = [0, 0, 0];
  let count = 0;
  for (let p = 0; p < data.length; p += 4) {
    if (data[p + 3] < alpha) continue;
    const r = DECODE[data[p]],
      g = DECODE[data[p + 1]],
      b = DECODE[data[p + 2]];
    // A clipped pixel has lost the ratio that is being measured.
    if (r >= limit || g >= limit || b >= limit) continue;
    totals[0] += r ** power;
    totals[1] += g ** power;
    totals[2] += b ** power;
    count++;
  }
  if (count < 64) return { gains: [1, 1, 1], pixels: count };
  const means = totals.map((total) => (total / count) ** (1 / power));
  if (!(means[1] > 1e-6)) return { gains: [1, 1, 1], pixels: count };
  return {
    gains: means.map((mean) => clamp(mean / means[1], 0.25, 4)),
    pixels: count
  };
}

// What the webcam did, measured from the visitor's own pixels and smoothed,
// because a single frame of a moving person is a noisy thing to measure.
export class WebcamProfile {
  constructor({ memory = 0.72, interval = 900 } = {}) {
    this.memory = memory;
    this.interval = interval;
    this.gains = null;
    this.strength = null;
    this.at = -Infinity;
    this.measurements = 0;
  }

  reset() {
    this.gains = null;
    this.strength = null;
    this.at = -Infinity;
    this.measurements = 0;
  }

  // `now` is passed in rather than read, so a test can drive the smoothing.
  measure(image, now = performance.now()) {
    if (this.gains && now - this.at < this.interval) return this;
    const { gains } = estimateChannelGains(image);
    const { strength } = estimateSharpening(image);
    const keep = this.gains ? this.memory : 0;
    this.gains = this.gains
      ? this.gains.map((old, k) => old * keep + gains[k] * (1 - keep))
      : gains;
    this.strength = this.strength == null ? strength : this.strength * keep + strength * (1 - keep);
    this.at = now;
    this.measurements++;
    return this;
  }

  // Undo the chain, in place, in linear light: unsharpen first, because the
  // sharpening was applied last, then divide out the cast.
  //
  // Colour is rewritten and coverage is not, so this composes with the matte
  // work ahead of it rather than competing with it.
  apply(image) {
    const { width, height, data } = image;
    const n = width * height;
    const planes = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    for (let i = 0; i < n; i++) {
      const p = 4 * i;
      planes[0][i] = DECODE[data[p]];
      planes[1][i] = DECODE[data[p + 1]];
      planes[2][i] = DECODE[data[p + 2]];
    }
    const strength = this.strength || 0;
    removeSharpening(planes, width, height, strength);
    const gains = this.gains || [1, 1, 1];
    for (let k = 0; k < 3; k++) {
      const gain = 1 / gains[k];
      if (gain === 1) continue;
      const plane = planes[k];
      for (let i = 0; i < n; i++) plane[i] *= gain;
    }
    for (let i = 0; i < n; i++) {
      const p = 4 * i;
      data[p] = 255 * linearToSrgb(clamp(planes[0][i], 0, 1));
      data[p + 1] = 255 * linearToSrgb(clamp(planes[1][i], 0, 1));
      data[p + 2] = 255 * linearToSrgb(clamp(planes[2][i], 0, 1));
    }
    return { gains, strength, unsharpened: strength > 0.01 };
  }
}

// The other chain: what the photograph does to anything inside it. Measured
// once per scene and read by the forward model, which puts the visitor through
// it. Nothing here corrects anything; it is a description.
export class PhotoProfile {
  constructor(image, { frame = null } = {}) {
    const { width, height, data } = image;
    this.width = width;
    this.height = height;
    const [left, top, right, bottom] = frame || [0, 0, 1, 1];
    const x0 = Math.floor(left * width),
      x1 = Math.ceil(right * width);
    const y0 = Math.floor(top * height),
      y1 = Math.ceil(bottom * height);
    const values = [];
    const totals = [0, 0, 0];
    let count = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const p = 4 * (y * width + x);
        const r = DECODE[data[p]],
          g = DECODE[data[p + 1]],
          b = DECODE[data[p + 2]];
        totals[0] += r;
        totals[1] += g;
        totals[2] += b;
        values.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
        count++;
      }
    }
    values.sort((a, b) => a - b);
    const at = (fraction) => values[clamp(Math.round(fraction * (values.length - 1)), 0, values.length - 1)];
    // Black and white points in radiance, from percentiles rather than the
    // extremes, so one specular highlight or one dust speck cannot set them.
    this.black = at(0.005);
    this.white = at(0.995);
    this.median = at(0.5);
    this.pixels = count;
    // The photograph's own cast, on the same footing as the webcam's.
    this.gains = count ? totals.map((total) => total / (totals[1] || 1)) : [1, 1, 1];
    // Where the median sits between the two endpoints says how the
    // photograph's tone curve is shaped: 0.5 is linear, lower is a print that
    // holds its shadows down, higher is a flat or faded one.
    const span = this.white - this.black;
    this.pivot = span > 1e-6 ? clamp((this.median - this.black) / span, 0.02, 0.98) : 0.5;
    // Exponent of the power law through that pivot, which is the simplest
    // curve that can be inverted in closed form.
    this.gamma = Math.log(this.pivot) / Math.log(0.5);
  }

  // Scene radiance in 0..1 to the photograph's own stored values, and back.
  render(radiance) {
    const t = clamp(radiance, 0, 1) ** this.gamma;
    return this.black + t * (this.white - this.black);
  }

  invert(value) {
    const span = this.white - this.black;
    if (span <= 1e-6) return 0;
    return clamp((value - this.black) / span, 0, 1) ** (1 / this.gamma);
  }
}
