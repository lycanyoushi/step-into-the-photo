// Having undone the webcam's imaging, put the visitor through the
// photograph's. Two parts of that chain are worth modelling rather than
// approximating, because both leave a signature a viewer reads instantly.
//
// Defocus. A lens out of focus does not blur with a Gaussian; it convolves
// with the shape of its aperture, which is close enough to a disc. The two are
// not interchangeable: a Gaussian of the same width leaves a soft shoulder on
// every edge, where a disc holds contrast almost to the edge of the circle of
// confusion and then stops. That hard stop is what reads as a photographic
// out-of-focus rather than a blurred one.
//
// Grain. Film grain is not additive noise of one amplitude. It is a count of
// developed crystals, so its variance depends on how exposed the emulsion was
// at that point -- strong in the midtones, vanishing where the negative is
// clear and where it is saturated. Modelling grain as a Boolean model of
// grains (Newson, Delon and Galerne, "Stochastic Film Grain Modeling") makes
// the local indicator Bernoulli with probability u, so its standard deviation
// goes as the square root of u(1-u). The project already assumed a density
// dependence -- a triangle with a floor, divided out inside patchStats -- so
// what this changes is an assumed shape for a measured one.

import { srgbToLinear, linearToSrgb } from './linear-compositor.js';

export const optics = { mode: 'simple' };

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

const DECODE = new Float32Array(256);
for (let i = 0; i < 256; i++) DECODE[i] = srgbToLinear(i / 255);

// Rows of a disc of this radius, as half-widths in pixels. A row the circle
// misses entirely is -1 rather than 0, so it contributes nothing instead of
// contributing one pixel.
export function discRows(radius) {
  const reach = Math.ceil(radius);
  const half = new Int32Array(2 * reach + 1).fill(-1);
  let area = 0;
  for (let dy = -reach; dy <= reach; dy++) {
    const span = radius * radius - dy * dy;
    if (span < 0) continue;
    const width = Math.floor(Math.sqrt(span));
    half[dy + reach] = width;
    area += 2 * width + 1;
  }
  return { half, reach, area };
}

// A disc of radius R has variance R^2/4 about each axis, so the Gaussian of
// equal width has sigma = R/2. This is how an existing sigma is honoured.
export const discRadiusForSigma = (sigma) => 2 * sigma;

// Convolve an RGBA region with a disc, in place.
//
// Premultiplied, because blurring colour without its coverage drags the
// colour of transparent pixels into the result; and in linear light by
// default, because defocus is a sum of light and not of stored values.
export function discDefocus(image, radius, { linear = true } = {}) {
  const { width, height, data } = image;
  if (!(radius > 0.5) || width < 2 || height < 2) return { radius: 0, area: 0 };
  const { half, reach, area } = discRows(radius);
  const n = width * height;
  const row = width + 1;
  // Four prefix-summed planes: one per premultiplied channel plus coverage.
  const prefix = [
    new Float32Array(row * height),
    new Float32Array(row * height),
    new Float32Array(row * height),
    new Float32Array(row * height)
  ];
  for (let y = 0; y < height; y++) {
    const base = y * row;
    let r = 0,
      g = 0,
      b = 0,
      a = 0;
    for (let x = 0; x < width; x++) {
      const p = 4 * (y * width + x);
      const coverage = data[p + 3] / 255;
      const red = linear ? DECODE[data[p]] : data[p] / 255;
      const green = linear ? DECODE[data[p + 1]] : data[p + 1] / 255;
      const blue = linear ? DECODE[data[p + 2]] : data[p + 2] / 255;
      r += coverage * red;
      g += coverage * green;
      b += coverage * blue;
      a += coverage;
      prefix[0][base + x + 1] = r;
      prefix[1][base + x + 1] = g;
      prefix[2][base + x + 1] = b;
      prefix[3][base + x + 1] = a;
    }
  }
  const out = new Float32Array(4 * n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0,
        g = 0,
        b = 0,
        a = 0;
      for (let dy = -reach; dy <= reach; dy++) {
        const span = half[dy + reach];
        if (span < 0) continue;
        const base = clamp(y + dy, 0, height - 1) * row;
        // The disc is clipped at the border rather than wrapped or mirrored,
        // and the area it actually covered is divided out below, so an edge
        // pixel is an average of what is really there.
        const left = clamp(x - span, 0, width - 1);
        const right = clamp(x + span, 0, width - 1);
        r += prefix[0][base + right + 1] - prefix[0][base + left];
        g += prefix[1][base + right + 1] - prefix[1][base + left];
        b += prefix[2][base + right + 1] - prefix[2][base + left];
        a += prefix[3][base + right + 1] - prefix[3][base + left];
      }
      const p = 4 * (y * width + x);
      out[p] = r / area;
      out[p + 1] = g / area;
      out[p + 2] = b / area;
      out[p + 3] = a / area;
    }
  }
  for (let i = 0; i < n; i++) {
    const p = 4 * i;
    const coverage = out[p + 3];
    data[p + 3] = 255 * clamp(coverage, 0, 1);
    if (coverage <= 1e-6) {
      data[p] = data[p + 1] = data[p + 2] = 0;
      continue;
    }
    for (let k = 0; k < 3; k++) {
      const value = clamp(out[p + k] / coverage, 0, 1);
      data[p + k] = 255 * (linear ? linearToSrgb(value) : value);
    }
  }
  return { radius, area };
}

// Grain standard deviation against local exposure, as a Boolean model gives
// it: Bernoulli at probability u, so sqrt(u(1-u)), normalised to one at the
// midpoint so a measured midtone amplitude can be handed straight in.
export function booleanGrainSigma(u) {
  const value = clamp(u, 0, 1);
  return 2 * Math.sqrt(value * (1 - value));
}

// The shape the project assumed before: a triangle with a floor, which is what
// patchStats divides out. Kept so the two can be compared on real pictures.
export function triangleGrainSigma(u) {
  return Math.max(0.36, Math.min(u, 1 - u) / 0.5);
}

// What the photograph's grain actually does with density.
//
// Patches come from PrintTexture's own measurement, each with a mean level and
// a high-frequency amplitude. Binning them by level and taking a median per
// bin gives the curve without assuming its shape; comparing that against the
// two models above says which, if either, the picture follows.
export function fitGrainDensity(patches, { bins = 6, minimum = 3 } = {}) {
  const buckets = Array.from({ length: bins }, () => []);
  for (const patch of patches) {
    if (!(patch.raw > 0) || !(patch.mean >= 0)) continue;
    const u = clamp(patch.mean / 255, 0, 0.999);
    buckets[Math.min(bins - 1, Math.floor(u * bins))].push({ u, raw: patch.raw });
  }
  const samples = [];
  for (const bucket of buckets) {
    if (bucket.length < minimum) continue;
    bucket.sort((a, b) => a.raw - b.raw);
    samples.push({
      u: bucket.reduce((sum, entry) => sum + entry.u, 0) / bucket.length,
      sigma: bucket[bucket.length >> 1].raw,
      count: bucket.length
    });
  }
  if (samples.length < 3) return { samples, shape: null, model: 'none' };
  // Scale each candidate shape to the measurement by least squares through the
  // origin, then keep whichever leaves the least behind.
  //
  // Selection is on the residual rather than on R squared, because a
  // photograph whose grain does not vary with density has no variation for R
  // squared to be a fraction of -- the flat case is exactly the one that
  // measure would be undefined on, and it is a real answer, not a tie.
  const mean = samples.reduce((sum, entry) => sum + entry.sigma, 0) / samples.length;
  const total = samples.reduce((sum, entry) => sum + (entry.sigma - mean) ** 2, 0);
  const score = (shape) => {
    let sxy = 0,
      sxx = 0;
    for (const sample of samples) {
      const predicted = shape(sample.u);
      sxy += predicted * sample.sigma;
      sxx += predicted * predicted;
    }
    const gain = sxx > 0 ? sxy / sxx : 0;
    let residual = 0;
    for (const sample of samples) residual += (sample.sigma - gain * shape(sample.u)) ** 2;
    return { gain, residual, fit: total > 1e-12 ? 1 - residual / total : 1 };
  };
  const candidates = [
    { model: 'boolean', shape: booleanGrainSigma, ...score(booleanGrainSigma) },
    { model: 'triangle', shape: triangleGrainSigma, ...score(triangleGrainSigma) },
    { model: 'flat', shape: () => 1, ...score(() => 1) }
  ];
  const best = candidates.reduce((a, b) => (b.residual < a.residual ? b : a));
  return {
    samples,
    ...best,
    scores: Object.fromEntries(candidates.map((entry) => [entry.model, entry.fit]))
  };
}

// A correlated unit-variance field, fixed in photograph coordinates so the
// grain does not crawl when the visitor moves. The same separable
// autoregressive filter PrintTexture uses, kept identical on purpose: the only
// thing under test here is how its amplitude varies with density.
export function grainField(width, height, correlation, seed = 11473) {
  const white = new Float32Array(width * height);
  let state = seed >>> 0 || 1;
  const random = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  };
  for (let i = 0; i < white.length; i += 2) {
    const magnitude = Math.sqrt(-2 * Math.log(random()));
    const angle = 2 * Math.PI * random();
    white[i] = magnitude * Math.cos(angle);
    if (i + 1 < white.length) white[i + 1] = magnitude * Math.sin(angle);
  }
  const c = clamp(correlation, 0, 0.65);
  const a = c / (1 + Math.sqrt(1 - 2 * c * c));
  const norm = 1 + 2 * a * a;
  const at = (x, y) =>
    white[clamp(y, 0, height - 1) * width + clamp(x, 0, width - 1)];
  const field = new Float32Array(width * height);
  for (let y = 0, p = 0; y < height; y++) {
    for (let x = 0; x < width; x++, p++) {
      const axis = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1);
      const corners =
        at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1);
      field[p] = (at(x, y) + a * axis + a * a * corners) / norm;
    }
  }
  return field;
}

// Add grain whose amplitude follows the local exposure, in linear light,
// inside the visitor's own coverage.
//
// `sigma` is the midtone amplitude in stored levels, which is what
// PrintTexture measures, and `shape` is how it varies with density. Only
// covered pixels are touched, and coverage is never written, so this composes
// with everything before it.
export function applyGrain(image, { sigma, correlation = 0, shape = booleanGrainSigma, seed = 11473, alpha = 8 }) {
  const { width, height, data } = image;
  if (!(sigma > 0)) return { grained: 0, sigma: 0 };
  const field = grainField(width, height, correlation, seed);
  // A level of grain measured in stored values has to become an amount of
  // light, and how much light one level is worth depends on where it sits on
  // the curve. The local slope converts it.
  const step = 1 / 255;
  let grained = 0;
  for (let i = 0; i < width * height; i++) {
    const p = 4 * i;
    if (data[p + 3] < alpha) continue;
    const luma = (0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2]) / 255;
    const amplitude = sigma * shape(luma);
    if (!(amplitude > 0)) continue;
    const slope = Math.max(1e-4, srgbToLinear(Math.min(1, luma + step)) - srgbToLinear(Math.max(0, luma - step))) / 2;
    const offset = field[i] * amplitude * slope;
    for (let k = 0; k < 3; k++) {
      const light = DECODE[data[p + k]] + offset;
      data[p + k] = 255 * linearToSrgb(clamp(light, 0, 1));
    }
    grained++;
  }
  return { grained, sigma };
}
