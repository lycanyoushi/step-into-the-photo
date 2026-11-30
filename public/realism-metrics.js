// Whether an insertion reads as part of the photograph, measured cue by cue.
//
// The plan called for RealismCNN (Zhu, Krahenbuhl, Shechtman and Efros, ICCV
// 2015), which scores a composite with a fine-tuned VGG-16. Its weights are
// still published, but it runs on BVLC Caffe through its MATLAB bindings, and
// neither is maintained -- a dependency this project cannot carry, and one
// that would have to be ported before it said anything.
//
// The substitute is deliberately not a single opaque score. Each measure here
// stands for one cue a viewer actually reads, and each is the cue one of the
// switches claims to fix, so an ablation says which change moved which cue
// rather than only that something got better. Every measure is a distance from
// the photograph's own value, so zero is "indistinguishable on this cue" and
// the direction is always: lower is better.
//
// What this is not: a model of human judgement. It cannot say a composite
// looks right, only that these particular cues agree. A composite could score
// well on all of them and still be obviously wrong for a reason none of them
// looks at -- a shadow falling the wrong way, a person standing in a wall.

import { srgbToLinear } from './linear-compositor.js';

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

const DECODE = new Float32Array(256);
for (let i = 0; i < 256; i++) DECODE[i] = srgbToLinear(i / 255);

const luminance = (data, p) =>
  0.2126 * DECODE[data[p]] + 0.7152 * DECODE[data[p + 1]] + 0.0722 * DECODE[data[p + 2]];

function percentile(sorted, fraction) {
  if (!sorted.length) return null;
  const index = clamp(Math.round(fraction * (sorted.length - 1)), 0, sorted.length - 1);
  return sorted[index];
}

// Amplitude in the diagonal high-frequency band, which is the band film grain
// and sensor noise live in and the band a resize destroys. The same detail
// measure PrintTexture compares, computed here over an arbitrary selection so
// the visitor and the photograph can be put side by side.
//
// `select(x, y)` picks the pixels to include. Only 2x2 neighbourhoods wholly
// inside the selection count, so the silhouette's own edge cannot masquerade
// as detail.
export function detailAmplitude(image, select) {
  const { width, height, data } = image;
  const values = [];
  for (let y = 1; y < height; y++) {
    for (let x = 1; x < width; x++) {
      if (!select(x, y) || !select(x - 1, y) || !select(x, y - 1) || !select(x - 1, y - 1)) continue;
      const p = 4 * (y * width + x);
      const detail =
        luminance(data, p) -
        luminance(data, p - 4) -
        luminance(data, p - 4 * width) +
        luminance(data, p - 4 * width - 4);
      values.push(Math.abs(detail) / 2);
    }
  }
  if (values.length < 32) return null;
  values.sort((a, b) => a - b);
  // Trimmed, because a seam or an eyelash is not grain.
  const limit = percentile(values, 0.95);
  let energy = 0;
  for (const value of values) energy += Math.min(value, limit) ** 2;
  return { amplitude: Math.sqrt(energy / values.length) / 0.955, samples: values.length };
}

// Overshoot at edges, the signature of sharpening and of a composited rim: a
// halo is a local extremum beyond the plateau on one side of a step.
//
// Computed exactly as the webcam estimator does, but over a chosen set of
// pixels, so the visitor's own boundary can be compared with the photograph's
// interior edges rather than with an absolute threshold. A photograph has
// haloes of its own; what gives an insertion away is having more of them.
export function edgeOvershoot(image, select, { minimum = 0.02 } = {}) {
  const { width, height, data } = image;
  const ratios = [];
  const value = (x, y) => luminance(data, 4 * (y * width + x));
  for (let y = 4; y < height - 4; y++) {
    for (let x = 4; x < width - 4; x++) {
      for (const horizontal of [true, false]) {
        const at = (k) => (horizontal ? value(x + k, y) : value(x, y + k));
        const inside = (k) => (horizontal ? select(x + k, y) : select(x, y + k));
        let ok = true;
        for (let k = -4; k <= 4; k++) if (!inside(k)) ok = false;
        if (!ok) continue;
        const step = at(0) - at(-1);
        if (step < minimum) continue;
        const plateau = (at(3) + at(4)) / 2;
        const shoulder = (at(-3) + at(-4)) / 2;
        if (Math.abs(at(3) - at(4)) > 0.08 * step) continue;
        if (Math.abs(at(-3) - at(-4)) > 0.08 * step) continue;
        if (plateau <= shoulder) continue;
        const overshoot = (Math.max(at(0), at(1)) - plateau) / (plateau - shoulder);
        if (overshoot > -0.2 && overshoot < 1.5) ratios.push(overshoot);
      }
    }
  }
  if (ratios.length < 12) return null;
  ratios.sort((a, b) => a - b);
  return { overshoot: percentile(ratios, 0.5), edges: ratios.length };
}

// The seam itself, which is the cue the other three cannot see.
//
// Detail, tone and interior overshoot are all measured over pixels that are
// wholly the visitor or wholly the photograph, so they step over the boundary
// -- and the boundary is where a matte and an unmixing act. What gives a
// pasted edge away there is not the size of the step but its shape: crossing
// a real edge, brightness moves from one plateau to the other and stops. A
// rim of the old background overshoots past one of them and comes back.
//
// So walk the outward normal of the coverage, take a plateau either side, and
// ask how far the pixels between them stray outside the interval the two
// plateaus span. Zero is a monotone crossing. Anything above is a rim, whether
// it is darker or brighter than both sides.
export function boundaryRim(image, coverage, width, height, { minimum = 0.015, reach = 3 } = {}) {
  const { data } = image;
  const value = (x, y) =>
    luminance(data, 4 * (clamp(Math.round(y), 0, height - 1) * width + clamp(Math.round(x), 0, width - 1)));
  const covered = (x, y) =>
    coverage[clamp(Math.round(y), 0, height - 1) * width + clamp(Math.round(x), 0, width - 1)];
  const strays = [];
  for (let y = reach + 1; y < height - reach - 1; y++) {
    for (let x = reach + 1; x < width - reach - 1; x++) {
      const i = y * width + x;
      // The partly covered band is the seam.
      if (coverage[i] <= 8 || coverage[i] >= 247) continue;
      // Outward is where coverage falls.
      const gx = covered(x + 1, y) - covered(x - 1, y);
      const gy = covered(x, y + 1) - covered(x, y - 1);
      const length = Math.sqrt(gx * gx + gy * gy);
      if (length < 24) continue;
      const nx = -gx / length;
      const ny = -gy / length;
      // Both ends have to be unambiguous, or this is not a crossing.
      if (covered(x - reach * nx, y - reach * ny) < 247) continue;
      if (covered(x + reach * nx, y + reach * ny) > 8) continue;
      const inside = (value(x - reach * nx, y - reach * ny) + value(x - (reach - 1) * nx, y - (reach - 1) * ny)) / 2;
      const outside = (value(x + reach * nx, y + reach * ny) + value(x + (reach - 1) * nx, y + (reach - 1) * ny)) / 2;
      const step = Math.abs(inside - outside);
      if (step < minimum) continue;
      const low = Math.min(inside, outside);
      const high = Math.max(inside, outside);
      let stray = 0;
      for (let t = -1; t <= 1; t++) {
        const sample = value(x + t * nx, y + t * ny);
        stray = Math.max(stray, sample - high, low - sample);
      }
      strays.push(stray / step);
    }
  }
  if (strays.length < 24) return null;
  strays.sort((a, b) => a - b);
  return { rim: percentile(strays, 0.5), worst: percentile(strays, 0.9), seam: strays.length };
}

// Tone: where the midpoint sits and how far the values spread, in light rather
// than in stored values, so the comparison is of exposure and contrast and not
// of the curve they were encoded with.
export function toneStatistics(image, select) {
  const { width, height, data } = image;
  const values = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!select(x, y)) continue;
      values.push(luminance(data, 4 * (y * width + x)));
    }
  }
  if (values.length < 64) return null;
  values.sort((a, b) => a - b);
  const median = percentile(values, 0.5);
  const spread = percentile(values, 0.84) - percentile(values, 0.16);
  return { median, spread, samples: values.length };
}

// A relative distance that does not blow up when one side is near zero, and
// that is symmetric in the two arguments. Zero when they agree.
export function ratioDistance(a, b, floor = 1e-4) {
  if (a == null || b == null) return null;
  const high = Math.max(Math.abs(a), Math.abs(b), floor);
  const low = Math.min(Math.abs(a), Math.abs(b));
  return 1 - low / high;
}

// Everything above, over one composite.
//
// `visitor(x, y)` is true where the visitor is visible, `scene(x, y)` where
// the photograph's own pixels are. Both are read off the render, so the same
// function serves a still and a frame of video.
//
// Each cue returns a distance from the photograph's own value. `combined` is
// their mean over the cues that could be measured, which is a summary and not
// a verdict; the per-cue figures are the point.
export function measureRealism(composite, { visitor, scene, coverage = null }) {
  const detailVisitor = detailAmplitude(composite, visitor);
  const detailScene = detailAmplitude(composite, scene);
  const haloVisitor = edgeOvershoot(composite, visitor);
  const haloScene = edgeOvershoot(composite, scene);
  const toneVisitor = toneStatistics(composite, visitor);
  const toneScene = toneStatistics(composite, scene);

  const seam = coverage
    ? boundaryRim(composite, coverage, composite.width, composite.height)
    : null;

  const cues = {
    // How the brightness crosses the visitor's own outline: monotone, or past
    // a plateau and back. This is the only cue that looks at the seam.
    //
    // The ninth decile rather than the median, because a rim is local: most of
    // a silhouette crosses cleanly whatever is wrong with the rest, so the
    // median sits at zero for every composite and distinguishes nothing. The
    // worst tenth is where the failure lives.
    seam: seam ? seam.worst : null,
    // Does the visitor carry as much fine detail as the photograph? Too little
    // is a resized cutout; too much is an unsharpened webcam.
    detail: ratioDistance(detailVisitor?.amplitude, detailScene?.amplitude),
    // Does the visitor's edge overshoot match the photograph's? This is the
    // cue a rim or a halo shows up in.
    halo:
      haloVisitor && haloScene
        ? Math.abs(haloVisitor.overshoot - haloScene.overshoot)
        : null,
    // Exposure and contrast, in light.
    exposure: ratioDistance(toneVisitor?.median, toneScene?.median),
    contrast: ratioDistance(toneVisitor?.spread, toneScene?.spread)
  };
  const measured = Object.values(cues).filter((value) => value != null);
  return {
    cues,
    combined: measured.length ? measured.reduce((sum, value) => sum + value, 0) / measured.length : null,
    detail: { visitor: detailVisitor, scene: detailScene },
    halo: { visitor: haloVisitor, scene: haloScene },
    tone: { visitor: toneVisitor, scene: toneScene },
    seam
  };
}

// The switches an ablation turns, in the order they were built, each with the
// cue it is meant to move. Named here so the harness and the report agree.
export const ABLATION = Object.freeze([
  { key: 'compositing', module: null, on: 'linear', off: 'srgb', step: 1, expect: 'seam' },
  { key: 'matting', module: 'band-matte.js', field: 'mode', on: 'band', off: 'colorline', step: 2, expect: 'seam' },
  { key: 'unmixing', module: 'foreground-estimate.js', field: 'mode', on: 'multilevel', off: 'sample', step: 3, expect: 'seam' },
  { key: 'imaging', module: 'imaging-profile.js', field: 'mode', on: 'radiance', off: 'encoded', step: 4, expect: 'halo' },
  { key: 'optics', module: 'optics.js', field: 'mode', on: 'full', off: 'simple', step: 5, expect: 'detail' },
  { key: 'geometry', module: 'geometry-prior.js', field: 'mode', on: 'prior', off: 'simple', step: 6, expect: null }
]);
