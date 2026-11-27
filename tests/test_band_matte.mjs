// Trimap synthesis and band matting, without a browser. The numbers asserted
// here were measured from these same cases, not chosen.
import assert from 'node:assert';
import {
  BACKGROUND,
  BAND,
  CLASS,
  FOREGROUND,
  UNKNOWN,
  bandMatte,
  fineCategories,
  guidedAlpha,
  synthesizeTrimap
} from '../public/band-matte.js';

const near = (actual, expected, tolerance, what) =>
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${what}: ${actual} is not within ${tolerance} of ${expected}`
  );

// A plate of labels, left half background, right half one person class.
function split(w, h, label) {
  const labels = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = w >> 1; x < w; x++) labels[y * w + x] = label;
  return labels;
}

function categories() {
  const w = 8,
    h = 8;
  const out = new Float32Array(w * h);
  fineCategories(split(w, h, CLASS.hair), w, h, out);
  near(out[4 * w + 3], BAND[CLASS.hair], 1e-6, 'background pixel beside hair');
  near(out[4 * w + 7], BAND[CLASS.hair], 1e-6, 'hair interior');
  assert.equal(out[4 * w + 0], 0, 'a pixel with no person class near it asks for no band');

  fineCategories(split(w, h, CLASS.clothes), w, h, out);
  near(out[4 * w + 3], BAND[CLASS.clothes], 1e-6, 'background pixel beside clothing');
  assert.ok(BAND[CLASS.hair] > 2 * BAND[CLASS.clothes], 'hair must ask for a wider band than cloth');
  console.log(
    `  class widths in model pixels: hair ${BAND[CLASS.hair].toFixed(1)}, ` +
      `accessory ${BAND[CLASS.accessory].toFixed(1)}, clothes ${BAND[CLASS.clothes].toFixed(1)}, ` +
      `skin ${BAND[CLASS.faceSkin].toFixed(1)}`
  );
}

// One soft edge down the middle of a strip, with the class map saying either
// hair or clothing. The band should follow the class, not the edge.
function bandWidth(label) {
  const width = 96,
    height = 5,
    scale = 4;
  const alpha = new Uint8ClampedArray(4 * width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const t = Math.min(1, Math.max(0, (48 - x) / 2 + 0.5));
      alpha[4 * (y * width + x) + 3] = 255 * t;
    }
  const detailWidth = width / scale,
    detailHeight = height;
  const detail = new Float32Array(detailWidth * detailHeight).fill(BAND[label]);
  const { trimap, unknown, maxRadius } = synthesizeTrimap({
    alpha,
    width,
    height,
    stride: 4,
    offset: 3,
    detail,
    detailWidth,
    detailHeight,
    scale
  });
  const row = 2 * width;
  let first = width,
    last = -1;
  for (let x = 0; x < width; x++) {
    if (trimap[row + x] !== UNKNOWN) continue;
    if (x < first) first = x;
    last = x;
  }
  assert.equal(trimap[row + 0], FOREGROUND, 'the covered end stays known foreground');
  assert.equal(trimap[row + width - 1], BACKGROUND, 'the empty end stays known background');
  return { span: last - first + 1, unknown, maxRadius };
}

function trimap() {
  const hair = bandWidth(CLASS.hair);
  const cloth = bandWidth(CLASS.clothes);
  console.log(`  band across one row: hair ${hair.span}px, clothing ${cloth.span}px`);
  near(hair.maxRadius, 4 * BAND[CLASS.hair], 1e-5, 'hair radius is the class width in model pixels');
  assert.equal(hair.span, 27, 'hair band width');
  assert.equal(cloth.span, 9, 'clothing band width');
  assert.ok(hair.span > 2 * cloth.span, 'the hair band must be the wider one');
}

// A sharp edge in the picture, with the coverage the model hands over ramped
// across sixteen pixels the way a 256-square mask is when it is upsampled.
function twoLevel() {
  const width = 64,
    height = 48;
  const pixels = new Uint8ClampedArray(4 * width * height);
  const alpha = new Uint8ClampedArray(4 * width * height);
  const truth = new Float32Array(width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const bright = x < 32;
      pixels[4 * i] = pixels[4 * i + 1] = pixels[4 * i + 2] = bright ? 200 : 20;
      pixels[4 * i + 3] = 255;
      truth[i] = bright ? 1 : 0;
      // 39.5 keeps the model's half-coverage contour off a pixel centre, so the
      // thresholded prior has an unambiguous place to put the edge.
      alpha[4 * i + 3] = 255 * Math.min(1, Math.max(0, (39.5 - x) / 16));
    }
  return { width, height, pixels, alpha, truth };
}

// A hairline at photographic scale: a textured body, one-pixel strands reaching
// eighteen pixels into a textured room, and a model contour that sits on the
// body edge and knows nothing about the strands.
function hairline() {
  const width = 240,
    height = 240;
  const pixels = new Uint8ClampedArray(4 * width * height);
  const alpha = new Uint8ClampedArray(4 * width * height);
  const truth = new Float32Array(width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const strand = x >= 100 && x < 118 && (x + ((y * 7) % 3)) % 4 === 0;
      const covered = x < 100 || strand;
      const value = covered ? 150 + ((x * 3 + y * 5) % 30) : 40 + ((x * 11 + y * 7) % 30);
      pixels[4 * i] = pixels[4 * i + 1] = pixels[4 * i + 2] = value;
      pixels[4 * i + 3] = 255;
      truth[i] = covered ? 1 : 0;
      alpha[4 * i + 3] = 255 * Math.min(1, Math.max(0, (104.5 - x) / 10));
    }
  return { width, height, pixels, alpha, truth };
}

function rms(values, truth, from, to, width, height) {
  let sum = 0,
    n = 0;
  for (let y = 0; y < height; y++)
    for (let x = from; x < to; x++, n++) {
      const i = y * width + x;
      sum += (values[i] - truth[i]) ** 2;
    }
  return Math.sqrt(sum / n);
}

// Coverage on the strands against coverage in the gaps between them, which is
// the whole question: the model's ramp gives the two almost the same value.
function separation(values, truth, width, height) {
  let strand = 0,
    strands = 0,
    gap = 0,
    gaps = 0;
  for (let y = 0; y < height; y++)
    for (let x = 100; x < 125; x++) {
      const i = y * width + x;
      if (truth[i]) {
        strand += values[i];
        strands++;
      } else {
        gap += values[i];
        gaps++;
      }
    }
  return { strand: strand / strands, gap: gap / gaps };
}

// A two-level picture makes the affine fit exact, so the recovered edge is
// exact too. That is a property of the test, not a claim about photographs:
// what it checks is that coverage ends up keyed to the picture, and placed
// where the picture's edge is rather than where the ramp put it. The
// reduced-scale fit is off here so the arithmetic is the only thing on trial.
function fit() {
  const { width, height, pixels, alpha, truth } = twoLevel();
  const { trimap: map } = synthesizeTrimap({
    alpha,
    width,
    height,
    stride: 4,
    offset: 3,
    scale: 10,
    minRadius: 10
  });
  const before = new Float32Array(width * height);
  for (let i = 0; i < before.length; i++) before[i] = alpha[4 * i + 3] / 255;
  const was = rms(before, truth, 20, 48, width, height);
  const settings = { pixels, alpha, trimap: map, width, height, radius: 8, subsample: 1 };
  const decided = guidedAlpha({ ...settings, out: new Float32Array(width * height) });
  const soft = guidedAlpha({ ...settings, prior: 'model', out: new Float32Array(width * height) });
  const now = rms(decided, truth, 20, 48, width, height);
  const halo = rms(soft, truth, 20, 48, width, height);
  const row = 24 * width;
  console.log(
    `  coverage error across the edge: ramp ${was.toFixed(3)}, ` +
      `soft prior ${halo.toFixed(3)}, hard decision ${now.toFixed(3)}`
  );
  console.log(
    `  covered side just inside the edge: ramp ${before[row + 31].toFixed(2)}, ` +
      `soft prior ${soft[row + 31].toFixed(2)}, hard decision ${decided[row + 31].toFixed(2)}`
  );
  near(was, 0.219, 0.002, 'the upsampled ramp error');
  near(halo, 0.15, 0.004, 'the error left by filtering the ramp itself');
  // What is left is the regulariser in the fit, not smearing.
  assert.ok(now < 1e-3, `a two-level picture must come back exactly, not ${now}`);
  near(decided[row + 31], 1, 2e-3, 'covered pixel under the hard decision');
  near(decided[row + 32], 0, 2e-3, 'the first uncovered column must be empty');
  // The halo the soft prior leaves behind, which is what this replaces.
  near(soft[row + 31], 0.74, 0.02, 'covered pixel under the soft prior');
}

// The shipped settings, on a scene with texture and real strands.
function strands() {
  const { width, height, pixels, alpha, truth } = hairline();
  const detailWidth = 64,
    detailHeight = 64;
  const detail = new Float32Array(detailWidth * detailHeight).fill(BAND[CLASS.hair]);
  const { trimap: map, maxRadius } = synthesizeTrimap({
    alpha,
    width,
    height,
    stride: 4,
    offset: 3,
    detail,
    detailWidth,
    detailHeight,
    scale: 3.75
  });
  const radius = Math.max(2, Math.min(24, Math.round(0.75 * maxRadius)));
  const before = new Float32Array(width * height);
  for (let i = 0; i < before.length; i++) before[i] = alpha[4 * i + 3] / 255;
  const ramp = {
    rms: rms(before, truth, 90, 125, width, height),
    ...separation(before, truth, width, height)
  };
  const scores = [1, 2, 3].map((passes) => {
    const out = new Float32Array(width * height);
    guidedAlpha({ pixels, alpha, trimap: map, width, height, radius, passes, out });
    return {
      passes,
      rms: rms(out, truth, 90, 125, width, height),
      ...separation(out, truth, width, height)
    };
  });
  console.log(
    `  model ramp: error ${ramp.rms.toFixed(3)}, strand ${ramp.strand.toFixed(3)}, ` +
      `gap ${ramp.gap.toFixed(3)}`
  );
  for (const s of scores)
    console.log(
      `  ${s.passes} pass${s.passes > 1 ? 'es' : '  '}: error ${s.rms.toFixed(3)}, ` +
        `strand ${s.strand.toFixed(3)}, gap ${s.gap.toFixed(3)}`
    );
  near(ramp.rms, 0.361, 0.002, 'the error the model leaves on a hairline');
  near(ramp.strand, 0.069, 0.004, 'coverage the ramp gives a strand');
  near(ramp.gap, 0.046, 0.004, 'coverage the ramp gives the gap beside it');
  // Shipped: two passes. The first places the edge, and because the hard prior
  // calls a faint strand background, its own fit is what finds the strands.
  const [one, two, three] = scores;
  near(two.rms, 0.095, 0.004, 'error after two passes');
  near(two.strand, 0.786, 0.01, 'coverage on a strand after two passes');
  assert.ok(two.gap < 0.03, `the gaps must stay empty, not ${two.gap}`);
  assert.ok(
    one.strand < two.strand && two.strand < three.strand,
    'each pass should find more of the strands'
  );
  assert.ok(two.rms < 0.3 * ramp.rms, 'two passes must remove most of the error');
}

// Switching this on may not touch a pixel the model was sure about.
function bandOnly() {
  const { width, height, pixels, alpha } = hairline();
  const image = { width, height, data: pixels };
  const detailWidth = 64,
    detailHeight = 64;
  const detail = new Float32Array(detailWidth * detailHeight).fill(BAND[CLASS.hair]);
  const before = alpha.slice();
  const result = bandMatte(image, alpha, 3.75, detail, detailWidth, detailHeight);
  assert.ok(result && result.unknown > 0, 'the band must not be empty');
  let changed = 0,
    leaked = 0;
  for (let i = 0; i < result.trimap.length; i++) {
    const same = alpha[4 * i + 3] === before[4 * i + 3];
    if (result.trimap[i] === UNKNOWN) {
      if (!same) changed++;
    } else if (!same) leaked++;
  }
  console.log(
    `  band matte rewrote ${changed} of ${result.unknown} uncertain pixels, radius ${result.radius}`
  );
  assert.equal(leaked, 0, 'a known pixel was rewritten');
  assert.ok(changed > 0.4 * result.unknown, 'the band should mostly change');
  // Color is left to refineCameraEdge, so only the alpha channel may move.
  for (let i = 0; i < before.length; i += 4)
    assert.ok(
      alpha[i] === before[i] && alpha[i + 1] === before[i + 1] && alpha[i + 2] === before[i + 2],
      'band matting must not touch color'
    );
}

for (const test of [categories, trimap, fit, strands, bandOnly]) {
  console.log(test.name);
  test();
}
console.log('Band matting checks passed.');
