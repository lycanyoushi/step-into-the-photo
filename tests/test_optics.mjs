// The forward imaging model: a disc aperture instead of a Gaussian, and grain
// whose amplitude follows exposure instead of being flat. Both are claims
// about shape, so both are checked by measuring the shape.
//
// Run: node tests/test_optics.mjs

import {
  applyGrain,
  booleanGrainSigma,
  discDefocus,
  discRadiusForSigma,
  discRows,
  fitGrainDensity,
  grainField,
  optics,
  triangleGrainSigma
} from '../public/optics.js';
import { srgbToLinear, linearToSrgb } from '../public/linear-compositor.js';

let failures = 0;
function check(label, condition, detail) {
  console.log((condition ? '  ok   ' : '  FAIL ') + label + (detail ? '   ' + detail : ''));
  if (!condition) failures++;
}

const blank = (width, height, fill = [0, 0, 0, 0]) => {
  const data = new Uint8ClampedArray(4 * width * height);
  for (let i = 0; i < width * height; i++) {
    for (let k = 0; k < 4; k++) data[4 * i + k] = fill[k];
  }
  return { width, height, data };
};

// 1. The disc itself. Its second moment is what sets the radius that stands in
// for a given Gaussian, so it is worth checking rather than assuming.
console.log('the disc');
{
  for (const radius of [2, 4, 8, 16]) {
    const { half, reach, area } = discRows(radius);
    const exact = Math.PI * radius * radius;
    // Second moment about the vertical axis, which should be area * r^2 / 4.
    let moment = 0;
    for (let dy = -reach; dy <= reach; dy++) {
      const span = half[dy + reach];
      if (span < 0) continue;
      for (let dx = -span; dx <= span; dx++) moment += dx * dx;
    }
    const sigma = Math.sqrt(moment / area);
    const expected = radius / 2;
    check(
      'radius ' + radius + ': area and width match a disc',
      Math.abs(area - exact) / exact < 0.2 && Math.abs(sigma - expected) / expected < 0.14,
      'area ' + area + ' against ' + exact.toFixed(0) + ', sigma ' + sigma.toFixed(2) + ' against ' + expected
    );
  }
  check('sigma to radius is doubling', discRadiusForSigma(3) === 6, String(discRadiusForSigma(3)));
}

// 2. A disc is not a Gaussian, and the difference is the whole point: a point
// of light becomes a plateau with a rim, not a peak with tails.
console.log('a point of light');
{
  const size = 81;
  const image = blank(size, size);
  const centre = 4 * ((size >> 1) * size + (size >> 1));
  image.data[centre] = image.data[centre + 1] = image.data[centre + 2] = 255;
  image.data[centre + 3] = 255;
  discDefocus(image, 12);
  const alphaAt = (dx) => image.data[4 * ((size >> 1) * size + (size >> 1) + dx) + 3];
  const profile = [0, 4, 8, 11, 13, 20].map(alphaAt);
  // Inside the disc the coverage is flat; outside it is gone. A Gaussian of
  // the same width would fall away steadily across the whole span instead.
  check(
    'coverage is flat inside the circle of confusion',
    profile[0] > 0 && Math.abs(profile[2] - profile[0]) <= 1,
    'at 0, 4, 8 px: ' + profile.slice(0, 3).join(' ')
  );
  check(
    'and stops at its edge',
    profile[3] > 0 && profile[4] === 0 && profile[5] === 0,
    'at 11, 13, 20 px: ' + profile.slice(3).join(' ')
  );
  // The support is a disc, and every pixel in it carries the same value. That
  // is the claim: a Gaussian of this width has no edge to its support and no
  // plateau inside it. (Conservation is checked below on a source large
  // enough that eight-bit rounding is not what is being measured: one pixel
  // of 255 spread over 450 lands at 0.56 each, which stores as 1.)
  let covered = 0;
  const values = new Set();
  for (let i = 0; i < size * size; i++) {
    if (image.data[4 * i + 3] > 0) {
      covered++;
      values.add(image.data[4 * i + 3]);
    }
  }
  const area = discRows(12).area;
  check(
    'the support is the disc and nothing outside it',
    Math.abs(covered - area) / area < 0.05,
    covered + ' pixels against an area of ' + area
  );
  check(
    'and every pixel in it carries the same value',
    values.size === 1,
    'distinct values ' + [...values].join(' ')
  );
}
{
  // Conservation, on a filled disc of 255 where the spread values are large.
  const size = 96;
  const image = blank(size, size);
  let before = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if ((x - 48) ** 2 + (y - 48) ** 2 > 400) continue;
      const p = 4 * (y * size + x);
      image.data[p] = image.data[p + 1] = image.data[p + 2] = 255;
      image.data[p + 3] = 255;
      before += 255;
    }
  }
  discDefocus(image, 6);
  let after = 0;
  for (let i = 0; i < size * size; i++) after += image.data[4 * i + 3];
  check(
    'coverage is spread, not created or destroyed',
    Math.abs(after - before) / before < 0.01,
    'sum ' + after + ' against ' + before + ' (' + (100 * (after / before - 1)).toFixed(2) + '%)'
  );
}

// 3. Defocus is a sum of light, so doing it on stored values gets it wrong in
// the same direction as any other blend: too dark across a contrast step.
console.log('defocus is a sum of light');
{
  const make = () => {
    const image = blank(64, 16, [0, 0, 0, 255]);
    for (let y = 0; y < 16; y++) {
      for (let x = 32; x < 64; x++) {
        const p = 4 * (y * 64 + x);
        image.data[p] = image.data[p + 1] = image.data[p + 2] = 255;
      }
    }
    return image;
  };
  const light = make();
  const stored = make();
  discDefocus(light, 8, { linear: true });
  discDefocus(stored, 8, { linear: false });
  const middle = 4 * (8 * 64 + 32);
  check(
    'blending as light is brighter at the step than blending stored values',
    light.data[middle] > stored.data[middle] + 20,
    'linear ' + light.data[middle] + ' against encoded ' + stored.data[middle]
  );
  // Not exactly half: a disc centred on the first bright column takes that
  // column too, so it covers (area + rows)/2 of the bright side. Predicting
  // the value from the disc's own geometry is a stronger check than a half
  // would be, and it is where the arithmetic has to land.
  const { half, reach, area } = discRows(8);
  let rows = 0;
  for (let dy = -reach; dy <= reach; dy++) if (half[dy + reach] >= 0) rows++;
  const fraction = (area + rows) / 2 / area;
  const expected = 255 * linearToSrgb(fraction);
  check(
    'and lands exactly where the disc geometry says',
    Math.abs(light.data[middle] - expected) < 2,
    light.data[middle] + ' against ' + expected.toFixed(1) + ' for a covered fraction of ' + fraction.toFixed(4)
  );
}

// 4. The grain shapes. Both vanish at the ends and peak in the middle, but the
// Boolean model's square root is a wider shoulder than the triangle.
console.log('grain against density');
{
  check(
    'the Boolean model peaks at the midpoint and vanishes at both ends',
    Math.abs(booleanGrainSigma(0.5) - 1) < 1e-12 &&
      booleanGrainSigma(0) === 0 &&
      booleanGrainSigma(1) === 0,
    'at 0, 0.25, 0.5: ' + [0, 0.25, 0.5].map((u) => booleanGrainSigma(u).toFixed(3)).join(' ')
  );
  check(
    'and holds more amplitude off-centre than the triangle it replaces',
    booleanGrainSigma(0.15) > triangleGrainSigma(0.15),
    'at 0.15: Boolean ' + booleanGrainSigma(0.15).toFixed(3) + ' against triangle ' + triangleGrainSigma(0.15).toFixed(3)
  );
}

// 5. The fit has to find the shape that generated the data, and say so.
console.log('fitting the shape');
{
  const patches = (shape, amplitude, noise = 0) => {
    const list = [];
    let seed = 7;
    const random = () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return (seed + 0.5) / 4294967296 - 0.5;
    };
    for (let i = 0; i < 180; i++) {
      const u = (i % 60) / 60 + 0.004;
      list.push({ mean: 255 * u, raw: amplitude * shape(u) * (1 + noise * random()) });
    }
    return list;
  };
  const fromBoolean = fitGrainDensity(patches(booleanGrainSigma, 4));
  check(
    'a Boolean-shaped picture is called Boolean',
    fromBoolean.model === 'boolean' && fromBoolean.fit > 0.95,
    'model ' + fromBoolean.model + ', fit ' + fromBoolean.fit.toFixed(3) +
      ', gain ' + fromBoolean.gain.toFixed(2) +
      ' (scores ' + Object.entries(fromBoolean.scores).map(([k, v]) => k + ' ' + v.toFixed(2)).join(', ') + ')'
  );
  const fromFlat = fitGrainDensity(patches(() => 1, 4));
  check(
    'and a picture with no density dependence is called flat',
    fromFlat.model === 'flat',
    'model ' + fromFlat.model +
      ' (scores ' + Object.entries(fromFlat.scores).map(([k, v]) => k + ' ' + v.toFixed(2)).join(', ') + ')'
  );
  check(
    'too few levels to tell is reported rather than guessed',
    fitGrainDensity([{ mean: 120, raw: 3 }]).model === 'none',
    fitGrainDensity([{ mean: 120, raw: 3 }]).model
  );
}

// 6. The field is unit variance, since the amplitude is meant to come from the
// measurement and not from the generator.
console.log('the grain field');
{
  for (const correlation of [0, 0.3, 0.6]) {
    const field = grainField(96, 96, correlation);
    let sum = 0;
    for (const value of field) sum += value * value;
    const sigma = Math.sqrt(sum / field.length);
    check(
      'correlation ' + correlation + ': unit variance',
      Math.abs(sigma - 1) < 0.1,
      'sd ' + sigma.toFixed(3)
    );
  }
  const a = grainField(32, 32, 0.3, 5);
  const b = grainField(32, 32, 0.3, 5);
  check('and repeatable from a seed', a.every((value, i) => value === b[i]), 'identical');
}

// 7. Applying it: the amplitude written has to follow the shape, and nothing
// outside the visitor's coverage may move.
console.log('applying grain');
{
  // Four flat panels at four levels, all fully covered.
  const width = 64;
  const height = 4 * 48;
  const levels = [24, 90, 160, 235];
  const image = blank(width, height, [0, 0, 0, 255]);
  for (let band = 0; band < 4; band++) {
    for (let y = band * 48; y < (band + 1) * 48; y++) {
      for (let x = 0; x < width; x++) {
        const p = 4 * (y * width + x);
        image.data[p] = image.data[p + 1] = image.data[p + 2] = levels[band];
        // The lowest band is left uncovered, to check the gate.
        image.data[p + 3] = band === 0 ? 0 : 255;
      }
    }
  }
  const before = Uint8ClampedArray.from(image.data);
  const report = applyGrain(image, { sigma: 6, correlation: 0.2 });
  const amplitude = (band) => {
    let sum = 0;
    let count = 0;
    for (let y = band * 48 + 4; y < (band + 1) * 48 - 4; y++) {
      for (let x = 4; x < width - 4; x++) {
        const p = 4 * (y * width + x);
        // In stored levels, because that is the unit the measured amplitude
        // is in. The offset is applied as light and re-encoded, so the stored
        // change is the amplitude back again; measuring in light instead
        // would also carry the slope of the curve at that level.
        const delta = image.data[p] - before[p];
        sum += delta * delta;
        count++;
      }
    }
    return Math.sqrt(sum / count);
  };
  let uncoveredMoved = 0;
  let alphaMoved = 0;
  for (let i = 0; i < width * height; i++) {
    const p = 4 * i;
    if (before[p + 3] !== image.data[p + 3]) alphaMoved++;
    if (before[p + 3] === 0 && image.data[p] !== before[p]) uncoveredMoved++;
  }
  check('nothing uncovered is grained', uncoveredMoved === 0, uncoveredMoved + ' moved');
  check('no coverage is rewritten', alphaMoved === 0, alphaMoved + ' moved');
  check(
    'it reports what it grained',
    report.grained === 3 * 48 * width,
    report.grained + ' of ' + width * height
  );
  const amplitudes = [1, 2, 3].map(amplitude);
  const predicted = [1, 2, 3].map((band) => 6 * booleanGrainSigma(levels[band] / 255));
  check(
    'midtone grain exceeds highlight grain, as the shape says',
    amplitudes[1] > amplitudes[2],
    'at levels ' + levels.slice(1).join('/') + ': ' + amplitudes.map((v) => v.toFixed(3)).join(' ')
  );
  const errors = amplitudes.map((value, index) => Math.abs(value / predicted[index] - 1));
  check(
    'and every band lands within 15% of the amplitude the shape asks for',
    Math.max(...errors) < 0.15,
    amplitudes.map((v, i) => v.toFixed(2) + ' against ' + predicted[i].toFixed(2)).join(', ')
  );
}

console.log('switch');
check('the simple model stays the default', optics.mode === 'simple', optics.mode);

console.log(failures ? '\nFAILED ' + failures + ' check(s)' : '\nPASS');
process.exit(failures ? 1 : 0);
