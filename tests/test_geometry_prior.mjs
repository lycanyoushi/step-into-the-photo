// The two geometry changes. Both replace a clamp with something that uses what
// is known, so both are judged against ground truth: a population of people
// whose real proportions are known, and depth ramps whose real slope is known.
//
// Run: node tests/test_geometry_prior.mjs

import {
  faceFractionPosterior,
  faceFractionUncertainty,
  geometry,
  hardRamp,
  HEAD,
  occlusionRamp
} from '../public/geometry-prior.js';

let failures = 0;
function check(label, condition, detail) {
  console.log((condition ? '  ok   ' : '  FAIL ') + label + (detail ? '   ' + detail : ''));
  if (!condition) failures++;
}

// A deterministic normal deviate, so these figures are the same every run.
function normals(seed) {
  let state = seed >>> 0 || 1;
  const uniform = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

// What the shipped code does with a measured ratio.
const clamped = (measured) =>
  Math.max(0.085, Math.min(0.115, measured || HEAD.faceFraction));

// 1. Precision behaves the way the two measurements say it should.
console.log('how well the ratio is known');
{
  const big = faceFractionUncertainty({ measured: 0.1, facePixels: 120, bodyPixels: 1200 });
  const small = faceFractionUncertainty({ measured: 0.1, facePixels: 12, bodyPixels: 120 });
  check(
    'a large cutout is known an order of magnitude better than a small one',
    small / big > 8,
    'sd ' + big.toFixed(5) + ' against ' + small.toFixed(5)
  );
  check(
    'and with nothing measured it is not known at all',
    faceFractionUncertainty({ measured: null, facePixels: 0, bodyPixels: 0 }) === Infinity,
    'infinite'
  );
}

// 2. The posterior has to sit between the measurement and the population, and
// move toward whichever is better determined.
console.log('combining the two');
{
  const far = faceFractionPosterior({ measured: 0.13, facePixels: 10, bodyPixels: 100 });
  const near = faceFractionPosterior({ measured: 0.13, facePixels: 150, bodyPixels: 1500 });
  check(
    'a poorly measured outlier is pulled most of the way back to the population',
    far.value < 0.11 && far.weight < 0.25,
    'measured 0.130 becomes ' + far.value.toFixed(4) + ' with weight ' + far.weight.toFixed(3)
  );
  check(
    'a well measured one is believed',
    near.value > 0.126 && near.weight > 0.9,
    'measured 0.130 becomes ' + near.value.toFixed(4) + ' with weight ' + near.weight.toFixed(3)
  );
  check(
    'both stay between the measurement and the population',
    far.value > HEAD.faceFraction && far.value < 0.13 && near.value > HEAD.faceFraction,
    'population ' + HEAD.faceFraction + ', ' + far.value.toFixed(4) + ' and ' + near.value.toFixed(4)
  );
  const none = faceFractionPosterior({ measured: null });
  check(
    'with no measurement it returns the population and says so',
    none.value === HEAD.faceFraction && none.source === 'prior' && none.weight === 0,
    'value ' + none.value + ' from ' + none.source
  );
  const crop = faceFractionPosterior({ measured: 0.3, facePixels: 80, bodyPixels: 260, cropped: true });
  check(
    'a cropped figure has no standing height, so the prior stands aside',
    crop.value === 0.3 && crop.source === 'measurement',
    'value ' + crop.value + ' from ' + crop.source
  );
}

// 3. The figure that matters: over a population of people with real variation,
// measured with real noise, is the posterior closer to the truth than the
// clamp? Separately for cutouts measured well and measured badly, because the
// claim is about using the precision and not about always winning.
console.log('against a population');
{
  const trial = (facePixels, bodyPixels, seed) => {
    const noise = normals(seed);
    let clampError = 0;
    let priorError = 0;
    const count = 4000;
    for (let i = 0; i < count; i++) {
      // A real person, drawn from the population the prior describes.
      const truth = HEAD.faceFraction + HEAD.spread * noise();
      // Measured, with the error the pixel counts imply.
      const sd = faceFractionUncertainty({ measured: truth, facePixels, bodyPixels });
      const measured = truth + sd * noise();
      clampError += (clamped(measured) - truth) ** 2;
      priorError +=
        (faceFractionPosterior({ measured, facePixels, bodyPixels }).value - truth) ** 2;
    }
    return {
      clamp: Math.sqrt(clampError / count),
      prior: Math.sqrt(priorError / count)
    };
  };
  const rough = trial(14, 150, 20240);
  const good = trial(140, 1500, 20241);
  check(
    'on a small cutout the prior is markedly closer to the truth',
    rough.prior < 0.7 * rough.clamp,
    'rms error ' + rough.clamp.toFixed(5) + ' clamped against ' + rough.prior.toFixed(5) +
      ' (' + (100 * (1 - rough.prior / rough.clamp)).toFixed(0) + '% better)'
  );
  check(
    'and on a large one it is no worse',
    good.prior <= good.clamp * 1.02,
    'rms error ' + good.clamp.toFixed(5) + ' clamped against ' + good.prior.toFixed(5)
  );
  // The clamp cannot represent anyone outside its band, which is the failure
  // the prior is replacing: a tenth of the population lies outside it.
  const noise = normals(99);
  let outside = 0;
  for (let i = 0; i < 20000; i++) {
    const truth = HEAD.faceFraction + HEAD.spread * noise();
    if (truth < 0.085 || truth > 0.115) outside++;
  }
  check(
    'and the band itself excludes part of the population',
    outside > 0,
    (100 * (outside / 20000)).toFixed(2) + '% of people fall outside 0.085 to 0.115'
  );
}

// 4. Soft occlusion. The claim is that the transition spans a fixed number of
// pixels whatever the depth slope, where a fixed depth threshold spans a number
// of pixels that depends on it.
console.log('occlusion across a ramp');
{
  const width = 160;
  const height = 8;
  // A depth ramp of a given slope in levels per pixel, crossing the threshold
  // in the middle of the row.
  const ramp = (slope) => {
    const depth = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        depth[y * width + x] = Math.max(0, Math.min(255, Math.round(108 + slope * (x - 80))));
      }
    }
    return depth;
  };
  // How many pixels the alpha takes to go from nearly clear to nearly solid.
  const transition = (alpha) => {
    let first = -1;
    let last = -1;
    for (let x = 0; x < width; x++) {
      const value = alpha[4 * width + x];
      if (value > 8 && first < 0) first = x;
      if (value < 247) last = x;
    }
    return first < 0 ? 0 : last - first + 1;
  };
  const slopes = [0.5, 1, 2, 4];
  const soft = slopes.map((slope) => transition(occlusionRamp(ramp(slope), width, height, 100, { feather: 1.5 })));
  const hard = slopes.map((slope) => transition(hardRamp(ramp(slope), width, height, 100)));
  check(
    'the hard threshold gives no transition at all, at any slope',
    hard.every((span) => span <= 1),
    'spans ' + hard.join(' ') + ' px for slopes ' + slopes.join(' ')
  );
  check(
    'the soft one spans about the same few pixels at every slope',
    Math.max(...soft) - Math.min(...soft) <= 2 && Math.max(...soft) <= 4,
    'spans ' + soft.join(' ') + ' px for slopes ' + slopes.join(' ')
  );
  // And it must not move the decision, or the planner and renderer disagree.
  for (const slope of slopes) {
    const depth = ramp(slope);
    const alpha = occlusionRamp(depth, width, height, 100, { feather: 1.5 });
    const reference = hardRamp(depth, width, height, 100);
    let crossSoft = -1;
    let crossHard = -1;
    for (let x = 0; x < width; x++) {
      if (crossSoft < 0 && alpha[4 * width + x] >= 128) crossSoft = x;
      if (crossHard < 0 && reference[4 * width + x] >= 128) crossHard = x;
    }
    check(
      'slope ' + slope + ': the half-covered contour does not move',
      Math.abs(crossSoft - crossHard) <= 1,
      'soft crosses at ' + crossSoft + ', hard at ' + crossHard
    );
  }
}

// 5. The case the existing comment warns about, which is the reason the step
// was abrupt in the first place: a flat surface must not half-cover anybody.
console.log('a flat surface');
{
  const width = 64;
  const height = 64;
  for (const level of [90, 104, 108, 112, 140]) {
    const depth = new Uint8Array(width * height).fill(level);
    const alpha = occlusionRamp(depth, width, height, 100, { feather: 1.5 });
    const values = new Set(alpha.slice(0, width * height));
    check(
      'a wall at level ' + level + ' is wholly in front or wholly behind',
      values.size === 1 && (values.has(0) || values.has(255)),
      'alpha ' + [...values].join(' ')
    );
  }
  // A gentle ramp is the hard case: enough gradient to soften, not enough to
  // be an edge. It still must not turn the visitor into a ghost.
  const depth = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) depth[y * width + x] = 100 + Math.round(0.25 * x);
  }
  const alpha = occlusionRamp(depth, width, height, 100, { feather: 1.5 });
  let partial = 0;
  for (let i = 0; i < width * height; i++) if (alpha[i] > 8 && alpha[i] < 247) partial++;
  check(
    'and a gentle ramp is softened only along its contour',
    partial < 0.1 * width * height,
    partial + ' of ' + width * height + ' pixels partly covered'
  );
}

console.log('switch');
check('the clamp stays the default', geometry.mode === 'simple', geometry.mode);

console.log(failures ? '\nFAILED ' + failures + ' check(s)' : '\nPASS');
process.exit(failures ? 1 : 0);
