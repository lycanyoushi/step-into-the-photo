// Multi-level foreground estimation, checked against composites whose two
// colours are known, since that is the only way to say whether the colour
// written back is the visitor's own or still partly the room's.
//
// Run: node tests/test_foreground_estimate.mjs

import { estimateForeground, unmixEdge, unmixing } from '../public/foreground-estimate.js';

const WIDTH = 192;
const HEIGHT = 192;
const EDGE = 96;
const SOFT = 6;

let failures = 0;
function check(label, condition, detail) {
  if (condition) {
    console.log('  ok   ' + label + (detail ? '   ' + detail : ''));
  } else {
    failures++;
    console.log('  FAIL ' + label + (detail ? '   ' + detail : ''));
  }
}

// A room with its own texture, so a wrong answer cannot hide in a flat field.
function room(x, y) {
  const texture = 28 * Math.sin(x / 3.5) * Math.cos(y / 4.5);
  return [50 + texture, 95 + 0.5 * texture, 190 + texture];
}
// A subject whose colour varies across the frame: the soft-outline case.
function varying(x, y) {
  return [
    200 + 40 * Math.sin((x + y) / 23),
    60 + 25 * Math.cos(y / 17),
    70 + 20 * Math.sin(x / 31)
  ];
}
// Hair is one colour. A strand that comes back some other colour has taken it
// from the room, which is the whole failure being measured.
function hair() {
  return [196, 74, 58];
}

// `strands` adds one-pixel strands at half coverage reaching 24 px into the
// room, well past any single sample taken along the matte normal.
function build(F, strands) {
  const data = new Uint8ClampedArray(4 * WIDTH * HEIGHT);
  const truth = new Float32Array(3 * WIDTH * HEIGHT);
  const alpha = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const i = y * WIDTH + x;
      let a = Math.max(0, Math.min(1, (EDGE + SOFT / 2 - x) / SOFT));
      if (strands && x >= EDGE && x < EDGE + 24 && (x + ((y * 7) % 3)) % 4 === 0) {
        a = Math.max(a, 0.55);
      }
      alpha[i] = a;
      const f = F(x, y);
      const b = room(x, y);
      for (let k = 0; k < 3; k++) {
        data[4 * i + k] = a * f[k] + (1 - a) * b[k];
        truth[3 * i + k] = f[k];
      }
      data[4 * i + 3] = Math.round(255 * a);
    }
  }
  return { data, truth, alpha };
}

const mean = (total, count) => (count ? total / count : NaN);

// Mean absolute error per channel, in 0..255, over the pixels `keep` selects.
function compare(scene, estimate, keep) {
  let observed = 0;
  let recovered = 0;
  let count = 0;
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const i = y * WIDTH + x;
      if (!keep(scene.alpha[i], x, y)) continue;
      for (let k = 0; k < 3; k++) {
        observed += Math.abs(scene.data[4 * i + k] - scene.truth[3 * i + k]);
        recovered += Math.abs(255 * estimate[3 * i + k] - scene.truth[3 * i + k]);
      }
      count += 3;
    }
  }
  return { observed: mean(observed, count), recovered: mean(recovered, count), pixels: count / 3 };
}

const mixed = (a) => a > 0 && a < 1;

// 1. A soft outline. The colour that was recorded at a half-covered pixel is
// about 50 off the subject's own; after unmixing it is about 5.
console.log('soft outline');
{
  const scene = build(varying, false);
  const { foreground } = estimateForeground({
    pixels: scene.data,
    width: WIDTH,
    height: HEIGHT
  });
  const result = compare(scene, foreground, mixed);
  check(
    'the recorded colour is far from the subject',
    result.observed > 45,
    'observed error ' + result.observed.toFixed(2)
  );
  check(
    'unmixing recovers it within 6',
    result.recovered < 6,
    'recovered error ' + result.recovered.toFixed(2) + ' over ' + result.pixels + ' pixels'
  );
  check(
    'that is at least eight times better',
    result.observed / result.recovered > 8,
    (result.observed / result.recovered).toFixed(1) + 'x'
  );
}

// 2. Restricting the sweep to unsettled coverage is exact where the answer is
// read: a pixel whose four neighbours share its coverage has a closed form, so
// skipping it changes no mixed pixel's estimate. Deep inside the room the two
// disagree completely, and deliberately -- the full method extends the
// subject's colour out there harmonically, the restricted one leaves the room
// as the room, and nothing ever reads either. That is where the time goes.
console.log('restricted sweep against the full method');
{
  for (const [name, F, strands] of [
    ['soft outline', varying, false],
    ['hair', hair, true]
  ]) {
    const scene = build(F, strands);
    const size = 3 * WIDTH * HEIGHT;
    const band = {
      foreground: new Float32Array(size),
      background: new Float32Array(size)
    };
    estimateForeground({
      pixels: scene.data,
      width: WIDTH,
      height: HEIGHT,
      region: 'band',
      out: band
    });
    const full = estimateForeground({
      pixels: scene.data,
      width: WIDTH,
      height: HEIGHT,
      region: 'full'
    });
    let atMixed = 0;
    let anywhere = 0;
    for (let i = 0; i < WIDTH * HEIGHT; i++) {
      for (let k = 0; k < 3; k++) {
        const difference = Math.abs(band.foreground[3 * i + k] - full.foreground[3 * i + k]);
        anywhere = Math.max(anywhere, difference);
        if (mixed(scene.alpha[i])) atMixed = Math.max(atMixed, difference);
      }
    }
    check(
      name + ': band and full agree at every mixed pixel',
      atMixed < 0.05 / 255,
      'largest channel difference ' + (255 * atMixed).toFixed(4) + '/255'
    );
    check(
      name + ': and part ways where nothing reads them',
      anywhere > 10 / 255,
      'largest channel difference ' + (255 * anywhere).toFixed(1) + '/255'
    );
  }
}

// 3. The margin around the swept set is not load bearing. Widening it only
// costs time, which is worth being able to re-check rather than trusting.
console.log('margin width');
{
  const scene = build(hair, true);
  const size = 3 * WIDTH * HEIGHT;
  const reference = {
    foreground: new Float32Array(size),
    background: new Float32Array(size)
  };
  estimateForeground({
    pixels: scene.data,
    width: WIDTH,
    height: HEIGHT,
    reach: 0,
    out: reference
  });
  let worst = 0;
  const swept = [];
  for (const reach of [1, 2, 3, 4]) {
    const result = estimateForeground({
      pixels: scene.data,
      width: WIDTH,
      height: HEIGHT,
      reach
    });
    swept.push(result.swept);
    for (let i = 0; i < WIDTH * HEIGHT; i++) {
      if (!mixed(scene.alpha[i])) continue;
      for (let k = 0; k < 3; k++) {
        worst = Math.max(
          worst,
          Math.abs(reference.foreground[3 * i + k] - result.foreground[3 * i + k])
        );
      }
    }
  }
  check(
    'reach 1 to 4 change nothing',
    worst < 0.05 / 255,
    'largest difference ' + (255 * worst).toFixed(4) + '/255, swept ' + swept.join(' ')
  );
}

// 4. Hair. A one-pixel strand at half coverage is the case the single-sample
// pull cannot serve, because there is no clean foreground within reach of it
// along the normal. Unmixing has to fetch the colour from the body instead.
console.log('hair');
{
  const scene = build(hair, true);
  const { foreground } = estimateForeground({
    pixels: scene.data,
    width: WIDTH,
    height: HEIGHT
  });
  const all = compare(scene, foreground, mixed);
  check(
    'mixed pixels improve by more than half',
    all.recovered < 0.5 * all.observed,
    all.observed.toFixed(2) + ' to ' + all.recovered.toFixed(2)
  );
  // Strand interiors only: at least six pixels out, so the body is no help
  // locally and the coarse levels have to carry its colour out there.
  const strandOnly = (a, x) => x >= EDGE + 6 && a > 0.5 && a < 0.6;
  const strand = compare(scene, foreground, strandOnly);
  check(
    'strand interiors improve too',
    strand.recovered < 0.75 * strand.observed,
    strand.observed.toFixed(2) +
      ' to ' +
      strand.recovered.toFixed(2) +
      ' over ' +
      strand.pixels +
      ' pixels'
  );
  // Honest about the limit: a thin strand keeps more of the room than a
  // proper edge does, because its own colour is a quarter of what was seen.
  check(
    'and remain the harder case',
    strand.recovered > all.recovered,
    'strand ' + strand.recovered.toFixed(2) + ' against ' + all.recovered.toFixed(2)
  );
  // More sweeps keep helping, so two is a cost choice and not convergence.
  const errors = [1, 2, 3, 5].map((bigIterations) => {
    const pass = estimateForeground({
      pixels: scene.data,
      width: WIDTH,
      height: HEIGHT,
      bigIterations
    });
    return compare(scene, pass.foreground, mixed).recovered;
  });
  check(
    'error falls monotonically with more sweeps',
    errors.every((value, index) => index === 0 || value < errors[index - 1]),
    errors.map((value) => value.toFixed(2)).join(' > ')
  );
}

// 5. The two colours have to be an explanation of the pixel, not a decoration
// of it: putting them back together with the coverage should return what was
// recorded. How closely is a direct read on how far the smoothness assumption
// had to override the evidence, so it is measured on both cases rather than
// asserted once. On a proper edge the fit is near exact. On thin strands it is
// not, and should not be: a strand's own quarter-weight colour is outvoted by
// its neighbours on purpose, which is how it ends up hair-coloured instead of
// room-coloured.
console.log('reconstruction');
for (const [name, F, strands, meanLimit] of [
  ['soft outline', varying, false, 1],
  ['hair', hair, true, 10]
]) {
  const scene = build(F, strands);
  const { foreground, background } = estimateForeground({
    pixels: scene.data,
    width: WIDTH,
    height: HEIGHT
  });
  let total = 0;
  let worst = 0;
  let count = 0;
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    const a = scene.alpha[i];
    if (!mixed(a)) continue;
    for (let k = 0; k < 3; k++) {
      const composed = 255 * (a * foreground[3 * i + k] + (1 - a) * background[3 * i + k]);
      const residual = Math.abs(composed - scene.data[4 * i + k]);
      total += residual;
      worst = Math.max(worst, residual);
      count++;
    }
  }
  check(
    name + ': alpha F + (1 - alpha) B returns the recorded pixel',
    total / count < meanLimit,
    'mean residual ' +
      (total / count).toFixed(2) +
      '/255, worst ' +
      worst.toFixed(2) +
      ' over ' +
      count / 3 +
      ' pixels'
  );
}

// 6. unmixEdge may only touch what is genuinely a mixture. The comparison with
// the single-sample pull is only honest if nothing else moves.
console.log('unmixEdge writes only mixtures');
{
  const scene = build(hair, true);
  const before = Uint8ClampedArray.from(scene.data);
  const image = { width: WIDTH, height: HEIGHT, data: scene.data };
  const report = unmixEdge(image);
  let opaqueMoved = 0;
  let clearMoved = 0;
  let alphaMoved = 0;
  let partial = 0;
  let changed = 0;
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    const p = 4 * i;
    if (before[p + 3] !== scene.data[p + 3]) alphaMoved++;
    const moved =
      before[p] !== scene.data[p] ||
      before[p + 1] !== scene.data[p + 1] ||
      before[p + 2] !== scene.data[p + 2];
    if (moved) changed++;
    if (before[p + 3] === 255 && moved) opaqueMoved++;
    if (before[p + 3] === 0 && moved) clearMoved++;
    if (before[p + 3] > 0 && before[p + 3] < 255) partial++;
  }
  check('no opaque pixel changes colour', opaqueMoved === 0, opaqueMoved + ' moved');
  check('no transparent pixel changes colour', clearMoved === 0, clearMoved + ' moved');
  check('no coverage is rewritten', alphaMoved === 0, alphaMoved + ' moved');
  check(
    'every mixture is accounted for',
    report.unmixed === partial && changed <= partial,
    'rewrote ' + report.unmixed + ' of ' + partial + ' mixed pixels, ' + changed + ' actually moved'
  );
}

// 7. The default is the path this project shipped with, so a comparison starts
// from the known result.
console.log('switch');
check("unmixing defaults to the single sample", unmixing.mode === 'sample', unmixing.mode);

console.log(failures ? '\nFAILED ' + failures + ' check(s)' : '\nPASS');
process.exit(failures ? 1 : 0);
