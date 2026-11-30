// The inverse webcam chain, checked against pictures that were put through a
// known chain on purpose. Every figure here is measured; the one constant that
// is calibrated rather than derived says so in the module and is held to the
// strengths it was calibrated on.
//
// Run: node tests/test_imaging_profile.mjs

import {
  blurPlane,
  estimateChannelGains,
  estimateSharpening,
  imaging,
  PhotoProfile,
  removeSharpening,
  WebcamProfile
} from '../public/imaging-profile.js';
import { srgbToLinear, linearToSrgb } from '../public/linear-compositor.js';

const WIDTH = 160;
const HEIGHT = 160;

let failures = 0;
function check(label, condition, detail) {
  console.log((condition ? '  ok   ' : '  FAIL ') + label + (detail ? '   ' + detail : ''));
  if (!condition) failures++;
}

// Strong isolated steps in both directions, at four levels, so the estimators
// have real edges to read and some variety of contrast.
function scene() {
  const linear = new Float32Array(3 * WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const bar = Math.floor(x / 20) % 2;
      const band = Math.floor(y / 40) % 2;
      const value = band ? (bar ? 0.8 : 0.3) : bar ? 0.62 : 0.14;
      for (let k = 0; k < 3; k++) linear[3 * (y * WIDTH + x) + k] = value;
    }
  }
  return linear;
}

function toImage(linear, gains = [1, 1, 1]) {
  const data = new Uint8ClampedArray(4 * WIDTH * HEIGHT);
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    for (let k = 0; k < 3; k++) {
      const light = Math.min(1, Math.max(0, linear[3 * i + k] * gains[k]));
      data[4 * i + k] = 255 * linearToSrgb(light);
    }
    data[4 * i + 3] = 255;
  }
  return { width: WIDTH, height: HEIGHT, data };
}

// A genuine unsharp mask in linear light: the thing being inverted.
function sharpen(linear, strength, radius = 1) {
  const out = Float32Array.from(linear);
  const scratch = new Float32Array(WIDTH * HEIGHT);
  for (let channel = 0; channel < 3; channel++) {
    const plane = new Float32Array(WIDTH * HEIGHT);
    for (let i = 0; i < WIDTH * HEIGHT; i++) plane[i] = linear[3 * i + channel];
    const blurred = blurPlane(plane, WIDTH, HEIGHT, radius, scratch);
    for (let i = 0; i < WIDTH * HEIGHT; i++) {
      out[3 * i + channel] = plane[i] + strength * (plane[i] - blurred[i]);
    }
  }
  return out;
}

const planesOf = (linear) =>
  [0, 1, 2].map((channel) => {
    const plane = new Float32Array(WIDTH * HEIGHT);
    for (let i = 0; i < WIDTH * HEIGHT; i++) plane[i] = linear[3 * i + channel];
    return plane;
  });

function distance(planes, truth) {
  let total = 0;
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    for (let channel = 0; channel < 3; channel++) {
      total += Math.abs(planes[channel][i] - truth[3 * i + channel]);
    }
  }
  return total / (3 * WIDTH * HEIGHT);
}

// 1. How much sharpening was applied, read off the overshoot.
console.log('sharpening strength');
{
  const truth = [0.2, 0.4, 0.6, 0.8];
  const measured = truth.map((strength) => estimateSharpening(toImage(sharpen(scene(), strength))).strength);
  const quiet = estimateSharpening(toImage(scene()));
  check(
    'an unsharpened picture reads as unsharpened',
    quiet.strength < 0.02,
    'estimated ' + quiet.strength.toFixed(3) + ' over ' + quiet.edges + ' edges'
  );
  const errors = measured.map((value, index) => Math.abs(value - truth[index]));
  check(
    'known strengths are recovered within 0.03',
    Math.max(...errors) < 0.03,
    truth.map((value, index) => value + '->' + measured[index].toFixed(3)).join(' ')
  );
  check(
    'and in the right order',
    measured.every((value, index) => index === 0 || value > measured[index - 1]),
    measured.map((value) => value.toFixed(3)).join(' < ')
  );
}

// 2. Undoing it. Given the true strength the inverse is near exact, which is
// what says the fixed point is the right one rather than merely a smoothing.
console.log('removing sharpening');
{
  const truth = scene();
  for (const strength of [0.3, 0.6]) {
    const sharpened = sharpen(truth, strength);
    const before = distance(planesOf(sharpened), truth);
    const results = [1, 3, 6].map((iterations) => {
      const planes = planesOf(sharpened);
      removeSharpening(planes, WIDTH, HEIGHT, strength, 1, iterations);
      return distance(planes, truth);
    });
    check(
      'strength ' + strength + ': each sweep converges further',
      results.every((value, index) => (index === 0 ? value < before : value < results[index - 1])),
      'from ' + before.toFixed(4) + ' to ' + results.map((v) => v.toFixed(4)).join(' then ')
    );
    check(
      'strength ' + strength + ': six sweeps remove at least 95%',
      results[2] < 0.05 * before,
      (100 * (1 - results[2] / before)).toFixed(1) + '% of the error removed'
    );
  }
}

// 3. End to end, which is the only figure that matters: measure the strength
// from the picture, then undo it with that estimate and nothing else.
console.log('end to end');
{
  const truth = scene();
  const removed = [];
  for (const strength of [0.2, 0.4, 0.6, 0.8]) {
    const sharpened = sharpen(truth, strength);
    const estimate = estimateSharpening(toImage(sharpened)).strength;
    const planes = planesOf(sharpened);
    removeSharpening(planes, WIDTH, HEIGHT, estimate);
    const before = distance(planesOf(sharpened), truth);
    const after = distance(planes, truth);
    removed.push({ strength, estimate, share: 1 - after / before });
  }
  check(
    'its own estimate removes at least three quarters of the halo',
    removed.every((entry) => entry.share > 0.75),
    removed
      .map((entry) => 'k=' + entry.strength + ' ' + (100 * entry.share).toFixed(0) + '%')
      .join(', ')
  );
}

// 4. The cast the webcam applied.
console.log('channel gains');
{
  const applied = [
    [1, 1, 1],
    [1.3, 1, 0.75],
    [0.8, 1, 1.25]
  ];
  const results = applied.map((gains) => estimateChannelGains(toImage(scene(), gains)).gains);
  let worst = 0;
  applied.forEach((gains, index) => {
    for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(results[index][k] - gains[k]));
  });
  check(
    'a known cast is recovered within 0.02',
    worst < 0.02,
    'largest error ' + worst.toFixed(4)
  );
  check(
    'a neutral picture is left alone',
    results[0].every((gain) => Math.abs(gain - 1) < 1e-3),
    results[0].map((gain) => gain.toFixed(4)).join(' ')
  );
}

// 5. Both halves at once, through the class the app uses.
console.log('the whole chain');
{
  const truth = scene();
  const gains = [1.3, 1, 0.72];
  const image = toImage(sharpen(truth, 0.5), gains);
  const before = Uint8ClampedArray.from(image.data);
  const profile = new WebcamProfile();
  const report = profile.measure(image, 0).apply(image);
  const cast = (data) => {
    const totals = [0, 0, 0];
    for (let p = 0; p < data.length; p += 4) {
      for (let k = 0; k < 3; k++) totals[k] += srgbToLinear(data[p + k] / 255);
    }
    return totals.map((total) => total / (totals[1] || 1));
  };
  const was = cast(before);
  const now = cast(image.data);
  check(
    'the cast is removed',
    Math.abs(now[0] - 1) < 0.06 && Math.abs(now[2] - 1) < 0.06,
    was.map((v) => v.toFixed(3)).join('/') + ' becomes ' + now.map((v) => v.toFixed(3)).join('/')
  );
  check(
    'and it reports what it did',
    report.unsharpened && report.gains.length === 3,
    'gains ' + report.gains.map((g) => g.toFixed(3)).join(' ') + ', strength ' + report.strength.toFixed(3)
  );
  // Coverage is not this stage's business.
  let alphaMoved = 0;
  for (let p = 3; p < image.data.length; p += 4) if (image.data[p] !== before[p]) alphaMoved++;
  check('no coverage is rewritten', alphaMoved === 0, alphaMoved + ' moved');
}

// 6. Measuring is throttled, since a moving person is a noisy thing to read,
// but the smoothing must still reach the right answer.
console.log('smoothing');
{
  const image = toImage(scene(), [1.3, 1, 0.75]);
  const profile = new WebcamProfile();
  profile.measure(image, 0);
  const first = profile.gains[0];
  profile.measure(image, 10);
  check('a second look inside the interval is skipped', profile.measurements === 1, 'measurements ' + profile.measurements);
  for (let t = 1; t <= 12; t++) profile.measure(image, 1000 * t);
  check(
    'repeated looks converge on the applied gain',
    Math.abs(profile.gains[0] - 1.3) < 0.02,
    'started at ' + first.toFixed(3) + ', now ' + profile.gains[0].toFixed(3) + ' after ' + profile.measurements
  );
}

// 7. The photograph's own chain, which the next step reads.
console.log('photograph profile');
{
  const profile = new PhotoProfile(toImage(scene()));
  check(
    'black and white points bracket the picture',
    profile.black < profile.median && profile.median < profile.white,
    'black ' + profile.black.toFixed(3) + ' median ' + profile.median.toFixed(3) + ' white ' + profile.white.toFixed(3)
  );
  let worst = 0;
  for (let i = 0; i <= 50; i++) {
    const radiance = i / 50;
    worst = Math.max(worst, Math.abs(profile.invert(profile.render(radiance)) - radiance));
  }
  check(
    'render and invert are inverses',
    worst < 1e-6,
    'worst round trip ' + worst.toExponential(2) + ', gamma ' + profile.gamma.toFixed(3)
  );
}

// 8. Default stays where the project was.
console.log('switch');
check('the chain is left in place by default', imaging.mode === 'encoded', imaging.mode);

console.log(failures ? '\nFAILED ' + failures + ' check(s)' : '\nPASS');
process.exit(failures ? 1 : 0);
