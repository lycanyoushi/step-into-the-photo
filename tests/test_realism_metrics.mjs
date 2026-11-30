// The realism cues. Each is a distance from the photograph's own value, so
// each is checked by building a composite whose fault is known and confirming
// that the cue meant to catch it does, and that the others stay quiet.
//
// Run: node tests/test_realism_metrics.mjs

import {
  ABLATION,
  detailAmplitude,
  edgeOvershoot,
  measureRealism,
  ratioDistance,
  toneStatistics
} from '../public/realism-metrics.js';
import { linearToSrgb } from '../public/linear-compositor.js';

const WIDTH = 200;
const HEIGHT = 120;

let failures = 0;
function check(label, condition, detail) {
  console.log((condition ? '  ok   ' : '  FAIL ') + label + (detail ? '   ' + detail : ''));
  if (!condition) failures++;
}

// The visitor occupies the left half, the photograph the right. Both get the
// same content by default, so a well-behaved composite scores near zero and
// any fault has to be put in on purpose.
// Both halves are 90 px wide and their content is keyed off each half's own
// origin, so the two carry an identical pattern. Keying it off absolute x
// instead gives the halves different proportions of light and dark bars, which
// shows up as an exposure difference in a composite meant to be matched -- the
// floor has to be a real floor or no fault can be told from it.
const SPLIT = 110;
const isVisitor = (x) => x < 90;
const isScene = (x) => x >= SPLIT;
const withinHalf = (x) => (x < 90 ? x : x - SPLIT);

// Coverage runs from solid to clear across a five-pixel ramp just past the
// visitor's half, which is what the seam cue walks. Between the ramp and the
// photograph's half sits the background the visitor was cut out of, at a flat
// level, so the crossing has two real plateaus to be measured between.
const SEAM_START = 90;
const SEAM_END = 95;
const BEHIND = 0.18;

function coverageRamp() {
  const coverage = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const value =
        x < SEAM_START
          ? 255
          : x >= SEAM_END
            ? 0
            : Math.round(255 * (1 - (x - SEAM_START + 0.5) / (SEAM_END - SEAM_START)));
      coverage[y * WIDTH + x] = value;
    }
  }
  return coverage;
}

function build({ grain = 0.02, halo = 0, level = 0.35, contrast = 1, rim = 0, seed = 4 } = {}) {
  const data = new Uint8ClampedArray(4 * WIDTH * HEIGHT);
  let state = seed >>> 0 || 1;
  const noise = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296 - 0.5;
  };
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const visitor = isVisitor(x);
      // Steps every 16 px, so both halves have edges to measure overshoot on.
      const local = withinHalf(x);
      const bar = Math.floor(local / 16) % 2;
      // Every fault applies to the visitor's half alone; the photograph's half
      // always carries the defaults, so it is the reference the cues measure
      // against rather than a second thing being changed.
      const ownLevel = visitor ? level : 0.35;
      const ownContrast = visitor ? contrast : 1;
      const base = ownLevel * (bar ? 1 : 0.45);
      let light = 0.5 * (1 - ownContrast) * ownLevel + ownContrast * base;
      const amplitude = visitor ? grain : 0.02;
      light += amplitude * noise();
      if (visitor && halo > 0) {
        // Overshoot: lift the first two columns after each rising step.
        const into = local % 16;
        if (bar === 1 && into < 2) light += halo * level;
      }
      // Everything between the visitor and the photograph is the background
      // they stood against, flat, so the seam has a plateau on its far side.
      if (x >= SEAM_START && x < SPLIT) light = BEHIND + 0.02 * noise();
      // A rim: the crossing dips below both plateaus and comes back, which is
      // what a fringe of the old background looks like.
      if (rim > 0 && x >= SEAM_START && x < SEAM_END) {
        light -= rim * Math.abs(level - BEHIND);
      }
      const p = 4 * (y * WIDTH + x);
      const stored = 255 * linearToSrgb(Math.max(0, Math.min(1, light)));
      data[p] = data[p + 1] = data[p + 2] = stored;
      data[p + 3] = 255;
    }
  }
  return { width: WIDTH, height: HEIGHT, data };
}

const sides = {
  visitor: (x) => isVisitor(x),
  scene: (x) => isScene(x),
  coverage: coverageRamp()
};

// 1. The distance itself.
console.log('the distance');
{
  check('agreement is zero', ratioDistance(0.4, 0.4) === 0, '0');
  check('and it is symmetric', ratioDistance(0.2, 0.4) === ratioDistance(0.4, 0.2), String(ratioDistance(0.2, 0.4)));
  check('half as much is a half', Math.abs(ratioDistance(0.2, 0.4) - 0.5) < 1e-9, ratioDistance(0.2, 0.4).toFixed(3));
  check('and a missing side is unmeasured, not zero', ratioDistance(null, 0.4) === null, 'null');
}

// 2. A matched composite scores near zero on every cue. Without this the rest
// means nothing, because any fault would be indistinguishable from the floor.
console.log('a matched composite');
let floor;
{
  const report = measureRealism(build(), sides);
  floor = report;
  const worst = Math.max(...Object.values(report.cues).filter((v) => v != null));
  check(
    'every cue is measurable',
    Object.values(report.cues).every((value) => value != null),
    Object.entries(report.cues).map(([k, v]) => k + ' ' + (v == null ? '--' : v.toFixed(4))).join(', ')
  );
  // Four of the cues can be zero and are. The seam cannot: it is the ninth
  // decile of a crossing, and the crossing carries noise, so a stray of about
  // the noise amplitude over the step height is the floor -- here 0.02 over
  // 0.17, which is 0.12. What matters is that a real rim clears that floor by
  // a wide margin, which the rim case below measures.
  const others = ['detail', 'halo', 'exposure', 'contrast'].map((cue) => report.cues[cue]);
  check(
    'the four cues that can be zero are',
    Math.max(...others) < 0.05,
    'worst of them ' + Math.max(...others).toFixed(4)
  );
  check(
    'and the seam sits at its noise floor',
    report.cues.seam < 0.2,
    'seam ' + report.cues.seam.toFixed(4) + ' against an expected floor near 0.12, combined ' +
      report.combined.toFixed(4)
  );
}

// 3. One fault at a time. Each must move its own cue well clear of the floor.
console.log('a visitor with too little detail');
{
  const report = measureRealism(build({ grain: 0.004 }), sides);
  check(
    'the detail cue catches it',
    report.cues.detail > 3 * floor.cues.detail && report.cues.detail > 0.3,
    'detail ' + report.cues.detail.toFixed(4) + ' against a floor of ' + floor.cues.detail.toFixed(4)
  );
  check(
    'and it is the detail cue that moves most',
    report.cues.detail > report.cues.halo &&
      report.cues.detail > report.cues.exposure &&
      report.cues.detail > report.cues.contrast,
    Object.entries(report.cues).map(([k, v]) => k + ' ' + (v == null ? '--' : v.toFixed(4))).join(', ')
  );
}

console.log('a visitor with a halo');
{
  const report = measureRealism(build({ halo: 0.35 }), sides);
  check(
    'the halo cue catches it',
    report.cues.halo > 3 * Math.max(floor.cues.halo, 0.01),
    'halo ' + report.cues.halo.toFixed(4) + ' against a floor of ' + floor.cues.halo.toFixed(4)
  );
  check(
    'and the overshoot is measured on both sides to compare',
    report.halo.visitor && report.halo.scene,
    'visitor ' + report.halo.visitor.overshoot.toFixed(3) + ' over ' + report.halo.visitor.edges +
      ' edges, photograph ' + report.halo.scene.overshoot.toFixed(3) + ' over ' + report.halo.scene.edges
  );
}

console.log('a visitor with a rim of the old background');
{
  const clean = measureRealism(build(), sides);
  const report = measureRealism(build({ rim: 0.35 }), sides);
  check(
    'the seam cue catches it',
    report.cues.seam > 3 * Math.max(clean.cues.seam, 0.02),
    'seam ' + report.cues.seam.toFixed(4) + ' against a floor of ' + clean.cues.seam.toFixed(4)
  );
  check(
    'and it is the seam cue that moves most',
    report.cues.seam - clean.cues.seam > Math.abs(report.cues.detail - clean.cues.detail),
    Object.entries(report.cues)
      .map(([k, v]) => k + ' ' + (v == null ? '--' : v.toFixed(4)))
      .join(', ')
  );
  check(
    'the seam is measured over the crossing, not the whole picture',
    report.seam && report.seam.seam > 100 && report.seam.seam < 0.1 * WIDTH * HEIGHT,
    (report.seam?.seam ?? 0) + ' seam pixels of ' + WIDTH * HEIGHT
  );
  // Without the coverage there is no seam to walk, and that has to be
  // reported rather than returned as agreement.
  const blind = measureRealism(build({ rim: 0.35 }), { visitor: sides.visitor, scene: sides.scene });
  check(
    'and with no coverage supplied the cue is unmeasured, not zero',
    blind.cues.seam === null,
    String(blind.cues.seam)
  );
}

console.log('a visitor exposed wrongly');
{
  const report = measureRealism(build({ level: 0.6 }), sides);
  check(
    'the exposure cue catches it',
    report.cues.exposure > 0.2,
    'exposure ' + report.cues.exposure.toFixed(4) + ' against a floor of ' + floor.cues.exposure.toFixed(4)
  );
}

console.log('a visitor with flattened contrast');
{
  const report = measureRealism(build({ contrast: 0.45 }), sides);
  check(
    'the contrast cue catches it',
    report.cues.contrast > 0.3,
    'contrast ' + report.cues.contrast.toFixed(4) + ' against a floor of ' + floor.cues.contrast.toFixed(4)
  );
}

// 4. The combined figure has to order composites sensibly, since that is all
// it is for.
console.log('the combined figure');
{
  const good = measureRealism(build(), sides).combined;
  const one = measureRealism(build({ grain: 0.004 }), sides).combined;
  const two = measureRealism(build({ grain: 0.004, level: 0.6 }), sides).combined;
  check(
    'more faults score worse',
    good < one && one < two,
    [good, one, two].map((v) => v.toFixed(4)).join(' < ')
  );
}

// 5. Measurement hygiene: too small a sample must be reported as unmeasured
// rather than returned as a number nobody should trust.
console.log('refusing to guess');
{
  const image = build();
  const tiny = (x, y) => x < 3 && y < 3;
  check('detail needs a sample', detailAmplitude(image, tiny) === null, 'null');
  check('overshoot needs edges', edgeOvershoot(image, tiny) === null, 'null');
  check('tone needs a sample', toneStatistics(image, tiny) === null, 'null');
  const report = measureRealism(image, { visitor: tiny, scene: (x) => isScene(x) });
  check(
    'and the report says which cues it could not measure',
    Object.values(report.cues).every((value) => value === null) && report.combined === null,
    JSON.stringify(report.cues)
  );
}

// 6. The ablation table has to describe the switches that actually exist.
console.log('the ablation table');
{
  check('one entry per step', ABLATION.length === 6, String(ABLATION.length));
  check(
    'in step order, each with both settings',
    ABLATION.every((entry, index) => entry.step === index + 1 && entry.on && entry.off),
    ABLATION.map((entry) => entry.step + ':' + entry.key).join(' ')
  );
}

console.log(failures ? '\nFAILED ' + failures + ' check(s)' : '\nPASS');
process.exit(failures ? 1 : 0);
