import assert from 'node:assert/strict';
import {
  compositeOver,
  compositeOverSrgb,
  linearToSrgb,
  srgbToLinear
} from '../public/linear-compositor.js';

const near = (actual, expected, tolerance, message) =>
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${message}: expected ${expected}, got ${actual}`
  );

// The transfer pair has to round-trip, including across the linear segment
// near black where the piecewise definition changes. The tolerance is 1e-7
// rather than 1e-9 because sRGB's published constants are rounded: 0.04045
// divided by 12.92 is 0.0031308049..., just above the 0.0031308 threshold
// going the other way, so the two segments miss each other by about 3e-8 at
// the breakpoint. That kink is in the standard, not in this code.
for (const value of [0, 0.002, 0.0031308, 0.004, 0.04045, 0.1, 0.25, 0.5, 0.75, 1]) {
  near(linearToSrgb(srgbToLinear(value)), value, 1e-7, `round trip at ${value}`);
}
near(srgbToLinear(1), 1, 1e-12, 'white is unity in linear light');
near(srgbToLinear(0), 0, 1e-12, 'black is zero in linear light');
near(srgbToLinear(0.5), 0.21404114, 1e-6, 'mid sRGB is a fifth of the light');

// Compositing must not disturb a pixel the source does not cover, and must
// replace one it covers completely. These hold in either space, and they are
// what makes the opaque interior of the visitor identical under both paths.
const opaque = compositeOver([0.3, 0.4, 0.5, 1], [0.9, 0.1, 0.2, 1]);
// Tolerance, not equality: the value makes a round trip through the transfer
// pair, so it comes back one float ulp away from where it started.
for (let i = 0; i < 3; i++) near(opaque[i], [0.3, 0.4, 0.5][i], 1e-9, 'full coverage');
near(opaque[3], 1, 1e-12, 'full coverage stays opaque');
const untouched = compositeOver([1, 1, 1, 0], [0.2, 0.4, 0.6, 1]);
for (let i = 0; i < 3; i++) near(untouched[i], [0.2, 0.4, 0.6][i], 1e-9, 'zero coverage');

// The headline case. Half coverage of white over black is 50% of the light,
// which encodes to 188 of 255, not to the 128 that averaging the encoded
// values produces. Canvas 2D gives the second answer.
const half = compositeOver([1, 1, 1, 0.5], [0, 0, 0, 1]);
near(half[0] * 255, 187.5, 0.6, 'half white over black in linear light');
const halfSrgb = compositeOverSrgb([1, 1, 1, 0.5], [0, 0, 0, 1]);
near(halfSrgb[0] * 255, 127.5, 0.6, 'half white over black the way Canvas 2D does it');
near((half[0] - halfSrgb[0]) * 255, 60, 1, 'the error at a white-to-black edge');

// A lit face against a dark interior is the realistic version of that edge.
const face = compositeOver([0.75, 0.75, 0.75, 0.5], [0.25, 0.25, 0.25, 1]);
const faceSrgb = compositeOverSrgb([0.75, 0.75, 0.75, 0.5], [0.25, 0.25, 0.25, 1]);
near((face[0] - faceSrgb[0]) * 255, 18.3, 1, 'the error across a face edge');

// Across a low-contrast edge the two agree closely, which is why the bug
// hides on a body and shows on hair.
const flat = compositeOver([0.6, 0.6, 0.6, 0.5], [0.4, 0.4, 0.4, 1]);
const flatSrgb = compositeOverSrgb([0.6, 0.6, 0.6, 0.5], [0.4, 0.4, 0.4, 1]);
near((flat[0] - flatSrgb[0]) * 255, 3.2, 1, 'the error across a low-contrast edge');

// Canvas 2D is never brighter than the linear answer, so every softened edge
// in the current build is biased one way. Worst case is 73 levels.
let worst = 0;
for (let s = 0; s <= 255; s += 5)
  for (let d = 0; d <= 255; d += 5)
    for (let a = 0; a <= 255; a += 5) {
      const source = [s / 255, 0, 0, a / 255];
      const destination = [d / 255, 0, 0, 1];
      const gap = (compositeOver(source, destination)[0] - compositeOverSrgb(source, destination)[0]) * 255;
      assert.ok(gap >= -1e-6, `sRGB compositing should never be brighter (${s}, ${d}, ${a})`);
      worst = Math.max(worst, gap);
    }
near(worst, 73.2, 0.5, 'worst-case error across the whole grid');

// Two layers in sequence must match compositing them one at a time, which is
// what lets the shader fold plate, visitor and foreground into one pass.
const visitor = [0.8, 0.2, 0.1, 0.6];
const occluder = [0.1, 0.9, 0.3, 0.4];
const plate = [0.3, 0.3, 0.3, 1];
const sequential = compositeOver(occluder, compositeOver(visitor, plate));
near(sequential[3], 1, 1e-9, 'an opaque plate keeps the result opaque');
assert.ok(sequential.every((v) => v >= 0 && v <= 1), 'channels stay in range');

console.log('PASS: sRGB transfer round trip, linear-light compositing, and the size of the Canvas 2D error');
