// The segmentation model runs at 256 square, so its edge arrives upsampled and
// soft by the same few pixels whatever it crosses: a sleeve and a head of hair
// are given identical treatment. The multiclass model already labels hair and
// accessories apart from skin and clothing, so the uncertain band can be
// widened only where strands live, then solved against the camera pixels.
//
// Coverage only. Color decontamination stays in refineCameraEdge, so turning
// this on changes alpha and nothing else.

export const BACKGROUND = 0;
export const UNKNOWN = 128;
export const FOREGROUND = 255;

// selfie_multiclass_256x256 label order.
export const CLASS = Object.freeze({
  background: 0,
  hair: 1,
  bodySkin: 2,
  faceSkin: 3,
  clothes: 4,
  accessory: 5
});

// Half-width of the uncertain band in model pixels, per class. Hair and
// accessories mix with the room over many pixels; a cheek or a sleeve resolves
// within one, and widening there would only invite the old room back in.
export const BAND = Float32Array.from([0, 3.4, 0.8, 0.8, 1.2, 2.2]);

// A module setting rather than a constructor option: the live cutter is built
// once when the camera starts, and the comparison is only honest if the switch
// reaches the very next frame.
export const matting = { mode: 'colorline' };

// Widest band any class in the eight-neighbourhood asks for. Reading the
// neighbours, not just the pixel, keeps the band wide on the background side
// of a hairline, which is where the strands actually are.
export function fineCategories(labels, w, h, out) {
  const reach = (index) => {
    const label = labels[index];
    return label ? BAND[label] : 0;
  };
  for (let y = 0; y < h; y++) {
    const above = Math.max(0, y - 1) * w,
      row = y * w,
      below = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const left = Math.max(0, x - 1),
        right = Math.min(w - 1, x + 1);
      out[row + x] = Math.max(
        reach(above + left),
        reach(above + x),
        reach(above + right),
        reach(row + left),
        reach(row + x),
        reach(row + right),
        reach(below + left),
        reach(below + x),
        reach(below + right)
      );
    }
  }
  return out;
}

// Every pixel the model left between the thresholds seeds the band and carries
// its own class width outward. Two chamfer passes spread both the distance and
// the width that produced it, so one head of hair can hold a wide band while a
// shoulder in the same frame keeps a narrow one.
export function synthesizeTrimap({
  alpha,
  width,
  height,
  stride = 1,
  offset = 0,
  detail = null,
  detailWidth = 0,
  detailHeight = 0,
  scale = 1,
  minRadius = 1.5,
  low = 8,
  high = 247
}) {
  const n = width * height;
  const field = pool(workspace.field, FIELD, n);
  const distance = field.distance,
    carried = field.carried;
  const far = 1e9;
  let maxRadius = 0;
  const lookup = detail ? new Int32Array(width) : null;
  for (let x = 0; lookup && x < width; x++)
    lookup[x] = Math.min(detailWidth - 1, Math.floor((x * detailWidth) / width));
  for (let y = 0; y < height; y++) {
    const dy = detail
      ? Math.min(detailHeight - 1, Math.floor((y * detailHeight) / height)) * detailWidth
      : 0;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const a = alpha[i * stride + offset];
      if (a <= low || a >= high) {
        distance[i] = far;
        carried[i] = 0;
        continue;
      }
      const fine = detail ? detail[dy + lookup[x]] : 1;
      const radius = Math.max(minRadius, scale * fine);
      distance[i] = 0;
      carried[i] = radius;
      if (radius > maxRadius) maxRadius = radius;
    }
  }
  const diagonal = Math.SQRT2;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!distance[i]) continue;
      let best = distance[i],
        from = -1;
      if (x && distance[i - 1] + 1 < best) {
        best = distance[i - 1] + 1;
        from = i - 1;
      }
      if (y) {
        if (distance[i - width] + 1 < best) {
          best = distance[i - width] + 1;
          from = i - width;
        }
        if (x && distance[i - width - 1] + diagonal < best) {
          best = distance[i - width - 1] + diagonal;
          from = i - width - 1;
        }
        if (x < width - 1 && distance[i - width + 1] + diagonal < best) {
          best = distance[i - width + 1] + diagonal;
          from = i - width + 1;
        }
      }
      if (from < 0) continue;
      distance[i] = best;
      carried[i] = carried[from];
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x;
      if (!distance[i]) continue;
      let best = distance[i],
        from = -1;
      if (x < width - 1 && distance[i + 1] + 1 < best) {
        best = distance[i + 1] + 1;
        from = i + 1;
      }
      if (y < height - 1) {
        if (distance[i + width] + 1 < best) {
          best = distance[i + width] + 1;
          from = i + width;
        }
        if (x < width - 1 && distance[i + width + 1] + diagonal < best) {
          best = distance[i + width + 1] + diagonal;
          from = i + width + 1;
        }
        if (x && distance[i + width - 1] + diagonal < best) {
          best = distance[i + width - 1] + diagonal;
          from = i + width - 1;
        }
      }
      if (from < 0) continue;
      distance[i] = best;
      carried[i] = carried[from];
    }
  }
  const trimap = new Uint8Array(n);
  let unknown = 0;
  for (let i = 0; i < n; i++) {
    if (distance[i] <= carried[i]) {
      trimap[i] = UNKNOWN;
      unknown++;
    } else trimap[i] = alpha[i * stride + offset] >= 128 ? FOREGROUND : BACKGROUND;
  }
  return { trimap, unknown, maxRadius };
}

const BIG = ['guide', 'output', 'previous'];
const SMALL = [
  'guide',
  'input',
  'counts',
  'meanGuide',
  'meanInput',
  'meanSquare',
  'meanProduct',
  'slope',
  'bias',
  'meanSlope',
  'meanBias',
  'scratch',
  'temp'
];
const FIELD = ['distance', 'carried'];
const workspace = { big: { size: -1 }, small: { size: -1 }, field: { size: -1 } };
// One set of buffers for the whole session. A live frame runs this every tick,
// and allocating a dozen float images per frame would cost more than the fit.
function pool(target, names, size) {
  if (target.size !== size) {
    target.size = size;
    for (const name of names) target[name] = new Float32Array(size);
  }
  return target;
}

// Separable running-sum mean, normalised by the window actually available, so
// the band keeps its shape where the box meets the edge of the crop.
function boxFilter(source, destination, width, height, radius, scratch) {
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0,
      count = 0;
    for (let x = 0; x <= radius && x < width; x++, count++) sum += source[row + x];
    for (let x = 0; x < width; x++) {
      scratch[row + x] = sum / count;
      const add = x + radius + 1,
        drop = x - radius;
      if (add < width) {
        sum += source[row + add];
        count++;
      }
      if (drop >= 0) {
        sum -= source[row + drop];
        count--;
      }
    }
  }
  for (let x = 0; x < width; x++) {
    let sum = 0,
      count = 0;
    for (let y = 0; y <= radius && y < height; y++, count++) sum += scratch[y * width + x];
    for (let y = 0; y < height; y++) {
      destination[y * width + x] = sum / count;
      const add = y + radius + 1,
        drop = y - radius;
      if (add < height) {
        sum += scratch[add * width + x];
        count++;
      }
      if (drop >= 0) {
        sum -= scratch[drop * width + x];
        count--;
      }
    }
  }
}

function shrink(source, width, height, destination, dw, dh, step) {
  for (let y = 0; y < dh; y++) {
    const top = y * step,
      bottom = Math.min(height, top + step);
    for (let x = 0; x < dw; x++) {
      const left = x * step,
        right = Math.min(width, left + step);
      let sum = 0,
        count = 0;
      for (let v = top; v < bottom; v++)
        for (let u = left; u < right; u++, count++) sum += source[v * width + u];
      destination[y * dw + x] = sum / count;
    }
  }
}

// Where in the reduced image a full-resolution pixel sits, and how far it is
// between the two samples either side of it.
function mapAxis(length, reduced, step) {
  const index = new Int32Array(length),
    next = new Int32Array(length),
    fraction = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const u = Math.min(reduced - 1, Math.max(0, (i + 0.5) / step - 0.5));
    index[i] = Math.floor(u);
    next[i] = Math.min(reduced - 1, index[i] + 1);
    fraction[i] = u - index[i];
  }
  return { index, next, fraction };
}

// Guided filter (He, Sun and Tang). Inside each window coverage is taken to be
// an affine function of image brightness; averaging the per-window fits gives a
// matte that follows the strands in the picture rather than the model's ramp.
//
// The fit itself is computed at 1/subsample scale and applied at full scale,
// which is the fast guided filter (He and Sun). The two coefficients vary
// slowly, so this costs a few percent of accuracy for a few percent of the
// time, and the edge stays sharp because the final multiply reads full-
// resolution brightness.
//
// With passes above one, the result is fed back as the next pass's coverage.
// One pass places the edge; the hard prior calls a faint strand background, so
// its own fit is what tells the next pass the strand was there.
export function guidedAlpha({
  pixels,
  alpha,
  trimap,
  width,
  height,
  stride = 4,
  offset = 3,
  radius = 4,
  epsilon = 1e-4,
  prior = 'decision',
  subsample = 4,
  passes = 1,
  out = null
}) {
  const n = width * height;
  const step = Math.max(1, Math.min(8, Math.round(subsample)));
  const dw = Math.max(1, Math.ceil(width / step)),
    dh = Math.max(1, Math.ceil(height / step));
  const big = pool(workspace.big, BIG, n);
  const small = pool(workspace.small, SMALL, dw * dh);
  const inner = Math.max(1, Math.round(radius / step));
  for (let i = 0; i < n; i++) {
    const p = 4 * i;
    big.guide[i] = (0.2126 * pixels[p] + 0.7152 * pixels[p + 1] + 0.0722 * pixels[p + 2]) / 255;
  }
  if (step > 1) shrink(big.guide, width, height, small.guide, dw, dh, step);
  else small.guide.set(big.guide);
  // Brightness does not change between passes, so its statistics are gathered
  // once.
  boxFilter(small.guide, small.meanGuide, dw, dh, inner, small.scratch);
  for (let i = 0; i < small.size; i++) small.temp[i] = small.guide[i] * small.guide[i];
  boxFilter(small.temp, small.meanSquare, dw, dh, inner, small.scratch);
  const column = new Int32Array(width);
  for (let x = 0; x < width; x++) column[x] = Math.min(dw - 1, Math.floor(x / step));
  small.counts.fill(0);
  for (let y = 0; y < height; y++) {
    const cell = Math.min(dh - 1, Math.floor(y / step)) * dw;
    for (let x = 0; x < width; x++) small.counts[cell + column[x]]++;
  }
  const across = mapAxis(width, dw, step),
    down = mapAxis(height, dh, step);
  const result = out || big.output;
  for (let pass = 0; pass < passes; pass++) {
    // Guided feathering is posed with a binary mask. Handing the filter the
    // model's own ramp instead asks it to keep a softness that came from
    // upsampling rather than from the picture, and it answers with a halo at
    // about three quarters contrast. Where the picture's edge is genuinely
    // soft the fit stays soft either way, because it follows the guide.
    const decided = pass === 0 && prior === 'decision';
    const fed = pass > 0;
    // Build the reduced prior straight from the trimap, without a full-size
    // copy in between.
    small.input.fill(0);
    for (let y = 0; y < height; y++) {
      const cell = Math.min(dh - 1, Math.floor(y / step)) * dw;
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        const label = trimap[i];
        let value;
        if (label === FOREGROUND) value = 1;
        else if (label === BACKGROUND) value = 0;
        else {
          const coverage = fed ? big.previous[i] : alpha[i * stride + offset] / 255;
          value = decided ? (coverage >= 0.5 ? 1 : 0) : coverage;
        }
        small.input[cell + column[x]] += value;
      }
    }
    for (let k = 0; k < small.size; k++) small.input[k] /= small.counts[k];
    boxFilter(small.input, small.meanInput, dw, dh, inner, small.scratch);
    for (let i = 0; i < small.size; i++) small.temp[i] = small.guide[i] * small.input[i];
    boxFilter(small.temp, small.meanProduct, dw, dh, inner, small.scratch);
    for (let i = 0; i < small.size; i++) {
      const variance = small.meanSquare[i] - small.meanGuide[i] * small.meanGuide[i];
      const covariance = small.meanProduct[i] - small.meanGuide[i] * small.meanInput[i];
      small.slope[i] = covariance / (variance + epsilon);
      small.bias[i] = small.meanInput[i] - small.slope[i] * small.meanGuide[i];
    }
    boxFilter(small.slope, small.meanSlope, dw, dh, inner, small.scratch);
    boxFilter(small.bias, small.meanBias, dw, dh, inner, small.scratch);
    // Without an out array the last pass lands in the shared workspace, which
    // the next call overwrites. A caller that keeps two results supplies its own.
    const target = pass === passes - 1 ? result : big.previous;
    // The two coefficients are only interpolated where the answer is wanted.
    // Outside the band the trimap already decided, and a known pixel carries
    // no fit of its own.
    for (let y = 0; y < height; y++) {
      const y0 = down.index[y] * dw,
        y1 = down.next[y] * dw,
        fy = down.fraction[y];
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (trimap[i] !== UNKNOWN) {
          target[i] = trimap[i] === FOREGROUND ? 1 : 0;
          continue;
        }
        const x0 = across.index[x],
          x1 = across.next[x],
          fx = across.fraction[x];
        const w00 = (1 - fx) * (1 - fy),
          w10 = fx * (1 - fy),
          w01 = (1 - fx) * fy,
          w11 = fx * fy;
        const slope =
          w00 * small.meanSlope[y0 + x0] +
          w10 * small.meanSlope[y0 + x1] +
          w01 * small.meanSlope[y1 + x0] +
          w11 * small.meanSlope[y1 + x1];
        const bias =
          w00 * small.meanBias[y0 + x0] +
          w10 * small.meanBias[y0 + x1] +
          w01 * small.meanBias[y1 + x0] +
          w11 * small.meanBias[y1 + x1];
        const value = slope * big.guide[i] + bias;
        target[i] = value < 0 ? 0 : value > 1 ? 1 : value;
      }
    }
  }
  return result;
}

// image is the donor RGBA at working resolution; mask is the upsampled model
// alpha for the same box. Only the band is written, so a pixel the model was
// sure about keeps exactly the coverage the baseline gave it.
export function bandMatte(image, mask, scale, detail, detailWidth, detailHeight, options = {}) {
  const { width, height, data } = image;
  const { trimap, unknown, maxRadius } = synthesizeTrimap({
    alpha: mask,
    width,
    height,
    stride: 4,
    offset: 3,
    detail,
    detailWidth,
    detailHeight,
    scale,
    minRadius: Math.max(1.5, scale)
  });
  if (!unknown) return null;
  // A window about the width of the band lets one strand's own contrast
  // dominate its fit. Much larger and a whole hairline averages into one line.
  const radius = Math.max(2, Math.min(24, Math.round(0.75 * maxRadius)));
  const refined = guidedAlpha({
    pixels: data,
    alpha: mask,
    trimap,
    width,
    height,
    radius,
    epsilon: options.epsilon ?? 1e-4,
    prior: options.prior ?? 'decision',
    subsample: options.subsample ?? 4,
    passes: options.passes ?? 2
  });
  for (let i = 0; i < trimap.length; i++) {
    if (trimap[i] === UNKNOWN) mask[4 * i + 3] = 255 * refined[i];
  }
  return { radius, unknown, maxRadius, trimap };
}
