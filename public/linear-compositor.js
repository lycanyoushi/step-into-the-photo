// Alpha compositing in linear light.
//
// Canvas 2D blends in the sRGB values it stores, so `over` is computed on
// numbers that are roughly the 1/2.2 power of the light they stand for. The
// result is too dark, by an amount that grows with the contrast the matte is
// straddling: 60 levels out of 255 for a half-covered pixel between white and
// black, 73 at the worst combination, about 18 across a lit face against a
// dark interior, and only a few across a low-contrast edge. So it is close to
// invisible on an opaque body and worst exactly where a matte is doing its
// most delicate work, which is the dark seam along hair and glasses.
//
// Coverage is a geometric fraction of a pixel, so the physically meaningful
// sum is of light, not of encoded values: decode to linear, premultiply,
// composite, then encode once at the end.
//
// The transfer functions and the CPU reference are exported so the arithmetic
// can be checked without a GPU; see tests/test_linear_compositor.mjs.

export function srgbToLinear(value) {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

export function linearToSrgb(value) {
  const v = Math.min(1, Math.max(0, value));
  return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
}

// Source over destination for straight-alpha colours in 0..1, the reference
// the shader implements. Returns straight alpha as well.
export function compositeOver(source, destination) {
  const [sr, sg, sb, sa] = source;
  const [dr, dg, db, da] = destination;
  const alpha = sa + da * (1 - sa);
  if (alpha <= 0) return [0, 0, 0, 0];
  const channel = (s, d) => {
    const light = srgbToLinear(s) * sa + srgbToLinear(d) * da * (1 - sa);
    return linearToSrgb(light / alpha);
  };
  return [channel(sr, dr), channel(sg, dg), channel(sb, db), alpha];
}

// The same operation done the way Canvas 2D does it, kept so the tests can
// state the size of the error rather than assert that a difference exists.
export function compositeOverSrgb(source, destination) {
  const [sr, sg, sb, sa] = source;
  const [dr, dg, db, da] = destination;
  const alpha = sa + da * (1 - sa);
  if (alpha <= 0) return [0, 0, 0, 0];
  const channel = (s, d) => (s * sa + d * da * (1 - sa)) / alpha;
  return [channel(sr, dr), channel(sg, dg), channel(sb, db), alpha];
}

const VERTEX = `#version 300 es
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  // Canvas rows run downward, texture rows upward.
  vUV = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uPlate;
uniform sampler2D uVisitor;
uniform sampler2D uForeground;
uniform bool uHasVisitor;
uniform bool uHasForeground;

vec3 toLinear(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 toSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

// Straight alpha in, linear premultiplied out.
vec4 layer(sampler2D source, vec2 uv) {
  vec4 texel = texture(source, uv);
  return vec4(toLinear(texel.rgb) * texel.a, texel.a);
}

void main() {
  vec4 acc = vec4(toLinear(texture(uPlate, vUV).rgb), 1.0);
  if (uHasVisitor) {
    vec4 src = layer(uVisitor, vUV);
    acc = src + acc * (1.0 - src.a);
  }
  if (uHasForeground) {
    vec4 src = layer(uForeground, vUV);
    acc = src + acc * (1.0 - src.a);
  }
  // The plate is opaque, so accumulated alpha is 1 and no unpremultiply is needed.
  fragColor = vec4(toSrgb(acc.rgb), 1.0);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error('Linear compositor shader failed to compile: ' + log);
  }
  return shader;
}

export class LinearCompositor {
  // Feature detection is deliberately a probe rather than a capability string,
  // because a context can be refused for reasons unrelated to WebGL support.
  static get supported() {
    if (LinearCompositor._supported === undefined) {
      try {
        const probe = document.createElement('canvas');
        LinearCompositor._supported = Boolean(probe.getContext('webgl2'));
      } catch {
        LinearCompositor._supported = false;
      }
    }
    return LinearCompositor._supported;
  }

  constructor() {
    this.canvas = document.createElement('canvas');
    // The result is read back by drawImage, so nothing needs to survive a
    // frame boundary and the browser is free to discard the drawing buffer.
    this.gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false
    });
    if (!this.gl) throw new Error('WebGL2 is unavailable.');
    const gl = this.gl;
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error('Linear compositor failed to link: ' + gl.getProgramInfoLog(program));
    }
    this.program = program;
    gl.useProgram(program);
    this.uniforms = {
      hasVisitor: gl.getUniformLocation(program, 'uHasVisitor'),
      hasForeground: gl.getUniformLocation(program, 'uHasForeground')
    };
    gl.uniform1i(gl.getUniformLocation(program, 'uPlate'), 0);
    gl.uniform1i(gl.getUniformLocation(program, 'uVisitor'), 1);
    gl.uniform1i(gl.getUniformLocation(program, 'uForeground'), 2);
    this.vao = gl.createVertexArray();
    this.slots = [0, 1, 2].map((unit) => this.makeTexture(unit));
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  }

  makeTexture(unit) {
    const gl = this.gl;
    const texture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    // Everything is sampled one to one, so nearest costs nothing and avoids
    // bleeding a neighbouring texel across the edge of a cleared region.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return { texture, unit, token: null };
  }

  resize(width, height) {
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      // A resized texture no longer matches whatever token it was given.
      for (const slot of this.slots) slot.token = null;
    }
    this.gl.viewport(0, 0, width, height);
  }

  // token lets an unchanged plate or foreground skip the upload. Pass null to
  // force one; pass a stable value while the source is known not to change.
  upload(index, source, token) {
    const gl = this.gl;
    const slot = this.slots[index];
    if (!source) {
      slot.token = null;
      return false;
    }
    if (token !== null && token !== undefined && token === slot.token) return true;
    gl.activeTexture(gl.TEXTURE0 + slot.unit);
    gl.bindTexture(gl.TEXTURE_2D, slot.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    slot.token = token ?? null;
    return true;
  }

  // plate must be opaque and cover the frame. visitor and foreground may be
  // null. Writes the composite into the 2D context, replacing its contents.
  compose(context, { plate, plateToken, visitor, foreground, foregroundToken }) {
    const { width, height } = context.canvas;
    this.resize(width, height);
    const gl = this.gl;
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    this.upload(0, plate, plateToken);
    const hasVisitor = this.upload(1, visitor, null);
    const hasForeground = this.upload(2, foreground, foregroundToken);
    gl.uniform1i(this.uniforms.hasVisitor, hasVisitor ? 1 : 0);
    gl.uniform1i(this.uniforms.hasForeground, hasForeground ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const previous = context.globalCompositeOperation;
    context.globalCompositeOperation = 'copy';
    context.drawImage(this.canvas, 0, 0);
    context.globalCompositeOperation = previous;
  }

  dispose() {
    const gl = this.gl;
    for (const slot of this.slots) gl.deleteTexture(slot.texture);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
    this.slots = [];
  }
}
