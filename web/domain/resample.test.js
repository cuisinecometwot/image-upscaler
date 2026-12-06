import assert from "node:assert/strict";
import { test } from "node:test";

import {
  boxDownscale,
  createBoxDownscaler,
  createPlaneResizer,
  resizePlane,
} from "./resample.js";

test("resizePlane keeps a flat plane flat (weights are normalised)", () => {
  const src = new Float32Array(9 * 7).fill(0.6);
  for (const [dw, dh] of [
    [18, 14],
    [4, 3],
    [36, 28],
  ]) {
    const out = resizePlane(src, 9, 7, dw, dh);
    for (const v of out) assert.ok(Math.abs(v - 0.6) < 1e-5);
  }
});

test("resizePlane x2 downscale is shift-consistent, so tiles can be resized separately", () => {
  // A crop that starts on an even pixel resizes to the matching crop of the full result.
  const sw = 64,
    sh = 40;
  const src = Float32Array.from({ length: sw * sh }, (_, i) => Math.sin(i * 0.37) * 0.5 + 0.5);
  const full = resizePlane(src, sw, sh, sw / 2, sh / 2);
  const cx = 16,
    cy = 8,
    cw = 40,
    ch = 28; // crop in source pixels
  const crop = new Float32Array(cw * ch);
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) crop[y * cw + x] = src[(cy + y) * sw + cx + x];
  const part = resizePlane(crop, cw, ch, cw / 2, ch / 2);
  // Away from the crop border (Lanczos3 at x2 reaches 6 source = 3 output pixels).
  for (let y = 3; y < ch / 2 - 3; y++) {
    for (let x = 3; x < cw / 2 - 3; x++) {
      const a = part[y * (cw / 2) + x];
      const b = full[(cy / 2 + y) * (sw / 2) + cx / 2 + x];
      assert.ok(Math.abs(a - b) < 1e-5, `${x},${y}: ${a} vs ${b}`);
    }
  }
});

test("resizePlane writes into one channel of an interleaved buffer", () => {
  const out = new Uint8ClampedArray(4 * 4 * 4).fill(9);
  resizePlane(new Float32Array(4).fill(200), 2, 2, 4, 4, out, { stride: 4, offset: 3 });
  for (let i = 0; i < out.length; i++) assert.equal(out[i], i % 4 === 3 ? 200 : 9);
});

test("boxDownscale averages blocks and keeps partial edge blocks", () => {
  const rgba = new Uint8ClampedArray(3 * 1 * 4);
  rgba.set([0, 0, 0, 255, 100, 100, 100, 255, 50, 60, 70, 80]);
  const p = boxDownscale(rgba, 3, 1, 2);
  assert.deepEqual([p.width, p.height], [2, 1]);
  assert.deepEqual([...p.data], [50, 50, 50, 255, 50, 60, 70, 80]);
});

test("createPlaneResizer bands match a whole-plane resize", () => {
  const sw = 31,
    sh = 23;
  const src = Float32Array.from({ length: sw * sh }, (_, i) => Math.cos(i * 0.91) * 100 + 120);
  for (const [dw, dh] of [
    [62, 46],
    [124, 92],
  ]) {
    const full = resizePlane(src, sw, sh, dw, dh);
    const r = createPlaneResizer(src, sw, sh, dw, dh);
    const out = new Float32Array(dw * dh * 2).fill(-1);
    for (const [y0, y1] of [
      [0, 7],
      [7, 30],
      [30, dh],
    ]) {
      // Interleaved target with an offset, like the alpha channel of an RGBA band.
      const band = new Float32Array((y1 - y0) * dw * 2);
      r.rows(y0, y1, band, { stride: 2, offset: 1 });
      for (let i = 0; i < (y1 - y0) * dw; i++) out[(y0 * dw + i) * 2 + 1] = band[i * 2 + 1];
    }
    for (let i = 0; i < dw * dh; i++) assert.ok(Math.abs(out[i * 2 + 1] - full[i]) < 1e-4, `${i}`);
  }
});

test("createBoxDownscaler fed in row batches matches boxDownscale", () => {
  const w = 13,
    h = 11;
  const rgba = Uint8ClampedArray.from({ length: w * h * 4 }, (_, i) => (i * 37) % 256);
  const whole = boxDownscale(rgba, w, h, 4);
  const d = createBoxDownscaler(w, h, 4);
  d.addRows(rgba, 0, 5);
  // Offset start, like a band whose first rows were already emitted.
  const rest = new Uint8ClampedArray((h - 5 + 1) * w * 4);
  rest.set(rgba.subarray(5 * w * 4), w * 4);
  d.addRows(rest, 5, h - 5, w * 4);
  assert.deepEqual(d.finish(), whole);
});
