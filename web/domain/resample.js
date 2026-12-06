// Lanczos3 resampling on float planes, done in plain JS so large images never need a
// full-size canvas (phones crash or silently fail on those).

const A = 3;

function sinc(x) {
  if (x === 0) return 1;
  const p = Math.PI * x;
  return Math.sin(p) / p;
}

const lanczos = (x) => (x > -A && x < A ? sinc(x) * sinc(x / A) : 0);

// Per output index: first source index and normalised weights (edge indices clamped).
function axisWeights(srcSize, dstSize) {
  const ratio = srcSize / dstSize;
  const support = A * Math.max(ratio, 1);
  const taps = Math.ceil(support) * 2 + 1;
  const first = new Int32Array(dstSize);
  const weights = new Float32Array(dstSize * taps);
  const index = new Int32Array(dstSize * taps);
  const stretch = Math.max(ratio, 1);
  for (let i = 0; i < dstSize; i++) {
    const center = (i + 0.5) * ratio - 0.5;
    const start = Math.floor(center - support) + 1;
    first[i] = start;
    let sum = 0;
    for (let k = 0; k < taps; k++) {
      const w = lanczos((start + k - center) / stretch);
      weights[i * taps + k] = w;
      index[i * taps + k] = Math.min(Math.max(start + k, 0), srcSize - 1);
      sum += w;
    }
    for (let k = 0; k < taps; k++) weights[i * taps + k] /= sum;
  }
  return { taps, weights, index };
}

// Resizer for one float plane that produces output rows on demand, so a big target can
// be made band by band (only the source rows a band needs go through the horizontal pass).
// `rows(y0, y1, out, { stride, offset })` writes output rows [y0, y1) to
// `out[offset + ((y - y0) * dw + x) * stride]`.
export function createPlaneResizer(src, sw, sh, dw, dh) {
  const h = axisWeights(sw, dw);
  const v = axisWeights(sh, dh);
  return {
    rows(y0, y1, out, { stride = 1, offset = 0 } = {}) {
      let lo = sh,
        hi = -1;
      for (let i = y0 * v.taps; i < y1 * v.taps; i++) {
        lo = Math.min(lo, v.index[i]);
        hi = Math.max(hi, v.index[i]);
      }
      const mid = new Float32Array(dw * (hi - lo + 1));
      for (let y = lo; y <= hi; y++) {
        const row = y * sw;
        const m = (y - lo) * dw;
        for (let x = 0; x < dw; x++) {
          let acc = 0;
          const base = x * h.taps;
          for (let k = 0; k < h.taps; k++) {
            acc += src[row + h.index[base + k]] * h.weights[base + k];
          }
          mid[m + x] = acc;
        }
      }
      const result = out ?? new Float32Array(dw * (y1 - y0));
      for (let y = y0; y < y1; y++) {
        const base = y * v.taps;
        const o = (y - y0) * dw;
        for (let x = 0; x < dw; x++) {
          let acc = 0;
          for (let k = 0; k < v.taps; k++)
            acc += mid[(v.index[base + k] - lo) * dw + x] * v.weights[base + k];
          result[offset + (o + x) * stride] = acc;
        }
      }
      return result;
    },
  };
}

// Resizes a single-channel float plane. The result goes to `out[offset + i * stride]`,
// so it can be written straight into one channel of an RGBA buffer.
export function resizePlane(src, sw, sh, dw, dh, out, opts) {
  return createPlaneResizer(src, sw, sh, dw, dh).rows(0, dh, out, opts);
}

// Builds a small preview of an RGBA image fed top to bottom in row batches, averaging
// factor x factor blocks, so the full image is never needed at once.
export function createBoxDownscaler(w, h, factor) {
  const pw = Math.ceil(w / factor);
  const ph = Math.ceil(h / factor);
  // factor² * 255 stays far below 2^32 for any preview factor we use.
  const sums = new Uint32Array(pw * ph * 4);
  return {
    width: pw,
    height: ph,
    // rgba holds `rows` rows of width w, which are image rows y0.. ; starts at byte `start`.
    addRows(rgba, y0, rows, start = 0) {
      for (let r = 0; r < rows; r++) {
        const sRow = Math.floor((y0 + r) / factor) * pw * 4;
        let i = start + r * w * 4;
        for (let x = 0; x < w; x++, i += 4) {
          const o = sRow + Math.floor(x / factor) * 4;
          sums[o] += rgba[i];
          sums[o + 1] += rgba[i + 1];
          sums[o + 2] += rgba[i + 2];
          sums[o + 3] += rgba[i + 3];
        }
      }
    },
    finish() {
      const out = new Uint8ClampedArray(pw * ph * 4);
      for (let py = 0; py < ph; py++) {
        const bh = Math.min((py + 1) * factor, h) - py * factor;
        for (let px = 0; px < pw; px++) {
          const n = bh * (Math.min((px + 1) * factor, w) - px * factor);
          const o = (py * pw + px) * 4;
          for (let c = 0; c < 4; c++) out[o + c] = sums[o + c] / n;
        }
      }
      return { data: out, width: pw, height: ph };
    },
  };
}

// Small preview of an RGBA buffer by averaging factor x factor blocks.
export function boxDownscale(rgba, w, h, factor) {
  const d = createBoxDownscaler(w, h, factor);
  d.addRows(rgba, 0, h);
  return d.finish();
}
