// Streaming PNG encoder. canvas.toBlob needs a full-size canvas plus its own copy of the
// pixels, which is what crashed phones on big outputs; this compresses rows as they are
// fed in (band by band from the upscaler) and returns a Blob made of small chunks. Uses
// only web-standard globals (CompressionStream, Blob), which Node has too, so it is unit
// tested.

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(bytes, crc = 0xffffffff) {
  for (let i = 0; i < bytes.length; i++) crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  return crc;
}

function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, (crc32(out.subarray(4, 8 + data.length)) ^ 0xffffffff) >>> 0);
  return out;
}

const SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const ROWS_PER_WRITE = 32;

// Paeth filter on every row: a good size/speed trade-off for illustrations and photos.
// `cur`/`prev` are RGBA rows (4 bytes/px); prev is null for the first image row.
function filterRow(cur, prev, width, channels, out, o) {
  out[o] = 4;
  for (let x = 0; x < width; x++) {
    for (let c = 0; c < channels; c++) {
      const i = x * 4 + c;
      const a = x > 0 ? cur[i - 4] : 0;
      const b = prev ? prev[i] : 0;
      const d = x > 0 && prev ? prev[i - 4] : 0;
      const p = a + b - d;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - d);
      const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : d;
      out[o + 1 + x * channels + c] = cur[i] - pred;
    }
  }
}

// Incremental encoder: feed RGBA rows top to bottom with `addRows`, then `finish()`.
// The full image never has to exist in memory, only the rows of one call. Each IDAT
// chunk becomes its own small Blob right away, so the JS heap doesn't hold the whole
// compressed file twice (parts array + final Blob) at the end.
export function createPngEncoder(width, height, { alpha = true } = {}) {
  const channels = alpha ? 4 : 3;
  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr[8] = 8; // bit depth
  ihdr[9] = alpha ? 6 : 2; // colour type RGBA / RGB
  const parts = [new Blob([SIGNATURE, chunk("IHDR", ihdr)])];

  const stream = new CompressionStream("deflate"); // zlib format, as IDAT expects
  const reader = stream.readable.getReader();
  const reading = (async () => {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      parts.push(new Blob([chunk("IDAT", value)]));
    }
  })();

  const writer = stream.writable.getWriter();
  const stride = 1 + width * channels;
  const rowBytes = width * 4;
  const prev = new Uint8Array(rowBytes);
  let written = 0;

  return {
    // rgba holds `rows` rows of `width` RGBA pixels, starting at byte `start`.
    async addRows(rgba, rows, start = 0) {
      if (written + rows > height) throw new RangeError("more rows than the image height");
      for (let r0 = 0; r0 < rows; r0 += ROWS_PER_WRITE) {
        const n = Math.min(ROWS_PER_WRITE, rows - r0);
        const buf = new Uint8Array(n * stride);
        for (let r = 0; r < n; r++) {
          const off = start + (r0 + r) * rowBytes;
          const cur = rgba.subarray(off, off + rowBytes);
          filterRow(cur, written > 0 ? prev : null, width, channels, buf, r * stride);
          prev.set(cur);
          written++;
        }
        await writer.ready;
        writer.write(buf);
      }
    },
    async finish() {
      if (written !== height) throw new RangeError(`got ${written} of ${height} rows`);
      await writer.close();
      await reading;
      parts.push(new Blob([chunk("IEND", new Uint8Array(0))]));
      return new Blob(parts, { type: "image/png" });
    },
  };
}

// rgba: Uint8(Clamped)Array, 4 bytes per pixel. alpha=false writes RGB only (smaller file).
export async function encodePng(rgba, width, height, { alpha = true } = {}) {
  const enc = createPngEncoder(width, height, { alpha });
  await enc.addRows(rgba, height);
  return enc.finish();
}
