import * as ort from "./vendor/ort.webgpu.min.mjs";
import { createPngEncoder } from "./domain/png.js";
import { createBoxDownscaler, createPlaneResizer, resizePlane } from "./domain/resample.js";
import { MODEL_SCALE, mirrorIndex, planBands, planTiles, targetSize } from "./domain/tiling.js";

const MODEL_URLS = {
  fp32: new URL("./models/realesr-animevideov3-x4.onnx", import.meta.url).href,
  // Same weights stored/computed in half precision; float32 in/out so the pipeline is unchanged.
  fp16: new URL("./models/realesr-animevideov3-x4-fp16.onnx", import.meta.url).href,
};
// Output is made and encoded one band of tile rows at a time, so no full-size RGBA buffer
// exists; what grows with the output is the encoded file itself (PNG Blob).
const MAX_OUTPUT_PIXELS = 80e6;
// iOS Safari won't allocate a canvas over 16.7 MP (JPG/WebP need one full-size canvas).
const MOBILE_CANVAS_MAX_PIXELS = 16777216;
const IS_MOBILE =
  navigator.userAgentData?.mobile ??
  (/iPhone|iPad|iPod|Android/i.test(navigator.userAgent) ||
    (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1));
const WEBP_MAX_EDGE = 16383;
const PREVIEW_MAX_EDGE = 1600;
// Replaced with the commit hash by the Pages workflow, so a phone can tell which build it runs.
const BUILD = "dev";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(navigator.hardwareConcurrency || 4, 8)
  : 1;
ort.env.webgpu.powerPreference = "high-performance";

const $ = (id) => document.getElementById(id);
const ui = {
  env: $("env-list"),
  drop: $("drop"),
  dropText: $("drop-text"),
  file: $("file"),
  scale: $("scale"),
  backend: $("backend"),
  precision: $("precision"),
  tile: $("tile"),
  format: $("format"),
  run: $("run"),
  cancel: $("cancel"),
  progress: $("progress"),
  status: $("status"),
  reportCard: $("report-card"),
  report: $("report"),
  copy: $("copy"),
  resultCard: $("result-card"),
  download: $("download"),
  result: $("result"),
};

const state = {
  file: null,
  sessions: new Map(),
  env: {},
  cancelled: false,
  resultUrl: null,
  previewUrl: null,
};

// ---------- environment ----------

async function detectEnv() {
  const env = { webgpu: false, gpu: "-", f16: false };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        const info = adapter.info || {};
        env.webgpu = true;
        env.gpu =
          [info.vendor, info.architecture, info.device, info.description]
            .filter(Boolean)
            .join(" / ") || "unknown";
        env.f16 = adapter.features.has("shader-f16");
      }
    } catch (e) {
      env.gpu = `adapter error: ${e.message}`;
    }
  }
  env.isolated = self.crossOriginIsolated;
  env.threads = ort.env.wasm.numThreads;
  env.ua = navigator.userAgent;
  state.env = env;

  const row = (k, v, cls = "") => `<dt>${k}</dt><dd class="${cls}">${v}</dd>`;
  ui.env.innerHTML =
    row(
      "WebGPU",
      env.webgpu ? "available" : "not available — CPU only (slow)",
      env.webgpu ? "good" : "bad",
    ) +
    row("GPU", env.gpu) +
    row("shader-f16", env.f16 ? "yes" : "no") +
    row("CPU threads", `${env.threads}${env.isolated ? "" : " (not cross-origin isolated)"}`) +
    row("Browser", env.ua) +
    row("Build", BUILD);
  if (!env.webgpu) ui.backend.value = "wasm";
  if (!env.f16) ui.precision.value = "fp32";
}

// ---------- file input ----------

const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|avif)$/i;

function isImage(file) {
  // Some OS/browser combos give dropped files an empty type.
  return file.type ? file.type.startsWith("image/") : IMAGE_EXT.test(file.name);
}

function setFile(file) {
  if (!file) return;
  if (!isImage(file)) {
    ui.status.textContent = `Not an image: ${file.name || file.type}`;
    return;
  }
  state.file = file;
  ui.dropText.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
  ui.status.textContent = "";
  ui.run.disabled = false;
}

// An image dragged from another tab usually arrives as HTML/URL, not as a file.
// Must run synchronously in the drop handler: dataTransfer is emptied afterwards.
function droppedUrl(dt) {
  const uriList = dt
    .getData("text/uri-list")
    .split(/\r?\n/)
    .find((l) => l && !l.startsWith("#"));
  // Prefer the <img> itself: for a linked image the uri-list is the link target.
  const html = dt.getData("text/html");
  const src = html && new DOMParser().parseFromString(html, "text/html").querySelector("img[src]");
  if (src) return new URL(src.getAttribute("src"), uriList || location.href).href;
  if (uriList) return uriList;
  const text = dt.getData("text/plain").trim();
  return /^(https?:|data:image\/)/.test(text) ? text : null;
}

async function fileFromUrl(url) {
  let blob;
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    blob = await res.blob();
  } catch {
    // Almost always CORS: the other site doesn't let pages read its images.
    throw new Error(
      "That site doesn't allow reading the image from here. Copy the image and paste it (Ctrl+V), or save it and drop the file.",
    );
  }
  const name = url.startsWith("data:")
    ? "image"
    : decodeURIComponent(new URL(url).pathname.split("/").pop() || "image");
  return new File([blob], name, { type: blob.type });
}

ui.file.addEventListener("change", () => setFile(ui.file.files[0]));
for (const ev of ["dragenter", "dragover"]) {
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    ui.drop.classList.add("over");
  });
}
for (const ev of ["dragleave", "drop"]) {
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    ui.drop.classList.remove("over");
  });
}
document.addEventListener("drop", async (e) => {
  const file = e.dataTransfer.files[0];
  if (file) return setFile(file);
  const url = droppedUrl(e.dataTransfer);
  if (!url) return;
  ui.status.textContent = "Fetching dropped image…";
  try {
    setFile(await fileFromUrl(url));
  } catch (err) {
    ui.status.textContent = err.message;
  }
});
document.addEventListener("paste", (e) => {
  const file = [...e.clipboardData.files].find(isImage);
  if (file) setFile(file);
});

// ---------- last-run breadcrumb ----------

// A phone that runs out of memory kills the tab without any error, so each step is saved
// before it starts; after the reload the page can say where the last run died.
const CRUMB_KEY = "upscale:last-run";
const FINISHED_STEPS = new Set(["done", "failed", "cancelled"]);
let lastRun = {};

function crumb(step, extra) {
  lastRun = { ...lastRun, ...extra, step, at: Date.now() };
  try {
    localStorage.setItem(CRUMB_KEY, JSON.stringify(lastRun));
  } catch {
    // Storage blocked (private mode etc.): the run itself must not fail over it.
  }
}

function showUnfinishedRun() {
  let c = null;
  try {
    c = JSON.parse(localStorage.getItem(CRUMB_KEY));
  } catch {}
  if (!c?.step || FINISHED_STEPS.has(c.step)) return;
  const min = Math.round((Date.now() - c.at) / 60000);
  const when = min < 1 ? "just now" : `${min} min ago`;
  ui.status.textContent =
    `The last run (${when}) didn't finish: the page reloaded, most likely because ` +
    `the browser ran out of memory. ${c.job}${c.size ? `, ${c.size}` : ""}. ` +
    `Stopped at: ${c.step}. Build ${c.build}.`;
}

// ---------- pipeline ----------

// The model runs in a worker that is terminated after each image: ONNX Runtime holds
// ~100+ MB (WebAssembly memory never shrinks) that phones need back for showing and
// saving the result. Costs a model load (~1-2s) per run.
async function createWorkerRunner(backend, precision) {
  const worker = new Worker(new URL("./inference-worker.js", import.meta.url), {
    type: "module",
  });
  let pending = null;
  const call = (msg, transfer) =>
    new Promise((resolve, reject) => {
      pending = { resolve, reject };
      worker.postMessage(msg, transfer);
    });
  worker.onmessage = ({ data }) => {
    const p = pending;
    pending = null;
    if (data.ok) p?.resolve(data);
    else p?.reject(new Error(data.error));
  };
  worker.onerror = (e) => {
    e.preventDefault();
    pending?.reject(new Error(e.message || "inference worker failed to start"));
    pending = null;
  };
  try {
    await call({
      type: "load",
      modelUrl: MODEL_URLS[precision],
      backend,
      wasmPaths: ort.env.wasm.wasmPaths,
      // The GPU backend does not use the CPU thread pool; each pool thread is a nested worker.
      numThreads: backend === "webgpu" ? 1 : ort.env.wasm.numThreads,
    });
  } catch (e) {
    worker.terminate();
    throw e;
  }
  return {
    kind: "worker",
    async run(input, dims) {
      const r = await call({ type: "run", input, dims }, [input.buffer]);
      // The input buffer was transferred away and back; keep reusing it.
      scratch.set("input", new Float32Array(r.input.buffer));
      return r.output;
    },
    dispose: () => worker.terminate(),
  };
}

// Fallback when the worker can't run the model (e.g. a browser without WebGPU in workers).
// This session stays loaded for the page's lifetime.
async function createMainRunner(backend, precision) {
  const key = `${backend}/${precision}`;
  if (!state.sessions.has(key)) {
    const session = await ort.InferenceSession.create(MODEL_URLS[precision], {
      executionProviders: [backend],
      graphOptimizationLevel: "all",
    });
    state.sessions.set(key, session);
  }
  const session = state.sessions.get(key);
  return {
    kind: "main thread",
    async run(input, dims) {
      const tensor = new ort.Tensor("float32", input, dims);
      const { output } = await session.run({ input: tensor });
      const y = output.data;
      tensor.dispose();
      output.dispose();
      return y;
    },
    dispose() {},
  };
}

async function createRunner(backend, precision) {
  try {
    return await createWorkerRunner(backend, precision);
  } catch (e) {
    console.warn("Worker runner failed, using the main thread:", e);
    const runner = await createMainRunner(backend, precision);
    runner.kind += ` (worker failed: ${e.message})`;
    return runner;
  }
}

function readPixels(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const { width, height } = bitmap;
  // Free the decoded bitmap before getImageData copies the canvas: two full-size copies
  // exist at once instead of three.
  bitmap.close();
  const data = ctx.getImageData(0, 0, width, height).data;
  // Give the backing store back now instead of whenever GC runs.
  canvas.width = canvas.height = 0;
  return data;
}

function hasAlpha(px) {
  for (let i = 3; i < px.length; i += 4) if (px[i] < 255) return true;
  return false;
}

// Tiles are (nearly) all the same size, so their float buffers are reused instead of
// leaving several MB of garbage per tile for the GC to catch up with.
const scratch = new Map();
function scratchBuffer(name, length) {
  let buf = scratch.get(name);
  if (!buf || buf.length < length) scratch.set(name, (buf = new Float32Array(length)));
  return buf.subarray(0, length);
}

// Builds the CHW float input for one tile; out-of-image context is mirrored like ncnn does.
// Returns a view of a reused buffer, so it must be run before the next tile is built.
function tileInput(px, W, H, t) {
  const plane = t.inW * t.inH;
  const data = scratchBuffer("input", 3 * plane);
  const cols = Int32Array.from({ length: t.inW }, (_, c) => mirrorIndex(t.inX + c, W));
  for (let r = 0; r < t.inH; r++) {
    const rowBase = mirrorIndex(t.inY + r, H) * W;
    for (let c = 0; c < t.inW; c++) {
      const s = (rowBase + cols[c]) * 4;
      const o = r * t.inW + c;
      data[o] = px[s] / 255;
      data[plane + o] = px[s + 1] / 255;
      data[2 * plane + o] = px[s + 2] / 255;
    }
  }
  return data;
}

// Copies the tile's centre (context cropped off) into the band's RGBA buffer, whose first
// row is output row bandY * scale. For x2 the tile is Lanczos-resized first; the 40px of
// x4 context covers the filter's reach, so tiles join without seams.
function writeTile(out, OW, y, t, scale, bandY) {
  const mw = t.inW * MODEL_SCALE;
  const mh = t.inH * MODEL_SCALE;
  let planes = [0, 1, 2].map((c) => y.subarray(c * mw * mh, (c + 1) * mw * mh));
  let pw = mw;
  if (scale !== MODEL_SCALE) {
    pw = t.inW * scale;
    const size = pw * t.inH * scale;
    planes = planes.map((p, c) =>
      resizePlane(p, mw, mh, pw, t.inH * scale, scratchBuffer(`plane${c}`, size)),
    );
  }
  const [R, G, B] = planes;
  const offX = (t.x - t.inX) * scale;
  const offY = (t.y - t.inY) * scale;
  for (let r = 0; r < t.h * scale; r++) {
    const srcRow = (r + offY) * pw + offX;
    let d = (((t.y - bandY) * scale + r) * OW + t.x * scale) * 4;
    for (let c = 0; c < t.w * scale; c++, d += 4) {
      const s = srcRow + c;
      // Uint8ClampedArray clamps and rounds for us.
      out[d] = R[s] * 255;
      out[d + 1] = G[s] * 255;
      out[d + 2] = B[s] * 255;
      out[d + 3] = 255;
    }
  }
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((res) => canvas.toBlob(res, type, quality));
}

// Where finished output rows go: the streaming PNG encoder, or (JPG/WebP, which have no
// streaming encoder here) one full-size canvas that rows are painted into band by band.
function createSink(format, w, h, alpha) {
  if (format === "image/png") return createPngEncoder(w, h, { alpha });
  const canvas = makeCanvas(w, h);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error(`This browser can't make a ${w}x${h} canvas. Choose PNG.`);
  let y = 0;
  return {
    async addRows(rgba, rows, start = 0) {
      const data = new Uint8ClampedArray(rgba.buffer, rgba.byteOffset + start, rows * w * 4);
      ctx.putImageData(new ImageData(data, w, rows), 0, y);
      y += rows;
    },
    async finish() {
      const blob = await canvasToBlob(canvas, format, 0.95);
      // Give the backing store back now; Safari otherwise keeps it until GC.
      canvas.width = canvas.height = 0;
      if (!blob || blob.type !== format) {
        throw new Error(
          `This browser can't encode a ${w}x${h} ${format.slice(6).toUpperCase()}. Choose PNG.`,
        );
      }
      return blob;
    },
  };
}

// Showing the full result in an <img> means decoding it again at full size, which is
// enough to kill a phone tab; show a small preview instead (Download has the full file).
function previewToBlob(p) {
  const canvas = makeCanvas(p.width, p.height);
  canvas.getContext("2d").putImageData(new ImageData(p.data, p.width, p.height), 0, 0);
  return canvasToBlob(canvas, "image/png");
}

async function upscale(file, { scale, backend, precision, tileSize, format }, onProgress) {
  const times = { inference: 0, resize: 0, encode: 0 };
  let t0 = performance.now();
  crumb("decoding image");
  const bitmap = await createImageBitmap(file);
  const W = bitmap.width,
    H = bitmap.height;
  const target = targetSize(W, H, scale);
  const OW = target.width,
    OH = target.height;
  crumb("reading pixels", { size: `${W}x${H} -> ${OW}x${OH}` });
  if (OW * OH > MAX_OUTPUT_PIXELS) {
    bitmap.close();
    throw new Error(`Image too large for this test page (${W}x${H} -> ${OW}x${OH}).`);
  }
  if (format === "image/webp" && Math.max(OW, OH) > WEBP_MAX_EDGE) {
    bitmap.close();
    throw new Error(`WebP is limited to ${WEBP_MAX_EDGE}px per side (${OW}x${OH}). Choose PNG.`);
  }
  if (format !== "image/png" && IS_MOBILE && OW * OH > MOBILE_CANVAS_MAX_PIXELS) {
    bitmap.close();
    const limit = (MOBILE_CANVAS_MAX_PIXELS / 1e6).toFixed(1);
    throw new Error(`On phones JPG/WebP are limited to ${limit} MP (${OW}x${OH}). Choose PNG.`);
  }
  const px = readPixels(bitmap);
  const alpha = hasAlpha(px);
  let alphaResizer = null;
  if (alpha) {
    // Alpha skips the AI: it is Lanczos-resized on its own, band by band. Bytes, not
    // floats: the resizer reads any typed array and this plane lives for the whole run.
    const a = new Uint8Array(W * H);
    for (let i = 0; i < a.length; i++) a[i] = px[i * 4 + 3];
    alphaResizer = createPlaneResizer(a, W, H, OW, OH);
  }
  times.decode = performance.now() - t0;

  onProgress(0, "Loading model…");
  crumb("loading model");
  t0 = performance.now();
  const runner = await createRunner(backend, precision);
  times.modelLoad = performance.now() - t0;
  times.runner = runner.kind;

  const tiles = planTiles(W, H, tileSize);
  const bands = planBands(tiles);
  const sink = createSink(format, OW, OH, alpha);
  const previewFactor = Math.max(1, Math.ceil(Math.max(OW, OH) / PREVIEW_MAX_EDGE));
  const preview = createBoxDownscaler(OW, OH, previewFactor);
  // One band of output rows: the only full-width output buffer, reused for every band.
  const band = new Uint8ClampedArray(OW * bands[0].h * scale * 4);
  const tileMs = [];
  let n = 0;
  try {
    for (const [bi, b] of bands.entries()) {
      t0 = performance.now();
      for (const t of b.tiles) {
        if (state.cancelled) throw new Error("Cancelled.");
        crumb(`AI tile ${n + 1}/${tiles.length}`);
        const ts = performance.now();
        const input = tileInput(px, W, H, t);
        const output = await runner.run(input, [1, 3, t.inH, t.inW]);
        writeTile(band, OW, output, t, scale, b.y);
        tileMs.push(performance.now() - ts);
        n++;
        const avg =
          tileMs.length > 1
            ? tileMs.slice(1).reduce((a, c) => a + c, 0) / (tileMs.length - 1)
            : tileMs[0];
        const eta = Math.round((avg * (tiles.length - n)) / 1000);
        onProgress(n / tiles.length, `AI pass: tile ${n}/${tiles.length} · ~${eta}s left`);
      }
      times.inference += performance.now() - t0;

      // Only the rows this band adds (the last band overlaps the previous one).
      const y0 = b.fromY * scale;
      const y1 = (b.y + b.h) * scale;
      const start = (y0 - b.y * scale) * OW * 4;
      crumb(`encoding band ${bi + 1}/${bands.length}`);
      t0 = performance.now();
      if (alphaResizer) alphaResizer.rows(y0, y1, band, { stride: 4, offset: start + 3 });
      times.resize += performance.now() - t0;
      t0 = performance.now();
      await sink.addRows(band, y1 - y0, start);
      preview.addRows(band, y0, y1 - y0, start);
      times.encode += performance.now() - t0;
    }
  } finally {
    // Free the model before finishing and showing the result, not on the next run.
    crumb("freeing model");
    runner.dispose();
    scratch.clear();
  }

  onProgress(1, "Finishing file…");
  crumb("finishing file");
  t0 = performance.now();
  const blob = await sink.finish();
  times.encode += performance.now() - t0;
  crumb("making preview");
  const previewBlob = await previewToBlob(preview.finish());

  return { blob, preview: previewBlob, W, H, target, tiles, tileMs, times, alpha };
}

// ---------- report ----------

function report(r, opts) {
  const s = (ms) => `${(ms / 1000).toFixed(2)}s`;
  const rest = r.tileMs.slice(1);
  const avg = rest.length ? rest.reduce((a, b) => a + b, 0) / rest.length : r.tileMs[0];
  const total = r.times.decode + r.times.inference + r.times.resize + r.times.encode;
  const e = state.env;
  return [
    `Input        ${r.W}x${r.H}${r.alpha ? " (alpha)" : ""} -> ${r.target.width}x${r.target.height} (x${opts.scale})`,
    `Backend      ${opts.backend} ${opts.precision}${opts.backend === "wasm" ? ` (${e.threads} threads)` : ""}`,
    `GPU          ${e.gpu}`,
    `Tiles        ${r.tiles.length} x ${r.tiles[0].inW}x${r.tiles[0].inH} input`,
    `Runner       ${r.times.runner}`,
    `Model load   ${s(r.times.modelLoad)}${r.times.runner === "worker" ? "  (every run: freed afterwards)" : ""}`,
    `First tile   ${s(r.tileMs[0])}  (includes shader compile)`,
    `Avg tile     ${s(avg)}`,
    `AI pass      ${s(r.times.inference)}`,
    `Resize       ${s(r.times.resize)}`,
    `Encode       ${s(r.times.encode)}  (${opts.format}, ${(r.blob.size / 1e6).toFixed(1)} MB)`,
    `Total        ${s(total)}  (excluding model load)`,
    `Browser      ${e.ua}`,
  ].join("\n");
}

// ---------- run ----------

ui.run.addEventListener("click", async () => {
  const opts = {
    scale: Number(ui.scale.value),
    backend: ui.backend.value,
    // fp16 math needs the GPU shader-f16 feature; the CPU backend would just emulate it slowly.
    precision: ui.backend.value === "webgpu" && state.env.f16 ? ui.precision.value : "fp32",
    tileSize: Number(ui.tile.value),
    format: ui.format.value,
  };
  state.cancelled = false;
  ui.run.disabled = true;
  ui.cancel.hidden = false;
  ui.progress.hidden = false;
  ui.progress.value = 0;
  lastRun = {};
  const fmt = opts.format.slice(6).toUpperCase();
  const kb = state.file.size / 1024;
  const fileSize = kb < 1024 ? `${kb.toFixed(0)} KB` : `${(kb / 1024).toFixed(1)} MB`;
  crumb("starting", {
    build: BUILD,
    job: `x${opts.scale} ${fmt}, ${opts.backend} ${opts.precision}, tile ${opts.tileSize}, ${fileSize} file`,
  });
  try {
    const r = await upscale(state.file, opts, (p, msg) => {
      ui.progress.value = p;
      ui.status.textContent = msg;
    });
    ui.report.textContent = report(r, opts);
    ui.reportCard.hidden = false;
    for (const url of [state.resultUrl, state.previewUrl]) if (url) URL.revokeObjectURL(url);
    state.resultUrl = URL.createObjectURL(r.blob);
    state.previewUrl = URL.createObjectURL(r.preview);
    const ext = { "image/png": "png", "image/webp": "webp", "image/jpeg": "jpg" }[opts.format];
    ui.download.href = state.resultUrl;
    ui.download.textContent = `Download (${(r.blob.size / 1e6).toFixed(1)} MB)`;
    ui.result.src = state.previewUrl;
    ui.download.download = `${state.file.name.replace(/\.[^.]+$/, "")}_x${opts.scale}.${ext}`;
    ui.resultCard.hidden = false;
    crumb("showing preview");
    await ui.result.decode().catch(() => {});
    crumb("done");
    ui.status.textContent = `Done in ${(r.times.inference / 1000).toFixed(1)}s AI time.`;
  } catch (e) {
    crumb(state.cancelled ? "cancelled" : "failed");
    console.error(e);
    const hint =
      opts.backend === "webgpu" && !state.cancelled
        ? " Try the CPU backend or a smaller tile size."
        : "";
    ui.status.textContent = `Error: ${e.message}${hint}`;
  } finally {
    ui.run.disabled = false;
    ui.cancel.hidden = true;
    ui.progress.hidden = true;
  }
});

ui.cancel.addEventListener("click", () => {
  state.cancelled = true;
});
ui.copy.addEventListener("click", () => navigator.clipboard.writeText(ui.report.textContent));
// iOS may open or decode the full-size file on download; if that kills the tab, the
// breadcrumb says so. No event says when a download finished, so assume it did after 15s.
ui.download.addEventListener("click", () => {
  crumb("download tapped");
  setTimeout(() => lastRun.step === "download tapped" && crumb("done"), 15000);
});

showUnfinishedRun();
detectEnv();
