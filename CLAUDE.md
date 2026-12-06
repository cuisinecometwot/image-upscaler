# image-upscaler

Local CLI (`upscale`) that enlarges images to x2/x4/2K/4K and makes them sharper using Real-ESRGAN AI models, plus a Windows GUI (`gui/`, portable exe). Goal: a reliable personal tool for upscaling anime/illustration art.

## Product
- User: the owner only, on a Linux laptop (Intel HD 620 iGPU, 8 GB RAM, no NVIDIA). One-off utility per batch; no accounts, UI or deployment.
- Problem: small/soft images look blurry when enlarged.
- Solution: AI upscale (Real-ESRGAN via ncnn-vulkan on the iGPU) overshooting to a native scale, then exact Lanczos resize to target, optional unsharp mask.
- Targets: `xN` (N > 1) or `2k`/`4k` = long edge 2560/3840, aspect ratio kept.
- Default content: anime/illustration (`-m anime`); `anime-hq` (sharper, ~6x slower) and `photo` available.
- Non-commercial, English CLI.
- Web (test): static page on GitHub Pages (public repo accepted), anime model only, x2/x4, runs on the visitor's GPU via WebGPU; images never uploaded.
- Windows GUI: pick files/folder (or drag & drop) + output folder; only x2/x4 and Normal (`realesrgan-x4plus`) / Anime (`realesr-animevideov3`). Ships as one portable exe for testing on other machines; never overwrites outputs (`name_x2 (2).png`).

## Stack & architecture
- Python + uv, Pillow only; argparse CLI; ruff + pytest.
- Engine: `realesrgan-ncnn-vulkan` binary (Real-ESRGAN v0.2.5.0) installed by `upscale setup` into `~/.local/share/upscale` (override with `UPSCALE_HOME`). Not in git.
- `upscaler/domain/sizing.py`: pure target parsing + pass planning (unit tested). Everything else (`engine`, `imaging`, `installer`, `cli`) depends on it.
- Alpha is split off and Lanczos-resized; only RGB goes through the AI.
- GUI: Tauri v2 + React/Vite/TS in `gui/` (cargo workspace). `gui/core` = framework-free Rust crate (pipeline via `image` crate; `core/src/domain` pure std, unit tested); `gui/src-tauri` = commands/events only.
- GUI engine files live in `gui/engine/` (gitignored, `scripts/fetch-engine.sh`) and are embedded by `core/build.rs`, extracted to `%LOCALAPPDATA%\Upscaler\engine-v0.2.5.0` on first run.
- Web: `web/` = vanilla ES modules, no build step. ONNX Runtime Web (WebGPU build, also does CPU/wasm) + coi-serviceworker (threads on Pages), all fetched into gitignored `web/vendor` by `scripts/fetch-vendor.sh`. `web/domain/` (pure, `node --test`): `tiling.js` tile planning, `resample.js` Lanczos3 + preview box filter, `png.js` streaming PNG encoder.
- Web memory (phones crashed on big outputs): no full-size RGBA buffer is held. Tiles run one band (tile row) at a time (`planBands`); each finished band is streamed into the PNG encoder (`createPngEncoder`, `CompressionStream`, each IDAT its own Blob), the alpha resize (`createPlaneResizer`, per band) and the ≤1600px preview (`createBoxDownscaler`), then the band buffer is reused. x2 is Lanczos-resized per tile (x4 context covers the filter). JPG/WebP paint bands into one full-size canvas (capped at 16.7 MP on phones, the iOS canvas limit). Decode holds at most two full-size copies (bitmap closed before `getImageData`), alpha is kept as bytes, and per-tile float buffers are reused. ONNX Runtime runs in `web/inference-worker.js`, terminated after each image (WebAssembly memory never shrinks; `session.release()` frees nothing), so the model reloads every run (~1-2s); falls back to the main thread if the worker can't load (report shows `Runner`).
- Web input: file picker, drop (files, or an image dragged from another tab via its HTML/URL + `fetch`, which needs CORS) and paste.
- Web models: ONNX converted from the ncnn `.param/.bin` by `web/scripts/ncnn_to_onnx.py` (no PyTorch); fp32 + fp16 committed (~3.7 MB). Tiles use mirror padding with 10px context, which matches ncnn's output (max diff ~4/255).
- The exe is built only by GitHub Actions (`.github/workflows/windows-gui.yml`, windows-latest, `tauri build --no-bundle`); this laptop can't build it (no WebKitGTK; Rust is user-local in `~/.cargo`).

## Progress
- Done: v1 CLI — single/folder input, x2/x4/2k/4k, 3 models, alpha, png/jpg/webp, sharpen, skip-existing.
- Measured on HD 620 (1216x832 → 4K): anime ~23s, anime-hq ~136s.
- Done: Windows GUI (Tauri) — pipeline verified on Linux for all 4 mode/scale combos; Windows exe from CI.
- In progress: owner testing the exe on Windows.
- Done: web test page (`feature/web-upscaler`). Headless Chromium 131 on HD 620, 832x1109 → x4: WebGPU fp16 tile 256 = 17s AI (fp32 29s, native ncnn 23s, CPU/wasm ~5x slower than GPU).
- Done: web fixes (`fix/web-mobile-memory`): big-output crash on phones, drag from another tab. 1500x1000 → x4 PNG: encode 6s, 13.8 MB.
- Done: web SEO (`feature/web-seo`): keyword title/description ("free AI image upscaler online, no upload"), canonical, OG image (`web/og.png`), JSON-LD WebApplication, how-to + FAQ text, favicon, `web/sitemap.xml` (listed in the root robots.txt of the cuisinecometwot.github.io repo). Keep FAQ claims in sync with the app (e.g. the 80 MP limit).
- Done: web band streaming (`fix/web-streaming-bands`): 4000x3000 → x2 PNG in headless Chrome (mock model) ~200 MB less peak RSS than before, output pixel-identical.
- Done: web memory diagnostics (`feature/web-memory-diagnostics`): each step is saved to localStorage (`upscale:last-run`), so after a phone crash/reload the page says where the last run stopped; the Pages workflow stamps the commit hash into `BUILD` (shown under "This device"). Profiled peak (headless Chromium, 59 MP output) is at startup: ONNX Runtime session creation costs ~250 MB in the renderer regardless of image size.
- Done: phone crash after a finished run / on Download (owner's iPhone, 1693x953 x4, breadcrumb said "download tapped"): model moved to a worker freed after the run. Same-size image in headless Chromium: 8s after Done renderer 248-304 -> ~135 MB; first-tile peak ~45 MB higher (worker GC garbage).
- Next (web): deploy to Pages, test on Windows + Linux Chrome; then decide batch/zip, 2k/4k targets, React UI.
- Next: (ideas) parallel batch, face-restoration for photos, progress for long passes.
