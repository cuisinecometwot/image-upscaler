// Runs ONNX Runtime off the page so all of it (WebAssembly memory, which never shrinks,
// compiled code, GPU buffers) can be freed by terminating this worker after each image.
// Phones were killed after a finished run, while that memory was still held.
import * as ort from "./vendor/ort.webgpu.min.mjs";

let session = null;

async function load({ modelUrl, backend, wasmPaths, numThreads }) {
  if (backend === "webgpu" && !navigator.gpu) throw new Error("no WebGPU in workers");
  ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = numThreads;
  ort.env.webgpu.powerPreference = "high-performance";
  session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: [backend],
    graphOptimizationLevel: "all",
  });
}

async function run({ input, dims }) {
  const tensor = new ort.Tensor("float32", input, dims);
  const { output } = await session.run({ input: tensor });
  let y = output.data;
  // Only a buffer the result owns outright can be transferred back.
  if (!(y.buffer instanceof ArrayBuffer) || y.byteLength !== y.buffer.byteLength) y = y.slice();
  tensor.dispose();
  output.dispose();
  // The input buffer goes back too, so the page can reuse it for the next tile.
  postMessage({ ok: true, input, output: y }, [input.buffer, y.buffer]);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load(data);
      postMessage({ ok: true });
    } else {
      await run(data);
    }
  } catch (e) {
    postMessage({ ok: false, error: e?.message ?? String(e) });
  }
};
