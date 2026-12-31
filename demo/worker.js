// Runs the model off the main thread, so that the page stays responsive.
import { SIZE, preprocess, postprocess, refine } from "./segment.js";

const MODEL = new URL("model/clothes.onnx", import.meta.url).href;
let ready = null, threads = 1;

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`The model could not be downloaded (error ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    postMessage({ type: "progress", got, total: Math.max(total, got) });
  }
  const all = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}

async function load() {
  const [ort, bytes] = await Promise.all([import("./ort/ort.wasm.min.mjs"), download(MODEL)]);
  postMessage({ type: "stage", text: "Starting the model" });
  ort.env.wasm.wasmPaths = new URL("ort/", import.meta.url).href;
  // threads need cross-origin isolation, which sw.js sets up
  threads = ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return async (x) => (await session.run({ image: new ort.Tensor("float32", x, [1, 3, SIZE, SIZE]) })).logits.data;
}

onmessage = async ({ data: { id, rgba, w, h } }) => {
  try {
    ready ??= load();
    const run = await ready;
    postMessage({ type: "stage", text: "Finding garments" });
    const t0 = performance.now();
    const { x, box } = preprocess(rgba, w, h);
    const logits = await run(x);
    const ms = Math.round(performance.now() - t0);
    const { labels, counts, alpha } = postprocess(logits, box, w, h);
    for (const c of Object.keys(alpha)) alpha[c] = refine(alpha[c], rgba, w, h);
    postMessage({ type: "result", id, labels, counts, alpha, ms, threads },
      [labels.buffer, ...Object.values(alpha).map((a) => a.buffer)]);
  } catch (e) {
    ready = null; // lets the next photo try again
    postMessage({ type: "error", id, text: e.message || String(e) });
  }
};
