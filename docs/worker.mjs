// Runs espeak-ng and the model off the main thread, so the page never freezes.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ESPEAK = "https://cdn.jsdelivr.net/npm/espeak-ng@1.0.2/dist/";
const MAX_WORDS = 30;

async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = Number(r.headers.get("content-length"));
  const parts = [];
  let loaded = 0;
  const reader = r.body.getReader();
  for (let part; !(part = await reader.read()).done; ) {
    parts.push(part.value);
    loaded += part.value.length;
    // content-length is the compressed size when the server gzips.
    if (total) postMessage({ progress: Math.min(1, loaded / total) });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
const model = download("model/tutur.onnx");

const [ort, { default: ESpeakNg }, { makeG2P, phonemeIds }] = await Promise.all([
  import(ORT + "ort.wasm.min.mjs"),
  import(ESPEAK + "espeak-ng.js"),
  import("./g2p.mjs"),
]);
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
// espeak-ng starts a fresh instance per clause; compile its wasm once.
const wasm = await WebAssembly.compileStreaming(fetch(ESPEAK + "espeak-ng.wasm"));
const g2p = makeG2P(ESpeakNg, {
  instantiateWasm(imports, done) {
    WebAssembly.instantiate(wasm, imports).then((inst) => done(inst, wasm));
    return {};
  },
});
const [cfg, sess] = await Promise.all([
  fetch("model/tutur.onnx.json").then((r) => r.json()),
  model.then((m) => ort.InferenceSession.create(m, { executionProviders: ["wasm"] })),
]);

// Sentences, with long ones cut after a comma or at MAX_WORDS, so the first sound comes fast.
function chunks(text) {
  const out = [];
  for (const sentence of text.split(/(?<=[.!?])\s+/)) {
    let cur = [];
    for (const w of sentence.split(/\s+/).filter(Boolean)) {
      cur.push(w);
      if (cur.length >= MAX_WORDS || (cur.length >= MAX_WORDS / 2 && /[,;:]$/.test(w))) out.push(cur.join(" ")), (cur = []);
    }
    if (cur.length) out.push(cur.join(" "));
  }
  return out;
}

async function synth(text, sid, onChunk) {
  for (const s of await g2p(text)) {
    const ids = phonemeIds([s], cfg.phoneme_id_map);
    const out = await sess.run({
      input: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
      input_lengths: new ort.Tensor("int64", BigInt64Array.of(BigInt(ids.length)), [1]),
      scales: new ort.Tensor("float32", Float32Array.of(0.667, 1.0, 0.8), [3]),
      sid: new ort.Tensor("int64", BigInt64Array.of(BigInt(sid)), [1]),
    });
    onChunk(out.output.data);
  }
}

await synth("Halo.", 0, () => {});
postMessage({ ready: true, sampleRate: cfg.audio.sample_rate });

let latest = 0;
let queue = Promise.resolve();
onmessage = ({ data: { id, text, sid } }) => {
  latest = id;
  // One run at a time: the session can't run twice at once. Old jobs stop at the next chunk.
  queue = queue.then(async () => {
    try {
      for (const chunk of chunks(text)) {
        if (id !== latest) return;
        await synth(chunk, sid, (audio) => postMessage({ id, audio }, [audio.buffer]));
        await new Promise((r) => setTimeout(r));
      }
      postMessage({ id, done: true });
    } catch (e) {
      postMessage({ id, error: e.message });
    }
  });
};
