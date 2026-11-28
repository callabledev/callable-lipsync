// The engine in a worker: one WebAssembly thread, off the page's main thread.
import * as ort from './vendor/ort.wasm.min.mjs'; import { Engine } from '../../js/engine.js';
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
let engine = null, stream = 0, queue = Promise.resolve(); const engines = {};          // one engine per model (tiny, nano), each loaded when first asked for
async function handle(m) {
  if (m.type === 'init') {
    if (engines[m.model]) { postMessage({ type: 'ready', model: m.model, again: true }); return; }
    const t0 = performance.now(); let bytes = 0, total = m.total || 17.4e6;
    const eng = engines[m.model] = await Engine.create(ort, async f => { const b = await (await fetch(new URL(m.base + f, import.meta.url))).arrayBuffer(); if (f === 'meta.json') total = JSON.parse(new TextDecoder().decode(b)).bytes || total; else bytes += b.byteLength; postMessage({ type: 'progress', model: m.model, file: f, bytes, total }); return b; });
    postMessage({ type: 'ready', model: m.model, meta: eng.meta, bytes, ms: performance.now() - t0 });
  } else if (m.type === 'reset') { stream = m.stream; engine = engines[m.model]; engine.reset(m.options); }
  else if (m.type === 'set') { if (engine && m.options.guide != null) engine.guide = m.options.guide; }
  else if (m.type === 'audio' && m.stream === stream) {
    engine.push(m.samples); const t0 = performance.now(), frames = await engine.step(), ms = performance.now() - t0, buf = new Float32Array(frames.length * 118); frames.forEach((f, i) => buf.set(f.data, i * 118));
    postMessage({ type: 'frames', stream, first: frames.length ? frames[0].index : -1, count: frames.length, data: buf, ms, total: engine.ms }, [buf.buffer]);
  }
}
onmessage = e => { queue = queue.then(() => handle(e.data)).catch(err => postMessage({ type: 'error', message: String(err && err.stack || err) })); };
