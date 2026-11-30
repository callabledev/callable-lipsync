// The worker half of LipSyncNode (web.js): resamples the captured audio to 16 kHz, runs the model on one WebAssembly
// thread and posts the frames (and their ARKit weights) back to the page, off its main thread.
//
// From the page: init (where onnxruntime and the models are), load (a model), and a MessagePort from the capture
// worklet that brings start (a new stream: its settings and the audio clock's sample index where it begins), audio
// (chunks of it) and set (expressiveness). The stream's messages run one after another; loading a model runs beside them.
// onnxruntime-web: `ort` from the page, else (run as a module file by a bundler) its own package, else the CDN. Bundling
// this file therefore needs onnxruntime-web 1.19 or newer installed (its 'onnxruntime-web/wasm' entry).
import { LipSync, AHEAD } from './index.js';
import { Arkit } from './arkit.js';
import { Resampler } from './resample.js';

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
const MAX_GAP = 1, BEHIND = 0.5, CAUGHT_UP = 0.05;          // seconds of missing audio filled with silence (past that the stream starts over); seconds of audio waiting before it is skipped, down to this much
let ort = null, cfg = null, queue = Promise.resolve(), s = null, newest = { stream: -1, end: 0 };          // s: the stream being run; newest: the end of the latest audio that came in
const models = {}, arkits = {}; let arkitFiles = null;          // the ARKit converter's files, fetched once for all models

async function runtime() {
  if (ort) return ort;
  let o;
  if (cfg.ort) o = await import(/* @vite-ignore */ /* webpackIgnore: true */ cfg.ort);
  else { try { o = await import('onnxruntime-web/wasm'); } catch (e) { o = await import(/* @vite-ignore */ /* webpackIgnore: true */ ORT_CDN); } }          // a bundler resolves the package; a plain page cannot, so the CDN
  o = o.default && o.default.InferenceSession ? o.default : o;
  if (!o.InferenceSession || !o.env || !o.env.wasm) throw new Error('callable-lipsync: ' + (cfg.ort || 'that module') + ' is not onnxruntime-web');
  o.env.wasm.numThreads = 1; if (cfg.wasmPaths) o.env.wasm.wasmPaths = cfg.wasmPaths;
  return (ort = o);          // kept only once it works: a failure can be tried again
}
function fetcher(dir, model) {          // (name) => ArrayBuffer from dir, reporting the download's progress
  let bytes = 0, total = 0;
  return async (name) => {
    const r = await fetch(dir + name); if (!r.ok) throw new Error(`callable-lipsync: ${dir + name}: ${r.status}`); const b = await r.arrayBuffer();
    if (name === 'meta.json') total = JSON.parse(new TextDecoder().decode(b)).bytes || 0; else bytes += b.byteLength;
    if (model) postMessage({ type: 'progress', model, bytes, total }); return b;
  };
}
function load(model) {          // the model (and its ARKit converter), once
  if (models[model]) return models[model];
  models[model] = (async () => {
    const t0 = performance.now(), o = await runtime(), lip = await LipSync.load(o, { model, load: fetcher(cfg.base + model + '/', model), seed: 0 });
    const ms = performance.now() - t0;          // the model's own start-up
    await Promise.race([converter(model), new Promise((r) => setTimeout(r, 3000))]);          // `names` usually comes with 'loaded'; a slow download sends them later
    postMessage({ type: 'loaded', model, ms, bytes: lip.engine.bytes, weights: lip.engine.meta.weights || 0, names: arkits[model] ? arkits[model].names : null });
    return lip;
  })();
  models[model].catch(() => { delete models[model]; delete arkits[model]; });          // a failed download can be tried again
  return models[model];
}
const noArkit = {}, warned = {}, converting = {};          // models whose converter could not be built from its files (not tried again)
function converter(model) {          // the model's ARKit converter (with arkit on), built once at a time; a failure costs only the weights
  if (!cfg.arkit || arkits[model] || noArkit[model]) return Promise.resolve();
  if (!converting[model]) converting[model] = build(model).finally(() => { delete converting[model]; });
  return converting[model];
}
async function build(model) {
  let files;
  try {
    if (!arkitFiles) { const get = fetcher(cfg.base + 'arkit/'); arkitFiles = Promise.all([get('arkit.json'), get('arkit.bin')]); arkitFiles.catch(() => { arkitFiles = null; }); }
    files = await arkitFiles;
  } catch (e) {          // a download that failed: the next stream tries again (warned once)
    if (!warned[model]) postMessage({ type: 'warning', message: 'callable-lipsync: no ARKit weights for now: ' + text(e) }); warned[model] = true; return;
  }
  try { arkits[model] = new Arkit(JSON.parse(new TextDecoder().decode(files[0])), files[1], { model }); warned[model] = false; postMessage({ type: 'names', names: arkits[model].names }); }
  catch (e) { noArkit[model] = true; postMessage({ type: 'warning', message: 'callable-lipsync: no ARKit weights: ' + text(e) }); }          // bad data: not tried again
}
async function begin(m, frame) {          // a stream from the audio clock's sample `frame` on
  const lip = await load(m.model); lip.reset({ ahead: m.ahead, seed: m.seed, expressiveness: m.expressiveness });
  converter(m.model);          // in the background: the weights join the frames once it is there
  s = { stream: m.stream, m, lip, start: frame, rate: m.rate, next: frame, r: new Resampler(m.rate), first: 0 };
}
let ping = null, woke = null;
function yieldTask() {
  if (!ping) { ping = new MessageChannel(); ping.port1.onmessage = () => { const w = woke; woke = null; if (w) w(); }; }          // made when first needed
  return new Promise((r) => { woke = r; ping.port2.postMessage(0); });
}          // a macrotask: the audio messages waiting are dispatched first, so `newest` is current
async function audio(m) {
  await yieldTask();
  if (!s || m.stream !== s.stream || m.stream !== newest.stream) return;          // a newer stream is on its way: this one is over
  if (newest.end - m.frame - m.samples.length > (s.dropped ? CAUGHT_UP : BEHIND) * s.rate) { s.dropped = true; return; }          // slower than real time: skip to (nearly) the newest audio
  const gap = m.frame - s.next;
  if (s.dropped || gap > MAX_GAP * s.rate || gap < 0) { const n = (s.restarts || 0) + 1, m0 = s.m; await begin({ ...m0, seed: m0.seed == null ? null : (m0.seed + n) | 0 }, m.frame); s.m = m0; s.restarts = n; }          // audio skipped, or the clock jumped: start over from here (a new draw of the head's motion)
  else if (gap > 0) await feed(new Float32Array(gap));
  await feed(m.samples);
}
async function feed(x) {
  s.next += x.length; const t0 = performance.now(), frames = await s.lip.process(s.r.push(x)), n = frames.length; if (!n) return;
  const ak = arkits[s.m.model], data = new Float32Array(n * 118), w = ak ? new Float32Array(n * 51) : null;
  frames.forEach((f, i) => { data.set(f, i * 118); if (w) w.set(ak.convert(f), i * 51); }); const ms = performance.now() - t0;          // the model and the ARKit weights
  postMessage({ type: 'frames', stream: s.stream, start: s.start, rate: s.rate, first: s.first, count: n, data, weights: w, ms, restarts: s.restarts || 0 }, w ? [data.buffer, w.buffer] : [data.buffer]); s.first += n;
}
function stream(m) {          // the capture worklet's messages, in order
  if (m.type === 'stop') { if (s && s.stream === m.stream) s = null; return; }
  if (m.type === 'set') { if (s && m.expressiveness != null) { s.lip.expressiveness = s.m.expressiveness = m.expressiveness; s.lip.engine.guide = m.expressiveness; } return; }
  if (m.type === 'start') { if (!AHEAD[m.ahead]) throw new Error('callable-lipsync: ahead must be one of ' + Object.keys(AHEAD).join(', ')); return begin(m, m.frame); }
  if (m.type === 'audio') return audio(m);
}
const text = (e) => (e && e.message && !String(e.stack || '').includes(e.message) ? e.message + '\n' : '') + String((e && e.stack) || e);          // Firefox and Safari leave the message out of the stack
postMessage({ type: 'hello' });          // started: from now on an uncaught error is not fatal
self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') cfg = m;
  else if (m.type === 'load') load(m.model).then(() => {}, (err) => postMessage({ type: 'error', model: m.model, message: text(err) }));
  else if (m.type === 'port') m.port.onmessage = (ev) => {
    const a = ev.data;
    if (a.type === 'start') newest = { stream: a.stream, end: a.frame };
    else if (a.type === 'stop' && a.stream === newest.stream) newest = { stream: -1, end: 0 };          // its queued audio is dropped at once
    else if (a.type === 'audio' && a.stream === newest.stream && a.frame + a.samples.length > newest.end) newest.end = a.frame + a.samples.length;
    queue = queue.then(() => stream(a)).catch((err) => { if (s && s.stream === a.stream) s = null; postMessage({ type: 'error', stream: a.stream, message: text(err) }); });          // a failed stream stops
  };
};
