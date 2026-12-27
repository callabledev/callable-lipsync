// callable-lipsync on any Web Audio source: connect speech to `input`, play `output` (the same audio, delayed by the
// time the model needs), and each animation frame ask for the face that goes with what is being heard.
//
//   import { LipSyncNode } from 'callable-lipsync/web';
//   const lip = await LipSyncNode.create(ctx, { model: 'tiny' });
//   speech.connect(lip.input); lip.output.connect(ctx.destination);
//   function draw() { const w = lip.weights(); /* 51 ARKit weights, lip.names */ const f = lip.frame(); /* FLAME frame, 118 */ requestAnimationFrame(draw); }
//   requestAnimationFrame(draw);
//
// A microphone, or any audio nobody hears through this page: connect it to `input`, leave `output` alone, and create it
// with { playback: false, ahead: 0 } (no audio ahead: the face follows the voice about 0.16 s behind it).
//
// The model runs in a worker on one WebAssembly thread; an AudioWorklet passes it the audio. Both start from code built
// into this module (web-inline.js), so nothing needs to be served beside it. By default the model files and
// onnxruntime-web come from the jsDelivr CDN (this package's version); `base` and `ort` point them elsewhere.
import { AHEAD, FPS, VERSION } from './index.js';
import { WORKER, WORKLET } from './web-inline.js';

const CDN = `https://cdn.jsdelivr.net/npm/callable-lipsync@${VERSION}/models/`, worklets = new WeakMap();          // AudioContext -> its addModule promise (one capture module per context)
const MOST = (AHEAD[0.64].ready + 1) / FPS;          // the longest delay before the margin

function absolute(url) { return url == null ? null : new URL(String(url), typeof document !== 'undefined' ? document.baseURI : location.href).href; }
function blob(code) { return URL.createObjectURL(new Blob([code], { type: 'text/javascript' })); }
function workerFrom(url) {          // [worker, blob URL to free or null]: a module worker from a URL; from another origin (a CDN) through a blob: stub that imports it
  if (new URL(url).origin === location.origin) return [new Worker(url, { type: 'module' }), null];
  const b = blob(`import ${JSON.stringify(url)};`); try { return [new Worker(b, { type: 'module' }), b]; } catch (e) { URL.revokeObjectURL(b); throw e; }
}
function checkExpressiveness(x) { if (typeof x !== 'number' || !(x >= 1 && x <= 3)) throw new Error('callable-lipsync: expressiveness must be a number from 1 to 3'); }
function checkSeed(x) { if (x != null && !Number.isInteger(x)) throw new Error('callable-lipsync: seed must be an integer or null'); }
function checkModel(m) { if (m !== 'tiny' && m !== 'nano') throw new Error("callable-lipsync: model must be 'tiny' or 'nano'"); }
function checkAhead(ahead) { if (!AHEAD[ahead]) throw new Error('callable-lipsync: ahead must be one of ' + Object.keys(AHEAD).join(', ')); }

export class LipSyncNode {
  // ctx: the AudioContext the speech plays in. options:
  //   model 'tiny' | 'nano'; ahead (seconds of audio the model hears before a frame is due: 0.64, 0.48, 0.32, 0.16 (default), 0.08, 0;
  //   more: better head motion, longer delay; nano always uses 0.16); seed; expressiveness (1 to 3); playback (default true: frames
  //   follow `output` as heard); arkit (default true: also the 51 ARKit weights); margin (s added to the delay for the computation,
  //   0 to 1, default 0.08); lead (s the face is drawn before its sound is heard, for the time a screen takes to show it, 0 to 0.5,
  //   default 0.03; added to the delay; not used without playback); base (URL of the models folder, with tiny/, nano/, arkit/); ort (URL of onnxruntime-web's
  //   ort.wasm.min.mjs; default: the jsDelivr CDN); wasmPaths; worker, worklet (URLs of web-worker.js and web-capture.js, to use
  //   files instead of the built-in code, e.g. under a Content-Security-Policy without blob: (then same-origin); a bundled
  //   web-worker.js also finds the bundler's onnxruntime-web); onprogress({model, bytes, total}); start (default true)
  static async create(ctx, options = {}) {
    if (!ctx.audioWorklet) throw new Error('callable-lipsync: this page has no AudioWorklet (it needs https or localhost, and a current browser)');
    if (typeof OfflineAudioContext !== 'undefined' && ctx instanceof OfflineAudioContext) throw new Error('callable-lipsync: LipSyncNode runs in real time; for a recording use LipSync');
    const n = new LipSyncNode(ctx, options);
    try {
      if (!worklets.has(ctx)) {          // once per context (the first node's choice of file); a failure can be tried again
        const url = options.worklet ? absolute(options.worklet) : blob(WORKLET), p = ctx.audioWorklet.addModule(url); worklets.set(ctx, p);
        p.then(() => { if (!options.worklet) URL.revokeObjectURL(url); }, () => { worklets.delete(ctx); if (!options.worklet) URL.revokeObjectURL(url); });
      }
      const make = () => new AudioWorkletNode(ctx, 'callable-lipsync-capture', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], channelCount: 1, channelCountMode: 'explicit', channelInterpretation: 'speakers' });
      try { await worklets.get(ctx); n.capture = make(); } catch (e) {
        try { n.capture = make(); } catch (e2) {          // not registered yet (another copy of this module, e.g. a hot reload, may have done it): try this node's own choice of file
          const own = options.worklet ? absolute(options.worklet) : blob(WORKLET);
          try { await ctx.audioWorklet.addModule(own); n.capture = make(); } catch (e3) { throw e; } finally { if (!options.worklet) URL.revokeObjectURL(own); }
        }
      }
      const ch = new MessageChannel(); n.capture.port.postMessage({ type: 'port', port: ch.port1 }, [ch.port1]); n.worker.postMessage({ type: 'port', port: ch.port2 }, [ch.port2]);
      n.input.connect(n.capture); n.mute = ctx.createGain(); n.mute.gain.value = 0; n.capture.connect(n.mute); n.mute.connect(ctx.destination);          // a silent output: every browser runs a node that reaches the speakers
      if (options.start !== false) await n.start(); else await n.load(n.model);
    } catch (e) { n.dispose(); throw e; }
    n.creating = false; return n;
  }
  constructor(ctx, o) {
    const wasm = o.wasmPaths, paths = typeof wasm === 'string' || wasm instanceof URL ? absolute(wasm) : wasm ? Object.fromEntries(Object.entries(wasm).map(([k, v]) => [k, absolute(v)])) : null;
    const base = absolute(o.base || CDN), ort = absolute(o.ort), workerUrl = o.worker ? absolute(o.worker) : null;          // every URL checked before anything starts
    if (paths && !ort && !workerUrl) throw new Error('callable-lipsync: wasmPaths needs ort too (onnxruntime-web\'s JS and its .wasm files must be the same version)');
    this.ctx = ctx; this.model = o.model || 'tiny'; this.ahead = o.ahead ?? 0.16; this.seed = o.seed ?? null; this.expressiveness = o.expressiveness ?? 2; this.playback = o.playback ?? true;
    this.margin = o.margin ?? 0.08; checkAhead(this.ahead); checkModel(this.model); checkExpressiveness(this.expressiveness); checkSeed(this.seed);
    if (typeof this.margin !== 'number' || !(this.margin >= 0 && this.margin <= 1)) throw new Error('callable-lipsync: margin must be 0 to 1 s');
    this.lead = o.lead ?? 0.03; if (typeof this.lead !== 'number' || !(this.lead >= 0 && this.lead <= 0.5)) throw new Error('callable-lipsync: lead must be 0 to 0.5 s');
    this.onprogress = o.onprogress || null; this.onerror = o.onerror || null; this.onwarning = o.onwarning || null; this.names = null; this.models = {}; this.disposed = false; this.sets = 0; this.gen = 0; this.creating = true;
    this.input = ctx.createGain(); this.output = ctx.createDelay(MOST + this.margin + this.lead + 0.01); this.input.connect(this.output); this.output.delayTime.value = this.delay;
    this.stream = 0; this.running = false; this.store = new Map(); this.t0 = null; this.stats = { ms: 0, frames: 0, late: 0, restarts: 0 };
    this.out = [{ cur: new Float32Array(118), last: new Float32Array(118), has: false }, { cur: new Float32Array(51), last: new Float32Array(51), has: false }]; this.seen = -1; this.waiting = new Map();
    try { if (workerUrl) [this.worker, this.url] = workerFrom(workerUrl); else { this.url = blob(WORKER); this.worker = new Worker(this.url, { type: 'module' }); } }
    catch (e) { if (this.url) URL.revokeObjectURL(this.url); this.input.disconnect(); throw e; }          // e.g. a Content-Security-Policy without blob: workers
    this.worker.onmessage = (e) => this.message(e.data);
    this.helloTimer = setTimeout(() => { if (!this.hello) this.fail(new Error('callable-lipsync: the worker did not start within 20 s (is `worker` this version\'s web-worker.js?)')); }, 20000);
    this.worker.onerror = (e) => {          // before the worker says hello (it did not load, or threw while starting) an error is fatal; after, an uncaught one is only reported
      if (this.hello) {
        e.preventDefault(); const err = new Error('callable-lipsync: ' + (e.message || 'an error in the worker'));
        for (const [k] of this.waiting) this.fail(err, k);          // a load it may have broken: its callers reject (and may try again)
        if (this.onerror) this.onerror(err); else console.error(err);
      }
      else this.fail(new Error('callable-lipsync: the worker failed to start: ' + (e.message || e.type || 'error')));
    };
    this.worker.postMessage({ type: 'init', base: base.endsWith('/') ? base : base + '/', ort, wasmPaths: paths, arkit: o.arkit ?? true });          // the worker resolves nothing: every URL absolute, from the page
  }
  fail(err, model) {          // model: a load that failed (its callers reject); null: the worker itself (all reject, the stream stops)
    for (const [k, p] of this.waiting) if (model == null || k === model) { p.reject(err); this.waiting.delete(k); }
    if (model == null) {          // the worker is gone: everything after this fails at once, and nothing is left running
      this.running = false; this.dead = err; clearTimeout(this.helloTimer); if (this.capture) this.capture.port.postMessage({ type: 'close' }); this.worker.terminate(); if (this.url) { URL.revokeObjectURL(this.url); this.url = null; }
    }
    if (this.disposed || this.creating || model != null) return;          // a failed load is its caller's to report; during create() it rejects with the error
    if (this.onerror) this.onerror(err); else console.error(err);
  }
  message(m) {
    if (m.type === 'hello') { this.hello = true; clearTimeout(this.helloTimer); return; }
    if (m.type === 'names') { this.names = m.names; return; }
    if (m.type === 'frames') {
      if (m.stream !== this.stream) return;
      const t0 = m.start / m.rate; if (t0 !== this.t0) { this.t0 = t0; this.store.clear(); this.seen = -1; }          // a new stream, or one that started over
      for (let i = 0; i < m.count; i++) this.store.set(m.first + i, [m.data.subarray(i * 118, (i + 1) * 118), m.weights ? m.weights.subarray(i * 51, (i + 1) * 51) : null]);
      const old = m.first + m.count - 4 * FPS; for (const j of this.store.keys()) { if (j >= old) break; this.store.delete(j); }          // keep 4 s (nobody asked, e.g. a hidden tab)
      this.stats.ms += m.ms; this.stats.frames += m.count; this.stats.restarts = m.restarts;
    } else if (m.type === 'loaded') { this.models[m.model] = m; if (m.names) this.names = m.names; const p = this.waiting.get(m.model); if (p) { this.waiting.delete(m.model); p.resolve(m); } }
    else if (m.type === 'progress') { if (this.onprogress) this.onprogress(m); }
    else if (m.type === 'warning') { const e = new Error(m.message); if (this.onwarning) this.onwarning(e); else console.warn(e); }          // not fatal: e.g. no ARKit weights
    else if (m.type === 'error' && 'stream' in m) { if (m.stream !== this.stream) return; this.halt(); const e = new Error(m.message); if (this.onerror) this.onerror(e); else console.error(e); }          // the stream failed: it stops
    else if (m.type === 'error') this.fail(new Error(m.message), 'model' in m ? m.model : null);
  }
  // Load a model without starting it (start() loads it too); resolves to {model, ms, bytes, weights, names}.
  load(model) {
    if (this.disposed) return Promise.reject(new Error('callable-lipsync: disposed'));
    try { checkModel(model); } catch (e) { return Promise.reject(e); }
    if (this.dead) return Promise.reject(this.dead);
    if (this.models[model]) return Promise.resolve(this.models[model]);
    if (!this.waiting.has(model)) { let p; const pr = new Promise((resolve, reject) => { p = { resolve, reject }; }); pr.catch(() => {}); this.waiting.set(model, Object.assign(p, { pr })); this.worker.postMessage({ type: 'load', model }); }          // a preload nobody awaits does not end as an unhandled rejection
    return this.waiting.get(model).pr;
  }
  // The delay in seconds between the audio at `input` and the same audio at `output`. Its frame is drawn `lead` before that (without playback: when it is due).
  get delay() { return ((this.model === 'nano' ? AHEAD[0.16] : AHEAD[this.ahead]).ready + 1) / FPS + this.margin + (this.playback ? this.lead : 0); }
  // Start a new stream (the head's motion and the blinks are drawn anew, unless a fixed seed repeats them): any of the options of create() for model, ahead, seed,
  // expressiveness, playback. A new `ahead` or `playback` changes the delay of `output` at once, so audio passing through skips or repeats a little.
  // Resolves to true once the stream runs, or false if a later start() or stop() replaced this one before it could.
  // The model loads first: if that fails, start() rejects and the stream that was running goes on.
  async start(o = {}) {
    const want = {}; for (const k of ['model', 'ahead', 'seed', 'expressiveness', 'playback']) if (o[k] !== undefined) want[k] = o[k];
    if (want.ahead !== undefined) checkAhead(want.ahead);          // nano ignores it, but keeps it for a later switch to tiny
    if (want.model !== undefined) checkModel(want.model); if (want.expressiveness !== undefined) checkExpressiveness(want.expressiveness); if (want.seed !== undefined) checkSeed(want.seed);
    const gen = ++this.gen, sets = this.sets;
    try { await this.load(want.model ?? this.model); } catch (e) { if (gen === this.gen) this.gen--; throw e; }          // a failed start() does not call off an earlier one still loading
    if (gen !== this.gen) return false;
    if (this.sets !== sets) delete want.expressiveness;          // set() was called meanwhile: it wins
    this.halt(); for (const o of this.out) o.has = false;          // frame()/weights(): null until the new stream's own frames
    const stream = this.stream; Object.assign(this, want); this.output.delayTime.setValueAtTime(this.delay, this.ctx.currentTime); this.stats = { ms: 0, frames: 0, late: 0, restarts: 0 };
    this.capture.port.postMessage({ type: 'start', stream, model: this.model, ahead: this.model === 'nano' ? 0.16 : this.ahead, seed: this.seed, expressiveness: this.expressiveness }); this.running = true;
    return true;
  }
  // Stop running the model (the face holds its last frame); a start() still loading its model is called off. start() goes on again.
  stop() { this.gen++; this.halt(); }
  halt() { this.stream++; this.running = false; this.t0 = null; this.store.clear(); this.seen = -1; if (this.capture) this.capture.port.postMessage({ type: 'stop' }); }
  // Change the expressiveness at once (the head motion still to be drawn follows it).
  set({ expressiveness } = {}) { if (expressiveness != null) { checkExpressiveness(expressiveness); this.expressiveness = expressiveness; this.sets++; if (this.capture) this.capture.port.postMessage({ type: 'set', expressiveness }); } }          // through the worklet, in order with start()
  // The audio clock's time of what is being heard now (playback) or of what has just come in (no playback).
  now() {
    const c = this.ctx; if (!this.playback) return c.currentTime;
    const ts = c.getOutputTimestamp ? c.getOutputTimestamp() : null;
    if (ts && ts.performanceTime > 0 && c.state === 'running') return ts.contextTime + (performance.now() - ts.performanceTime) / 1000;          // what the speakers play now, where the browser says
    return c.currentTime - (c.baseLatency || 0) - (c.outputLatency || 0);
  }
  // The time whose face to draw now: `lead` ahead of what is heard, as a screen shows a drawing one or two refreshes later.
  shown() { return this.now() + (this.playback ? this.lead : 0); }
  at(time, k, live) {          // the frame (k 0) or the weights (k 1) for `time`, between the two frames around it; live: the last one shown while none is ready
    const o = this.out[k], held = o.has ? o.last : null, blend = (a, b, w, out) => { if (b) for (let c = 0; c < a.length; c++) out[c] = a[c] + w * (b[c] - a[c]); else out.set(a); return out; };
    if (this.t0 == null) return live ? held : null;
    const u = (time - this.t0 - this.delay) * FPS, i = Math.floor(u), a = this.store.get(i), b = this.store.get(i + 1);
    if (!live) { if (!a) return null; return a[k] ? blend(a[k], b && b[k], u - i, new Float32Array(a[k].length)) : null; }          // an explicit time: a new array, and nothing the live calls hold changes
    const due = a ? (b || u === i ? -1 : i + 1) : i;          // a frame needed now that is not here yet: this one, or the next one to blend towards
    if (due >= 0 && u >= 0 && this.running && due > this.seen) { this.stats.late++; this.seen = due; }
    for (const j of this.store.keys()) { if (j >= i - 1) break; this.store.delete(j); }          // the past is no longer needed
    if (!a) return held;
    if (!a[k]) return held;          // no weights for this frame (arkit: false, or the converter is not there yet)
    blend(a[k], b && b[k], u - i, o.cur); o.last.set(o.cur); o.has = true; return o.cur;
  }
  // The FLAME frame (118 numbers, see LAYOUT) for what is heard at `time` (default: the one to draw now, see `lead`). Reused by the next call.
  frame(time) { return time == null ? this.at(this.shown(), 0, true) : this.at(time, 0, false); }
  // Its 51 ARKit weights, in the order of `names` (with arkit: true). Reused by the next call.
  weights(time) { return time == null ? this.at(this.shown(), 1, true) : this.at(time, 1, false); }
  // Stop for good: the worker ends, pending load()/start() calls reject.
  dispose() {
    if (this.disposed) return; clearTimeout(this.helloTimer); this.stop(); this.disposed = true; this.fail(new Error('callable-lipsync: disposed'));
    try { this.input.disconnect(); this.output.disconnect(); if (this.mute) this.mute.disconnect(); } catch (e) { /* already */ }
    if (this.capture) this.capture.port.postMessage({ type: 'close' }); this.worker.terminate(); if (this.url) URL.revokeObjectURL(this.url);
  }
}
