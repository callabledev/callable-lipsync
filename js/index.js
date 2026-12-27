// callable-lipsync: 16 kHz speech in, FLAME 2023 Open frames out at 25 fps. Runs on onnxruntime-web, in a page, a worker or Node.
//
//   import * as ort from 'onnxruntime-web';
//   import { LipSync } from 'callable-lipsync';
//   const model = await LipSync.load(ort, { model: 'tiny', base: '/models/tiny/' });   // in Node, leave `base` out
//   const frames = await model.process(samples);    // Float32Array, 16 kHz mono -> [Float32Array(118), ...]
import { Engine } from './engine.js';
export { Engine };
export { Arkit } from './arkit.js';
export { Gnm } from './gnm.js';

export const VERSION = '0.9.0';          // this package's version (kept equal to package.json's by the tests)
export const SAMPLE_RATE = 16000, FPS = 25, FRAME = 640;
// what the 118 numbers of a frame are: [first, one past the last]. Rotations are axis-angle, in radians.
export const LAYOUT = { expression: [0, 100], chest: [100, 103], jaw: [103, 106], neck: [106, 109], leftEye: [109, 112], rightEye: [112, 115], travel: [115, 118] };
// seconds of audio ahead of a frame -> the engine's settings; `ready`: frames after a frame's own start until it is computed
export const AHEAD = { 0.64: { known: 12, wait: 4, ready: 16 }, 0.48: { known: 8, wait: 4, ready: 12 }, 0.32: { known: 4, wait: 4, ready: 8 }, 0.16: { known: 0, wait: 4, ready: 5 }, 0.08: { known: -2, wait: 2, ready: 3 }, 0: { known: -4, wait: 0, ready: 1 } };

// A function that fetches a model's files ('tiny', 'nano', or 'arkit' and 'gnm' for the converters' data): from `base` (a URL ending in /), or, in Node, from this package's models/ folder.
export async function loader(model = 'tiny', base = null) {
  if (base) return async name => { const r = await fetch(base + name); if (!r.ok) throw new Error(`callable-lipsync: ${base + name}: ${r.status}`); return r.arrayBuffer(); };
  if (typeof process === 'undefined' || !process.versions?.node) throw new Error('callable-lipsync: in a browser, pass { base } (the URL of the folder with the model\'s files)');
  const fs = await import(/* @vite-ignore */ /* webpackIgnore: true */ 'node:fs/promises'), dir = new URL(`../models/${model}/`, import.meta.url);
  return async name => { const b = await fs.readFile(new URL(name, dir)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
}

export class LipSync {
  // ort: onnxruntime-web (or anything with the same InferenceSession and Tensor). options:
  //   model   'tiny' (lips, jaw, face, blinks, gaze, head, neck, upper body) or 'nano' (lips, jaw, face, head)
  //   base    URL of the folder with the model's files (browser); load: your own (name) => ArrayBuffer
  //   ahead, seed, expressiveness: see reset(); session: options for InferenceSession.create
  static async load(ort, { model = 'tiny', base = null, load = null, session = null, ...settings } = {}) {
    const m = new LipSync(); m.engine = await Engine.create(ort, load || await loader(model, base), session ? { session } : {}); m.nano = m.engine.nano; m.ahead = 0.64; m.expressiveness = 2; m.reset(settings); return m;
  }
  // Start a new stream. ahead: seconds of audio the model may hear before a frame is due (0.64, 0.48, 0.32, 0.16, 0.08, 0;
  // nano always uses 0.16). seed: same seed and audio give the same motion (default: a new one). expressiveness: 1 to 3 (tiny).
  reset({ ahead = this.ahead, seed = null, expressiveness = this.expressiveness } = {}) {
    if (this.nano) ahead = 0.16; const mode = AHEAD[ahead]; if (!mode) throw new Error('callable-lipsync: ahead must be one of ' + Object.keys(AHEAD).join(', '));
    this.ahead = +ahead; this.expressiveness = expressiveness; this.delayFrames = mode.ready; this.seed = seed ?? (Math.random() * 2 ** 31) | 0; this.samples = 0;
    this.engine.reset({ known: mode.known, wait: mode.wait, guide: expressiveness, seed: this.seed });
  }
  // Feed 16 kHz mono samples (any length); resolves to the frames it settled, in order (possibly none).
  async process(samples) { this.samples += samples.length; this.engine.push(samples); return (await this.engine.step()).map(f => f.data); }
  // The frames still owed for the audio fed so far (the model waits for audio ahead; this feeds it silence).
  async flush() { const want = Math.floor(this.samples / FRAME) - this.engine.out; if (want <= 0) return []; return (await this.process(new Float32Array((this.delayFrames + 12) * FRAME))).slice(0, want); }
}
