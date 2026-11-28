// A 16 kHz mono 16-bit wav -> frames as raw float32 (n x 118), fed in 40 ms chunks as a live stream would be.
//   npm install callable-lipsync onnxruntime-web
//   node wav_to_frames.mjs speech.wav frames.f32 [tiny|nano]
import fs from 'node:fs';
import * as ort from 'onnxruntime-web';
import { LipSync, Arkit } from 'callable-lipsync';

const [wav, out, model = 'tiny'] = process.argv.slice(2);
const b = fs.readFileSync(wav); let o = 12; while (b.toString('latin1', o, o + 4) !== 'data') o += 8 + b.readUInt32LE(o + 4);
const n = b.readUInt32LE(o + 4) >> 1, x = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = b.readInt16LE(o + 8 + 2 * i) / 32768;

ort.env.wasm.numThreads = 1;
const lipsync = await LipSync.load(ort, { model, ahead: 0.64, seed: 0 }), frames = [], t0 = performance.now();
for (let i = 0; i < n; i += 640) frames.push(...await lipsync.process(x.subarray(i, i + 640)));
frames.push(...await lipsync.flush());
const ms = (performance.now() - t0) / frames.length, F = new Float32Array(frames.length * 118); frames.forEach((f, i) => F.set(f, i * 118));
const arkit = await Arkit.load({ model }), jaw = arkit.index.jawOpen; let peak = 0; for (const f of frames) peak = Math.max(peak, arkit.convert(f)[jaw]);          // the same frames as ARKit blendshape weights
console.log(`ARKit: ${arkit.names.length} weights a frame; jawOpen peaks at ${peak.toFixed(2)}`);
fs.writeFileSync(out, Buffer.from(F.buffer)); console.log(`${frames.length} frames, ${ms.toFixed(1)} ms each (${(40 / ms).toFixed(1)}x real time) -> ${out}`);
