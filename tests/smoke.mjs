// Smoke test of the npm package as it installs: both models on two seconds of synthetic sound, and the ARKit and GNM converters.
//   npm pack, install the tarball and onnxruntime-web in an empty folder, then: node smoke.mjs
import assert from 'node:assert/strict';
import * as ort from 'onnxruntime-web';
import { LipSync, Arkit, Gnm } from 'callable-lipsync';

ort.env.wasm.numThreads = 1;
const n = 32000, x = new Float32Array(n);
for (let i = 0; i < n; i++) x[i] = 0.2 * Math.sin(i * 0.05) * Math.sin(i * 0.0007) + 0.02 * Math.sin(i * 1.3);

for (const model of ['tiny', 'nano']) {
  const lipsync = await LipSync.load(ort, { model, seed: 0 }), frames = [];
  for (let i = 0; i < n; i += 640) frames.push(...await lipsync.process(x.subarray(i, i + 640)));
  frames.push(...await lipsync.flush());
  assert.equal(frames.length, 50, `${model}: 2 s of audio should give 50 frames, got ${frames.length}`);
  const arkit = await Arkit.load({ model }), gnm = await Gnm.load();
  assert.equal(arkit.names.length, 51);
  for (const f of frames) {
    assert.equal(f.length, 118);
    assert.ok(f.every(Number.isFinite), `${model}: a frame has a non-finite number`);
    const w = arkit.convert(f);
    assert.ok(w.every((v) => v >= 0 && v <= 1), `${model}: an ARKit weight is outside 0..1`);
    const g = gnm.convert(f);
    assert.deepEqual([g.expression.length, g.rotations.length, g.translation.length], [383, 12, 3]);
    assert.ok(g.expression.every(Number.isFinite) && Math.max(...g.expression.map(Math.abs)) < 6, `${model}: a GNM coefficient is out of range`);
  }
  console.log(`${model}: ${frames.length} frames ok`);
}
