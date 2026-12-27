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

// The extra closures of the lips: the second of two quick closures stops at a small gap, unless the lips press on each other.
for (const model of ['tiny', 'nano']) {
  const { engine } = await LipSync.load(ort, { model, seed: 0 }), l = engine.meta.lips, size = l.read.reduce((s, v) => s + v * v, 0);
  const gaps = (want, steady) => {
    engine.reset({ steady }); return want.map((mm) => {
      const x = Float32Array.from(l.read, (v) => (mm - l.zero) * v / size), expr = x.subarray(0, 100), jaw = x.subarray(100); engine.part(expr, jaw);
      return x.reduce((s, v, k) => s + v * l.read[k], l.zero);
    });
  };
  const weak = [6, 3, -1.5, 2.5, -0.3, 3, 6], firm = [6, 3, -1.5, 2.5, -1.5, 3, 6], near = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-3);
  assert.ok(near(gaps(weak, 1), [6, 3, -1.5, 2.5, 2, 3, 6]), `${model}: an extra closure stayed`); assert.ok(near(gaps(firm, 1), firm), `${model}: a firm closure was lost`); assert.ok(near(gaps(weak, 0), weak), `${model}: steady 0 changed the lips`);
  console.log(`${model}: lips ok`);
}
// The brows' slow motion, in the whole engine: silence, a burst of sound, silence. Nothing is added before the first sound or
// long after the last, only the expression changes, and a new stream starts over.
const quiet = 64000, y = new Float32Array(2 * quiet + 64000);
for (let i = 0; i < 64000; i++) y[quiet + i] = 0.2 * Math.sin(i * 0.05 * (1 + 0.3 * Math.sin(i * 0.00031))) * (Math.sin(i * 0.0012) > 0 ? 1 : 0.02) + 0.02 * Math.sin(i * 1.3);
for (const model of ['tiny', 'nano']) {
  const lipsync = await LipSync.load(ort, { model, seed: 0 }), engine = lipsync.engine, read = engine.meta.brows.read;
  // The same sound with and without the lips' step (their gap read lower than it is, so that they shut often): it runs in the engine, and moves the expression and the jaw only.
  const { zero } = engine.meta.lips, talk = async (steady) => { lipsync.reset({ seed: 0 }); engine.steady = steady; return [...await lipsync.process(y.subarray(quiet, quiet + 64000)), ...await lipsync.flush()]; };
  let moved = 0; for (let low = 0; low <= 8; low += 0.5) { engine.meta.lips.zero = zero - low; const a = await talk(1), b = await talk(0); a.forEach((f, k) => { if (Math.abs(f[103] - b[k][103]) > 1e-4) moved++; for (let j = 100; j < 118; j++) if (j < 103 || j > 105) assert.equal(f[j], b[k][j]); }); }
  engine.meta.lips.zero = zero; assert.ok(moved > 5, `${model}: the engine does not steady the lips (${moved} frames)`);
  const run = async (brows) => { lipsync.reset({ seed: 0 }); engine.brows = brows; engine.steady = 0; return [...await lipsync.process(y), ...await lipsync.flush()]; };
  const on = await run(1), again = await run(1), off = await run(0);
  assert.deepEqual(again, on, `${model}: a new stream should start over`);
  const more = on.map((f, k) => { let v = 0; for (let j = 0; j < 100; j++) v += (f[j] - off[k][j]) * read[j]; return Math.abs(v); });
  assert.deepEqual(on.map((f) => f.slice(100)), off.map((f) => f.slice(100)), `${model}: only the expression may change`);
  assert.equal(Math.max(...more.slice(0, 95)), 0, `${model}: brows moved before the first sound`);
  assert.ok(Math.max(...more.slice(100, 200)) > 0.05, `${model}: the brows' slow motion is missing`);
  assert.ok(Math.max(...more.slice(-15)) < 0.02, `${model}: brows held in a silence`);
  console.log(`${model}: brows ok (up to ${Math.max(...more).toFixed(2)} mm added)`);
}
