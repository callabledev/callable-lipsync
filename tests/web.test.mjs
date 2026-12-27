// Unit tests of the browser node's parts that run outside a browser (node --test tests/web.test.mjs): the resampler, the
// version the node fetches the models of from the CDN, and the built-in worker code. tests/browser/ runs the node itself.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Resampler } from '../js/resample.js';
import { VERSION } from '../js/index.js';
import { Arkit } from '../js/arkit.js';
import { bundle } from '../scripts/build_web.mjs';

const tone = (hz, rate, n, phase = 0) => Float32Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * hz * i / rate + phase));
const run = (r, x, chunk) => { const out = []; for (let i = 0; i < x.length; i += chunk) out.push(...r.push(x.subarray(i, i + chunk))); return Float32Array.from(out); };
const rms = (x) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);

for (const rate of [48000, 44100, 22050, 24000, 8000]) {
  test(`${rate} Hz: a 1 kHz tone comes out at 16 kHz, same level, on time`, () => {
    const x = tone(1000, rate, rate), y = run(new Resampler(rate), x, 128), want = tone(1000, 16000, y.length);
    assert.ok(y.length > 16000 * 0.99 - 64 && y.length <= 16000, `length ${y.length}`);
    let err = 0; for (let i = 400; i < y.length; i++) err = Math.max(err, Math.abs(y[i] - want[i]));          // past the start, where the stream's zeros before it count
    assert.ok(err < 0.01, `max error ${err}`);
  });
}

test('48 kHz: a 12 kHz tone (above the 8 kHz Nyquist of 16 kHz) is filtered out, not aliased to 4 kHz', () => {
  const y = run(new Resampler(48000), tone(12000, 48000, 48000), 1000);
  assert.ok(rms(y.subarray(400)) < 0.003, `rms ${rms(y.subarray(400))}`);
});

test('the output does not depend on how the input is cut into chunks', () => {
  const x = tone(440, 44100, 30000, 0.3).map((v, i) => v * Math.sin(i / 900));
  const a = run(new Resampler(44100), x, 128), b = run(new Resampler(44100), x, 4410), c = run(new Resampler(44100), x, 7);
  assert.equal(a.length, b.length); assert.equal(a.length, c.length);
  for (let i = 0; i < a.length; i++) { assert.ok(Math.abs(a[i] - b[i]) < 1e-6); assert.ok(Math.abs(a[i] - c[i]) < 1e-6); }
});

test('16 kHz in is passed through as it is', () => {
  const x = tone(300, 16000, 5000), y = run(new Resampler(16000), x, 333);
  assert.deepEqual(y, x);
});

test('an impulse stays where it was: no delay added', () => {
  const x = new Float32Array(48000); x[24000] = 1;          // at 0.5 s
  const y = run(new Resampler(48000), x, 512); let k = 0; for (let i = 1; i < y.length; i++) if (y[i] > y[k]) k = i;
  assert.equal(k, 8000);
});

test('VERSION matches package.json (the node loads the models of this version from the CDN)', () => {
  assert.equal(VERSION, JSON.parse(readFileSync(new URL('../package.json', import.meta.url))).version);
});
test('the project page and the README show this version first in their history', () => {
  const read = (p) => readFileSync(new URL('../' + p, import.meta.url), 'utf8'), page = read('examples/browser/index.html'), first = (t, re) => re.exec(t)?.[1];
  assert.equal(first(page, /<title>callable-lipsync ([\d.]+)<\/title>/), VERSION);
  assert.equal(first(page, /<h1 class="title">callable-lipsync <a [^>]*>([\d.]+)<\/a>/), VERSION);
  assert.equal(first(page, /releases\/tag\/v([\d.]+)"/), VERSION);
  assert.equal(first(read('README.md'), /releases\/tag\/v([\d.]+)\)/), VERSION);
});

test('js/web-inline.js is up to date (node scripts/build_web.mjs)', () => {
  assert.equal(readFileSync(new URL('../js/web-inline.js', import.meta.url), 'utf8'), bundle());
});

test('the built-in worker code runs: it defines the modules and listens for messages', async () => {
  const { WORKER } = await import('../js/web-inline.js'), { writeFileSync, mkdtempSync, rmSync } = await import('node:fs'), { join } = await import('node:path'), { tmpdir } = await import('node:os');
  const dir = mkdtempSync(join(tmpdir(), 'lipsync-')), file = join(dir, 'worker.mjs'), { pathToFileURL } = await import('node:url'); writeFileSync(file, WORKER);
  const g = globalThis, saved = [g.self, g.postMessage]; g.self = g; g.postMessage = () => {};
  try { await import(pathToFileURL(file).href); assert.equal(typeof g.onmessage, 'function'); } finally { [g.self, g.postMessage] = saved; delete g.onmessage; rmSync(dir, { recursive: true, force: true }); }
});

test('a frame with a NaN gives NaN weights and the next frames are solved as before (no stall)', { timeout: 10000 }, () => {
  const b = readFileSync(new URL('../models/arkit/arkit.bin', import.meta.url)), meta = JSON.parse(readFileSync(new URL('../models/arkit/arkit.json', import.meta.url), 'utf8'));
  const make = () => new Arkit(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), a = make();
  const f = Float64Array.from(a.rest); f[103] += 0.2; f[5] += 1.5; const g = f.slice(); g[0] = NaN; const h = Float64Array.from(a.rest); h[103] += 0.02; h[1] -= 2; h[7] += 1;
  a.convert(f); assert.ok(Number.isNaN(a.convert(g)[a.index.jawOpen]));
  assert.deepEqual(Array.from(a.convert(h)), Array.from(make().convert(h)));          // a frame after it stalled the solve before
});
