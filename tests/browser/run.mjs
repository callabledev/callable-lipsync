// LipSyncNode in a real (headless) browser: node tests/browser/run.mjs [url of the repository's root, served]
// Needs Playwright (PLAYWRIGHT=/path/to/node_modules/playwright if it is not installed here) and its Chromium.
// For each case: the frames must arrive, few late, and the lips must match the offline LipSync at the node's timing
// (the nano case loads tiny midway: the stream must not wait for it). The last case runs a worker slower than real time:
// it may not keep up, but must not fall further and further behind.
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url), { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const root = process.argv[2] || 'http://127.0.0.1:8765/';
const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }), page = await browser.newPage();
page.on('console', (m) => { if (m.type() === 'error') console.log('page:', m.text()); });
await page.goto(root + 'tests/browser/node.html'); await page.waitForFunction(() => window.ready);
let bad = 0;
for (const c of [{ model: 'tiny', ahead: 0.16, rate: 48000 }, { model: 'tiny', ahead: 0.64, rate: 44100 }, { model: 'tiny', ahead: 0, rate: 48000 }, { model: 'tiny', ahead: 0.16, rate: 16000, lead: 0.2 }, { model: 'nano', ahead: 0.16, rate: 24000, other: 'tiny' }, { model: 'tiny', ahead: 0.16, rate: 48000, slow: true }]) {
  let r = await page.evaluate((c) => window.run(c), c);
  // c.other: the second model is set up on the stream's own worker thread; on a slow CPU (a 2-core CI runner) that can stall
  // the stream past BEHIND once, and it skips ahead (the face holds for half a second or more;
  // after it, the stream starts over from that point, so it matches the offline run less closely)
  if (c.slow) { const ok = r.total > 100 && r.behind < 40; console.log(ok ? 'ok  ' : 'FAIL', JSON.stringify(r)); if (!ok) bad++; continue; }          // slower than real time: it falls behind by at most about a second, then skips ahead
  const judge = (r) => r.frames > (r.restarts ? 200 : 300) && r.late <= 3 && r.restarts <= (c.other ? 1 : 0) && Math.abs(r.lag) <= 0.1 && r.rmse < (r.restarts ? 0.2 : 0.07) * r.jawSd && Math.abs(r.shownLag) <= 0.2 && r.shownRmse < 0.15 * r.jawSd && Math.abs(r.delayTime - r.delay) < 1e-3 && r.names === 51 && r.weights === 51;
  // a shared CI runner can pause the worker past BEHIND (0.5 s) at any time, and the stream skips ahead: a case that
  // skipped and failed (more skips than it may, or a skip that left too little to compare) runs once more, and must pass
  // then (a real timing bug fails both times)
  if (!judge(r) && r.restarts > 0) { console.log('retry', JSON.stringify(r)); r = await page.evaluate((c) => window.run(c), c); }
  const ok = judge(r); console.log(ok ? 'ok  ' : 'FAIL', JSON.stringify(r)); if (!ok) bad++;
}
{ const r = await page.evaluate(() => window.restart()); const ok = r.framesBefore > 10 && Math.abs(r.delayTime - r.delay) < 1e-3 && r.framesAfter < r.framesBefore; console.log(ok ? 'ok  ' : 'FAIL', 'start() with a new ahead:', JSON.stringify(r)); if (!ok) bad++; }
{ const r = await page.evaluate(() => window.leads()), near = (a, b) => Math.abs(a - b) < 0.002; const ok = near(r.heard, 0.42) && near(r.ahead, 0.1) && near(r.mic, 0.32) && near(r.micAhead, 0) && r.refused.every(Boolean); console.log(ok ? 'ok  ' : 'FAIL', 'lead:', JSON.stringify(r)); if (!ok) bad++; }
for (const w of ['missing.js', 'throwing-worker.js']) { const r = await page.evaluate((w) => window.broken(w), w); const ok = r.startsWith('rejected'); console.log(ok ? 'ok  ' : 'FAIL', `a worker that does not start (${w}):`, r); if (!ok) bad++; }
{          // driveTalkingHead on a TalkingHead avatar (loads TalkingHead and three.js from the jsDelivr CDN)
  const cdn = ['https://cdn.jsdelivr.net/gh/met4citizen/TalkingHead@1.8.2/modules/talkinghead.mjs', 'https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js'];
  const up = (await Promise.all(cdn.map((u) => fetch(u, { method: 'HEAD' }).then((r) => r.ok, () => false)))).every(Boolean);
  if (!up) { console.log('SKIP driveTalkingHead: the jsDelivr CDN (TalkingHead, three.js) cannot be reached'); await browser.close(); process.exit(bad ? 1 : 0); }
  const p = await browser.newPage(), errors = []; p.on('pageerror', (e) => errors.push(e.message)); await p.goto(root + 'tests/browser/talkinghead.html');
  await p.waitForFunction(() => window.ready, null, { timeout: 60000 }).catch(() => errors.push('the page did not get ready'));
  const r = errors.length ? {} : await p.evaluate(() => window.run()).catch((e) => { errors.push(e.message); return {}; }), a = r.afterRelease || {}; r.errors = errors;
  const ok = !errors.length && r.framesTiny > 50 && r.maxJaw > 0.2 && r.blinkLimitTiny && r.eyeContact === 0 && r.blinkRealtimeNano === null && r.blinkLimitNano && r.eyeContactNano > 0 && r.jawNano != null && r.bodyNano === null && r.newAvatar && r.jawNewAvatar != null && a.jaw === null && a.blink === null && a.eyeContact > 0 && a.update === null && r.afterDispose?.length === 2 && r.afterDispose.every((c) => c === 'disconnect:node connect:reverb');
  console.log(ok ? 'ok  ' : 'FAIL', 'driveTalkingHead:', JSON.stringify(r)); if (!ok) bad++; await p.close();
}
await browser.close(); process.exit(bad ? 1 : 0);
