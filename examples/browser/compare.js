// tiny and nano side by side: one LipSyncNode each (each its own worker) on the same audio, at the same moment. The audio
// plays as late as the slower of the two needs, and each face shows its own frame for what is being heard. "Head motion"
// off holds the chest, the neck and the body's travel at rest, so only the face moves.
import { Flame } from './flame_math.js'; import { FlameView } from './flame_view.js'; import { LipSyncNode } from '../../js/web.js';
const $ = id => document.getElementById(id);
const MOVE = [100, 101, 102, 106, 107, 108, 115, 116, 117];          // the chest's rotation, the neck's (the head's), the travel
const TOTAL = { tiny: 17.7e6, nano: 2.5e6 };

// o: { ctx (the page's AudioContext), fd (the FLAME mesh data), rests {tiny, nano}, clips (the page's decoded-audio cache), base, ort, wasmPaths,
//   after (a promise that settles once the demo's own model has loaded or failed), before() (called as the comparison starts: the demo above stops) }.
//   Returns { stop() }.
export function Compare(o) {
  const box = $('compare'), sides = ['tiny', 'nano'].map(model => ({ model, canvas: $('c-' + model), rest: o.rests[model], cur: new Float32Array(o.rests[model]), fx: new Float32Array(118), lip: null }));
  let gen = 0, playing = false, starting = false, src = null, late = null, split = null, end = 0, D = 0, load = null, looping = false;
  const status = t => { $('c-status').textContent = t; };
  function stop(text) {
    gen++; playing = starting = false;
    for (const n of [src, late, split]) if (n) { try { if (n === src) n.stop(); } catch (e) { /* not started */ } n.disconnect(); }
    src = late = split = null; for (const s of sides) if (s.lip) s.lip.stop();
    $('c-play').innerHTML = '▶&nbsp; Play both'; $('c-play').classList.remove('on'); if (text) status(text);
  }
  // On first opening: the two heads, then the two models. One load at a time: while one runs, opening again waits for it. After it, a model
  // that failed to load, or whose worker died, loads again on the next opening (the other one stays).
  function setup() {
    if (load && !load.done) return load.p;
    for (const s of sides) if (s.lip && s.lip.dead) { s.lip.dispose(); s.lip = null; }
    const need = sides.filter(s => !s.lip); if (!need.length) return load.p;
    for (const s of sides) if (!s.view) { s.flame = new Flame(o.fd); s.view = FlameView(s.canvas, s.flame); }
    const a = load = { done: false }, got = Object.fromEntries(need.map(s => [s.model, [0, TOTAL[s.model]]]));          // [bytes, total] per model loading, the total as the worker counts it once it says
    const progress = m => {
      if (a !== load || !got[m.model]) return; got[m.model] = [m.bytes, m.total || TOTAL[m.model]]; let b = 0, total = 0; for (const [x, t] of Object.values(got)) { b += x; total += t; }
      $('c-bar').style.width = Math.min(100, 100 * b / total) + '%'; $('c-load-text').textContent = b >= total ? 'Starting the models…' : `Downloading the models: ${(b / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
    };
    $('c-bar').style.width = '0%'; $('c-load-text').textContent = 'Waiting for the demo above to load its model…'; $('c-loading').hidden = false; $('c-play').disabled = true; status('');
    a.p = o.after.then(() => { if (a === load) $('c-load-text').textContent = 'Downloading the models…'; }).then(() => Promise.allSettled(need.map(async s => {          // after the demo's own model has settled (so tiny downloads once), and done only once every model has
      const lip = await LipSyncNode.create(o.ctx, { model: s.model, start: false, arkit: false, base: o.base, ort: o.ort, wasmPaths: o.wasmPaths, onprogress: progress });
      s.lip = lip; lip.onerror = e => { stop('Error: ' + e.message + (lip.dead ? '. Close and open this section to load the model again.' : '')); if (lip.dead) $('c-play').disabled = true; console.error(e); };
    }))).then(results => {
      a.done = true; const bad = results.find(r => r.status === 'rejected');
      if (bad) {          // one model failed: the other one from this load goes too, and the next opening tries both again
        for (const s of need) if (s.lip) { s.lip.dispose(); s.lip = null; }
        $('c-loading').hidden = true; status('The comparison could not start: ' + bad.reason.message + '. Close and open this section to try again.'); console.error(bad.reason); throw bad.reason;
      }
      $('c-loading').hidden = true;
      if (sides.some(s => !s.lip || s.lip.dead)) { status('A model stopped while loading. Close and open this section to load it again.'); return; }
      $('c-play').disabled = false; status('Ready. Press play (sound on).');
    });
    return a.p;
  }
  async function play() {          // an error stops only the play it belongs to, not a later one that replaced it
    o.before(); stop(); starting = true; const g = gen;
    try { await run(g); } catch (e) { if (g === gen) fail(e); else console.error(e); }
  }
  async function run(g) {
    const ctx = o.ctx; await ctx.resume(); const key = $('c-clip').value, ahead = +$('c-ahead').value;
    let buf = o.clips[key]; if (!buf) { status('Loading the audio…'); const b = await (await fetch(key)).arrayBuffer(); if (g !== gen) return; buf = o.clips[key] = await ctx.decodeAudioData(b); }
    if (g !== gen) return; const [tiny, nano] = sides.map(s => s.lip);
    const ok = await Promise.all([tiny.start({ model: 'tiny', ahead, seed: null }), nano.start({ model: 'nano' })]); if (g !== gen) return;
    if (!ok.every(Boolean)) return stop('Stopped.');
    D = Math.max(tiny.delay, nano.delay); const speaker = $('c-speaker').value;
    src = ctx.createBufferSource(); src.buffer = buf;
    for (const s of sides) {          // the models hear the speaker the avatars voice, and you hear both, as late as the slower model's frames
      if (speaker === 'both' || buf.numberOfChannels < 2) src.connect(s.lip.input);
      else { if (!split) { split = ctx.createChannelSplitter(2); src.connect(split); } split.connect(s.lip.input, speaker === 'a' ? 0 : 1); }
    }
    late = ctx.createDelay(2); late.delayTime.value = D; src.connect(late); late.connect(ctx.destination);
    const t = ctx.currentTime + 0.05; src.start(t); end = t + D + buf.duration; playing = true; starting = false;
    $('c-play').innerHTML = '■&nbsp; Stop'; $('c-play').classList.add('on'); status(`Playing. tiny with ${ahead.toFixed(2)} s of audio ahead, nano with 0.16 s.`);
  }
  function loop() {
    if (!box.open) { looping = false; return; } requestAnimationFrame(loop);
    const head = $('c-head').checked, now = playing ? sides[0].lip.now() : 0;
    if (playing && now > end + 0.3) stop('Finished. Press play to run it again: tiny\'s head, eyes and blinks are drawn anew every time, nano\'s motion is the same on every run.');
    for (const s of sides) {
      if (playing) { const x = s.lip.frame(now + s.lip.lead - D + s.lip.delay); if (x) s.cur.set(x); }          // the frame for the audio heard `lead` from now: it enters the speakers D s after both models
      const f = s.fx; f.set(s.cur); if (!head) for (const k of MOVE) f[k] = s.rest[k];
      s.flame.blend(f); s.view.draw(f);
    }
  }
  box.addEventListener('toggle', () => {
    if (!box.open) { stop(playing || starting ? 'Stopped.' : null); return; }          // also calls off a play still starting
    setup().catch(() => {}); if (!looping) { looping = true; requestAnimationFrame(loop); }
  });
  const fail = e => { stop('Error: ' + e.message); console.error(e); };
  $('c-play').onclick = () => (playing ? stop('Stopped.') : play());
  for (const id of ['c-clip', 'c-speaker', 'c-ahead']) $(id).onchange = () => { if (playing || starting) play(); };          // a play still starting starts again with the new choice
  for (const a of document.querySelectorAll('a[href="#compare"]')) a.addEventListener('click', () => { box.open = true; });
  if (location.hash === '#compare') box.open = true;
  if (box.open) box.dispatchEvent(new Event('toggle'));
  return { stop: () => stop(playing || starting ? 'Stopped: the demo above is playing.' : null) };
}
