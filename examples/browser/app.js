// The demo: the package's LipSyncNode on a recorded conversation, your own audio file or your microphone. The
// conversation plays a little late (the audio the model hears before a frame is due); the frames drive both faces.
import { Flame, loadBin } from './flame_math.js'; import { FlameView } from './flame_view.js'; import { Face2D } from './face2d.js'; import { LipSyncNode } from '../../js/web.js'; import { VERSION } from '../../js/index.js'; import { Compare } from './compare.js';
const $ = id => document.getElementById(id);
$('version').textContent = ` \u00a0·\u00a0 version ${VERSION}`;          // the package's own version, so the page never shows a stale one
// the two models (nano: face, jaw and head rotation only, always 0.16 s of audio ahead); the folder with them
let ad = null;          // the 2D face's data
const MODELS = { tiny: { rest: 'assets/rest.json', total: 17.7e6 }, nano: { rest: 'assets/rest_nano.json', total: 2.5e6 } }, BASE = new URL('../../models/', import.meta.url).href;
const BARS = ['jawOpen', 'mouthFunnel', 'mouthPucker', 'mouthClose', 'mouthSmileLeft', 'mouthSmileRight', 'mouthLowerDownLeft', 'mouthUpperUpLeft', 'mouthStretchLeft', 'browInnerUp', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft', 'eyeLookDownLeft'];
const S = { ctx: null, lip: null, clips: {}, src: null, late: null, mic: null, micNode: null, t: 0, end: 0, playing: false, model: 'tiny', want: null, cur: new Float32Array(118), fx: new Float32Array(118), gain: 1, rest: null, tick: 0 };
let flame, view, face, bars = [], rests = {}, eyes = null, keep = null, cmp = null; const wg = new Float32Array(51), cw = new Float32Array(51);          // cw: the weights on show

function status(t) { $('status').textContent = t; }
function busy(on) { for (const id of ['play', 'mic']) $(id).disabled = on; }
async function load(model) {          // the model, with the download's progress over the faces
  const L = S.lip.models[model]; if (L) { if (S.loading) { S.loading = null; $('loading').hidden = true; busy(false); } return L; }          // a download still running for another model no longer holds the page
  $('bar').style.width = '0%'; $('load-size').textContent = (MODELS[model].total / 1e6).toFixed(1) + ' MB, once. It runs on your machine.'; $('load-text').textContent = 'Downloading the model…'; $('loading').hidden = false; busy(true); S.loading = model;
  try { return await S.lip.load(model); } finally { if (S.loading === model) { S.loading = null; $('loading').hidden = true; busy(false); } }
}
function shown(model) {          // what the page says about the model on show
  const L = S.lip.models[model], nano = model === 'nano'; S.model = model; S.rest = rests[model]; flame.setRest(S.rest, eyes); if (!S.playing) { S.cur.set(S.rest); cw.fill(0); }
  $('model').value = model; $('ahead').disabled = nano; $('s-size').textContent = `${model}: ${(L.weights / 1e6).toFixed(1)}M, ${(L.bytes / 1e6).toFixed(1)} MB`; $('s-load').textContent = (L.ms / 1000).toFixed(1) + ' s';
  $('note').textContent = nano ? 'nano moves the face, the jaw and the head. It has no blinks, eye or body motion, always uses 0.16 s of audio ahead, and gives the same motion on every run.' : 'Head, eyes and blinks are sampled, so every run moves a little differently; the lips do not change between runs.';
}
async function clip(key) {          // decoded audio, cached
  if (S.clips[key]) return S.clips[key]; status('Loading the audio…'); const b = await (await fetch(key)).arrayBuffer(); return (S.clips[key] = await S.ctx.decodeAudioData(b));
}
let gen = 0;          // which press of a button is current: setup that a later press replaced stops where it is
function stop(text) {
  gen++; S.playing = false; S.want = null; if (S.src) { try { S.src.stop(); } catch (e) { /* not started */ } S.src.disconnect(); S.src = null; } if (S.late) { S.late.disconnect(); S.late = null; } if (S.split) { S.split.disconnect(); S.split = null; } if (S.micNode) { S.micNode.disconnect(); S.micNode = null; } if (S.mic) { S.mic.getTracks().forEach(t => t.stop()); S.mic = null; }
  if (S.lip) S.lip.stop(); $('play').innerHTML = '▶&nbsp; Play'; $('play').classList.remove('on'); $('mic').innerHTML = '🎤&nbsp; Microphone'; $('mic').classList.remove('on'); if (text) status(text);
}
async function audio() { S.ctx = S.ctx || new AudioContext(); await S.ctx.resume(); return S.ctx; }
async function begin(playback, g, ahead) {          // a new stream on the model and the lookahead chosen; false if a later press replaced it
  const model = $('model').value; try { await load(model); } catch (e) { if (g !== gen) return false; throw e; } if (g !== gen) return false; shown(model);
  if (!await S.lip.start({ model, ahead, expressiveness: +$('guide').value, playback, seed: null }) || g !== gen) return false;
  const L = S.lip; $('s-ahead').textContent = (model === 'nano' ? 0.16 : ahead).toFixed(2) + ' s' + (playback ? '' : ' (microphone)'); $('s-delay-label').textContent = playback ? 'Playback delayed by' : 'Face behind your voice'; $('s-delay').textContent = `${Math.round(L.delay * 1000)} ms`; return true;
}
async function play() {
  stop(); if (cmp) cmp.stop(); S.want = 'clip'; const g = gen, ctx = await audio(), speaker = $('speaker').value; let buf;
  try { buf = S.own || await clip($('clip').value || 'audio/talk_997.mp3'); } catch (e) { if (g !== gen) return; throw e; }          // a clip that failed after a later press: that press goes on
  if (g !== gen || !await begin(true, g, +$('ahead').value)) return; const L = S.lip;
  const src = ctx.createBufferSource(); src.buffer = buf; S.src = src;
  if (speaker === 'both' || buf.numberOfChannels < 2) src.connect(L.input);          // the model hears the speaker the avatar voices; you hear both, as late as the model's frames
  else { S.split = ctx.createChannelSplitter(2); src.connect(S.split); S.split.connect(L.input, speaker === 'a' ? 0 : 1); }
  S.late = ctx.createDelay(2); S.late.delayTime.value = L.delay; src.connect(S.late); S.late.connect(ctx.destination);
  const t = ctx.currentTime + 0.05; src.start(t); S.t = t + L.delay; S.end = S.t + buf.duration; S.playing = 'clip';
  $('play').innerHTML = '■&nbsp; Stop'; $('play').classList.add('on'); status(S.own ? 'Playing your audio.' : 'Playing.');
}
async function mic() {
  stop(); if (cmp) cmp.stop(); S.want = 'mic'; const g = gen, ctx = await audio(); let m;
  try { m = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } }); } catch (e) { if (g === gen) { S.want = null; status('No microphone: ' + e.message); } return; }
  if (g !== gen) { m.getTracks().forEach(t => t.stop()); return; } S.mic = m; m.getAudioTracks()[0].onended = () => { if (g === gen) stop('The microphone stopped (unplugged, or its permission was taken back).'); };
  if (!await begin(false, g, 0)) return; S.micNode = ctx.createMediaStreamSource(S.mic); S.micNode.connect(S.lip.input); S.playing = 'mic';
  $('mic').innerHTML = '■&nbsp; Stop'; $('mic').classList.add('on'); status('Listening to your microphone. Nothing is recorded or sent anywhere.');
}
function loop() {
  requestAnimationFrame(loop); if (!flame) return; const L = S.lip, f = S.cur; let w = cw;
  if (S.playing && L) {
    if (S.playing === 'clip' && L.now() > S.end + 0.3) stop(S.model === 'nano' ? 'Finished.' : 'Finished. Press play to run it again: the head, eyes and blinks are drawn anew every time.');
    const x = L.frame(), y = L.weights(); if (x) f.set(x); if (y) cw.set(y);          // null until the new stream's own frames: until then the face rests
    if (++S.tick % 15 === 0 && L.stats.frames) { const ms = L.stats.ms / L.stats.frames; $('s-ms').textContent = ms.toFixed(1) + ' ms'; $('s-cpu').textContent = (100 * ms / 40).toFixed(0) + ' %'; $('s-rt').textContent = (40 / ms).toFixed(1) + '×'; $('s-late').textContent = L.stats.late; $('s-time').textContent = S.playing === 'mic' ? 'live' : Math.max(0, L.now() - S.t).toFixed(1) + ' / ' + (S.end - S.t).toFixed(0) + ' s'; }
  }
  // expressiveness, applied to the frame on show (so the slider acts at once): the face's shape, the jaw and the head's and chest's motion go `gain` times as far from rest; the eyes' aim and the blinks stay as they are
  const g = S.gain, x = S.fx; x.set(f); if (g !== 1) { for (const k of [100, 101, 102, 106, 107, 108, 115, 116, 117]) x[k] = g * f[k]; for (const k of [103, 104, 105]) x[k] = S.rest[k] + g * (f[k] - S.rest[k]); }
  flame.blend(x, g); view.draw(x);
  if (!face && !S.noFace && L && L.names) { try { face2d(); } catch (e) { S.noFace = true; status('The 2D face is off: ' + e.message); } }          // it joins once the ARKit shape names are in
  if (!face) return;
  if (g !== 1) { for (let k = 0; k < 51; k++) wg[k] = keep[k] ? w[k] : Math.min(1, g * w[k]); w = wg; }          // expressiveness on the weights too: every shape goes g times as far, except the eyes' (blinks, lids and aim)
  face.draw(w, x);
  if (S.tick % 3 === 0 || !S.playing) bars.forEach(([el, k]) => { el.style.width = (100 * w[k]).toFixed(0) + '%'; });
}
async function init() {
  status(''); $('load-text').textContent = 'Loading the face meshes…'; let fd; [fd, ad] = await Promise.all([loadBin('assets/', 'flame'), loadBin('assets/', 'arkit')]); for (const k of ['nano', 'tiny']) rests[k] = new Float32Array(await (await fetch(MODELS[k].rest)).json());
  flame = new Flame(fd); view = FlameView($('flame'), flame); $('renderer').textContent = view.kind === 'WebGL' ? '3D mesh' : '3D mesh, drawn without WebGL (none in this browser)';
  { const g = ad.meta.groups, c = n => { const o = [0, 0, 0]; for (let i = 0; i < g[n][1]; i++) for (let k = 0; k < 3; k++) o[k] += ad.pts[3 * (g[n][0] + i) + k] / g[n][1]; return o; }; eyes = [c('eyeL'), c('eyeR')]; }
  S.cur.set(rests.tiny); S.rest = rests.tiny; flame.setRest(S.rest, eyes); loop();          // the resting head shows while the model downloads
  S.ctx = new AudioContext(); S.ctx.suspend();          // resumed by the first press of a button
  const made = LipSyncNode.create(S.ctx, { model: 'tiny', start: false, base: BASE, ort: new URL('./vendor/ort.wasm.min.mjs', import.meta.url).href, wasmPaths: new URL('./vendor/', import.meta.url).href,
    onprogress: m => { if (S.loading && m.model !== S.loading) return; const total = m.total || MODELS[m.model].total; $('bar').style.width = Math.min(100, 100 * m.bytes / total) + '%'; $('load-text').textContent = m.bytes >= total ? 'Starting the model…' : `Downloading the model: ${(m.bytes / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`; },
    onwarning: e => { S.warned = true; status(e.message.includes('ARKit') ? 'The 2D face could not load its shapes (the 3D head works): ' + e.message : e.message); console.warn(e); } });
  cmp = Compare({ ctx: S.ctx, fd, rests, clips: S.clips, base: BASE, ort: new URL('./vendor/ort.wasm.min.mjs', import.meta.url).href, wasmPaths: new URL('./vendor/', import.meta.url).href, after: made.then(() => {}, () => {}),
    before: () => { if (S.playing || S.want) stop('Stopped: the comparison below is playing.'); } });          // tiny and nano side by side, in the section below the demo: it works even if the demo's model fails
  S.lip = await made;
  S.lip.onerror = e => { stop(); status('Error: ' + e.message); console.error(e); };
  shown('tiny');
  const fail = e => { stop(); status('Error: ' + e.message); console.error(e); };
  $('play').onclick = () => (S.playing === 'clip' ? stop('Stopped.') : play().catch(fail));
  $('mic').onclick = () => (S.playing === 'mic' ? stop('Stopped.') : mic().catch(fail));
  $('model').onchange = () => {          // restart what is playing (or about to) on the new model; while idle, load it (a load that a later choice replaced is forgotten)
    const was = S.playing || S.want, m = $('model').value; stop();
    if (was === 'mic') mic().catch(fail); else if (was) play().catch(fail);
    else { const g = gen; load(m).then(() => { if (g === gen) shown(m); }, (e) => { if (g === gen) fail(e); }); }
  };
  for (const id of ['clip', 'speaker', 'ahead']) $(id).onchange = () => { if (id === 'clip') { S.own = null; $('file-name').textContent = ''; } if (S.playing === 'clip' || S.want === 'clip') play().catch(fail); };          // the microphone always runs with no audio ahead
  $('guide').oninput = () => { const v = +$('guide').value; $('guide-v').textContent = v.toFixed(1); S.gain = v / 2; S.lip.set({ expressiveness: v }); };          // at once on the face on show; the head's motion still to be drawn follows the new setting too (it is planned up to a second ahead)
  $('file').onchange = async e => { const fl = e.target.files[0], g = gen; e.target.value = ''; if (!fl) return; try { await audio(); const own = await S.ctx.decodeAudioData(await fl.arrayBuffer()); if (g !== gen) return; S.own = own; $('file-name').textContent = fl.name; $('speaker').value = 'both'; $('clip').value = ''; play().catch(fail); } catch (err) { if (g === gen) status('That file could not be decoded as audio.'); } };          // cleared, so the same file can be picked again
  $('loading').hidden = true; busy(false); $('file').disabled = false; if (!S.warned) status('Ready. Press play (sound on), or talk into your microphone.');          // the buttons work only now, with everything above in place
}
function face2d() {          // the 2D face and the weight bars, once the ARKit shape names are known (with the model, or later if its files came late)
  if (S.lip.names.join() !== ad.meta.names.join()) throw new Error('the 2D face and the ARKit converter list the shapes in different orders');
  keep = S.lip.names.map(n => n.startsWith('eye')); face = new Face2D($('face2d'), ad, flame, S.lip.names, rests.tiny);
  $('bars').innerHTML = BARS.map(n => `<div class="bar"><span>${n}</span><i><b></b></i></div>`).join(''); bars = [...$('bars').querySelectorAll('b')].map((el, i) => [el, S.lip.names.indexOf(BARS[i])]);
}
init().catch(e => { $('loading').hidden = true; status('Error: ' + e.message); if (!cmp) $('c-status').textContent = 'The page did not load: ' + e.message; console.error(e); });
