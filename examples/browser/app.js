// The demo: a conversation's audio goes to the engine at the pace it plays, a little ahead of the speakers
// (the audio the model is allowed to hear in advance); the frames that come back drive both faces.
import { Flame, loadBin } from './flame_math.js'; import { FlameView } from './flame_view.js'; import { Arkit } from '../../js/arkit.js'; import { Face2D } from './face2d.js';
const $ = id => document.getElementById(id), FPS = 25, SR = 16000;
// audio ahead of a frame -> engine settings; `ready`: frames after a frame's own start until it can be computed
// the two models. nano: face, jaw and head rotation only, always 0.16 s of audio ahead
const MODELS = { tiny: { base: '../../models/tiny/', rest: 'assets/rest.json', total: 17.4e6 }, nano: { base: '../../models/nano/', rest: 'assets/rest_nano.json', total: 2.5e6, mode: { known: 0, wait: 4, ready: 5 } } };
const MODES = { '0.64': { known: 12, wait: 4, ready: 16 }, '0.48': { known: 8, wait: 4, ready: 12 }, '0.32': { known: 4, wait: 4, ready: 8 }, '0.16': { known: 0, wait: 4, ready: 5 }, '0.08': { known: -2, wait: 2, ready: 3 }, '0': { known: -4, wait: 0, ready: 1 } };
const BARS = ['jawOpen', 'mouthFunnel', 'mouthPucker', 'mouthClose', 'mouthSmileLeft', 'mouthSmileRight', 'mouthLowerDownLeft', 'mouthUpperUpLeft', 'mouthStretchLeft', 'browInnerUp', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft', 'eyeLookDownLeft'];
const S = { ctx: null, clips: {}, stream: 0, frames: [], playing: false, t0: 0, delay: 0, sent: 0, x: null, src: null, timer: null, late: 0, lateSeen: -1, ms: 0, n: 0, last: null, cur: new Float32Array(118), fx: new Float32Array(118), gain: 1, rest: null, tick: 0, ready: false, model: 'tiny', loaded: {} };
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let flame, view, solver, face, bars = [], solvers = {}, rests = {}, eyes = null, keep = null; const wg = new Float32Array(51);
function use(model) {          // switch to a loaded model: its resting face (what the ARKit weights and the expressiveness gain are measured from) and what the page says about it
  const L = S.loaded[model], nano = model === 'nano'; S.model = model; S.ready = true; solver = solvers[model]; S.rest = rests[model]; flame.setRest(S.rest, eyes); if (!S.playing) S.cur.set(S.rest);
  $('loading').hidden = true; $('play').disabled = false; $('model').value = model; $('ahead').disabled = nano; $('s-size').textContent = `${model}: ${(L.weights / 1e6).toFixed(1)}M, ${(L.bytes / 1e6).toFixed(1)} MB`; $('s-load').textContent = (L.ms / 1000).toFixed(1) + ' s';
  $('note').textContent = nano ? 'nano moves the face, the jaw and the head. It has no blinks, eye or body motion, always uses 0.16 s of audio ahead, and gives the same motion on every run.' : 'Head, eyes and blinks are sampled, so every run moves a little differently; the lips do not change between runs.';
  if (S.playing || S.resume) { S.resume = false; start(); } else status('Ready. Press play (sound on).');          // a first switch stops playback to load the model, then picks it up again
}
function pick(model) {          // the model select: load it first if it is not here yet
  if (S.loaded[model]) return use(model); S.resume = S.playing; stop(); S.ready = false; S.want = model; $('play').disabled = true; $('bar').style.width = '0%'; $('load-size').textContent = (MODELS[model].total / 1e6).toFixed(1) + ' MB, once. It runs on your machine.'; $('load-text').textContent = 'Downloading the model…'; $('loading').hidden = false;
  worker.postMessage({ type: 'init', model, base: MODELS[model].base, total: MODELS[model].total });
}

function status(t) { $('status').textContent = t; }
worker.onmessage = e => {
  const m = e.data;
  if (m.type === 'progress') { $('bar').style.width = Math.min(100, 100 * m.bytes / m.total) + '%'; $('load-text').textContent = m.bytes >= m.total ? 'Starting the model…' : `Downloading the model: ${(m.bytes / 1e6).toFixed(1)} of ${(m.total / 1e6).toFixed(1)} MB`; }
  else if (m.type === 'ready') { if (!m.again) S.loaded[m.model] = { bytes: m.bytes, ms: m.ms, weights: m.meta.weights }; if (m.model === S.want) use(m.model); }
  else if (m.type === 'frames' && m.stream === S.stream) { for (let i = 0; i < m.count; i++) S.frames[m.first + i] = m.data.subarray(i * 118, (i + 1) * 118); if (m.count) { S.ms += m.ms; S.n += m.count; } }
  else if (m.type === 'error') { status('Error: ' + m.message); console.error(m.message); }
};

async function clip(key) {          // decoded audio, cached
  if (S.clips[key]) return S.clips[key]; status('Loading the audio…'); const b = await (await fetch(key)).arrayBuffer(); return (S.clips[key] = await S.ctx.decodeAudioData(b));
}
async function to16k(buf, speaker) {          // the channel(s) the avatar speaks, as 16 kHz mono
  const off = new OfflineAudioContext(1, Math.ceil(buf.duration * SR), SR), mono = off.createBuffer(1, buf.length, buf.sampleRate), d = mono.getChannelData(0), two = buf.numberOfChannels > 1, L = buf.getChannelData(0), R = two ? buf.getChannelData(1) : L;
  for (let i = 0; i < d.length; i++) d[i] = !two || speaker === 'both' ? (L[i] + R[i]) / 2 : speaker === 'a' ? L[i] : R[i];
  const src = off.createBufferSource(); src.buffer = mono; src.connect(off.destination); src.start(); return (await off.startRendering()).getChannelData(0);
}
function stop() {
  S.playing = false; clearInterval(S.timer); if (S.src) { try { S.src.stop(); } catch (e) {} S.src = null; } $('play').innerHTML = '▶&nbsp; Play'; $('play').classList.remove('on');
}
async function start() {
  if (!S.ready) return; stop(); S.ctx = S.ctx || new AudioContext(); await S.ctx.resume();
  const key = S.own ? 'own' : $('clip').value, buf = S.own || await clip(key), speaker = $('speaker').value, nano = S.model === 'nano', mode = MODELS[S.model].mode || MODES[$('ahead').value]; S.x = await to16k(buf, speaker);
  S.stream++; S.frames = []; S.late = 0; S.lateSeen = -1; S.ms = 0; S.n = 0; S.last = null; S.sent = 0; S.dur = buf.duration; S.mode = mode;
  worker.postMessage({ type: 'reset', stream: S.stream, model: S.model, options: { known: mode.known, wait: mode.wait, guide: +$('guide').value, smooth: 0.75, seed: (Math.random() * 2 ** 31) | 0 } });
  S.delay = (mode.ready + 1) / FPS + 0.06;          // + one frame to blend towards the next one, + room for the computation and the timer
  S.t0 = S.ctx.currentTime + 0.05; const src = S.ctx.createBufferSource(); src.buffer = buf; src.connect(S.ctx.destination); src.start(S.t0 + S.delay); S.src = src; S.playing = true; $('play').innerHTML = '■&nbsp; Stop'; $('play').classList.add('on');
  $('s-ahead').textContent = (nano ? 0.16 : +$('ahead').value).toFixed(2) + ' s'; $('s-delay').textContent = `${Math.round(S.delay * 1000)} ms (${mode.ready * 40} + 40 blend + 60 margin)`;
  const total = S.x.length + (mode.ready + 12) * 640;
  S.timer = setInterval(() => {          // the stream: only the audio that would have arrived by now
    const upto = Math.min(total, Math.floor((S.ctx.currentTime - S.t0) * SR)); if (upto <= S.sent) return; const c = new Float32Array(upto - S.sent), a = Math.min(S.sent, S.x.length), b = Math.min(upto, S.x.length); if (b > a) c.set(S.x.subarray(a, b), a - S.sent);
    S.sent = upto; worker.postMessage({ type: 'audio', stream: S.stream, samples: c }, [c.buffer]);
  }, 20);
  status(S.own ? 'Playing your audio.' : 'Playing.');
}
function loop() {
  requestAnimationFrame(loop); if (!flame) return; const f = S.cur;
  if (S.playing) {
    const tp = S.ctx.currentTime - (S.ctx.outputLatency || 0) - (S.t0 + S.delay); if (tp > S.dur + 0.3) { stop(); status(S.model === 'nano' ? 'Finished.' : 'Finished. Press play to run it again: the head, eyes and blinks are drawn anew every time.'); }
    const u = Math.max(0, tp * FPS), i = Math.floor(u), a = S.frames[i], b = S.frames[i + 1];
    if (a) { const w = b ? u - i : 0; if (b) for (let k = 0; k < 118; k++) f[k] = a[k] + w * (b[k] - a[k]); else f.set(a); S.last = a; } else if (tp > 0 && i < S.dur * FPS - 1) { if (i > S.lateSeen) { S.late++; S.lateSeen = i; } if (S.last) f.set(S.last); }
    if (++S.tick % 15 === 0 && S.n) { const ms = S.ms / S.n; $('s-ms').textContent = ms.toFixed(1) + ' ms'; $('s-cpu').textContent = (100 * ms / 40).toFixed(0) + ' %'; $('s-rt').textContent = (40 / ms).toFixed(1) + '×'; $('s-late').textContent = S.late; $('s-time').textContent = Math.max(0, tp).toFixed(1) + ' / ' + S.dur.toFixed(0) + ' s'; }
  }
  // expressiveness, applied to the frame on show (so the slider acts at once): the face's shape, the jaw and the head's and chest's motion go `gain` times as far from rest; the eyes' aim and the blinks stay as they are
  const g = S.gain, x = S.fx; x.set(f); if (g !== 1) { for (const k of [100, 101, 102, 106, 107, 108, 115, 116, 117]) x[k] = g * f[k]; for (const k of [103, 104, 105]) x[k] = S.rest[k] + g * (f[k] - S.rest[k]); }
  flame.blend(x, g); view.draw(x); let w = solver.convert(f);          // the package's converter, on the frame as the model gave it
  if (g !== 1) { for (let k = 0; k < 51; k++) wg[k] = keep[k] ? w[k] : Math.min(1, g * w[k]); w = wg; }          // expressiveness on the weights too: every shape goes g times as far, except the eyes' (blinks, lids and aim)
  face.draw(w, x);
  if (S.tick % 3 === 0 || !S.playing) bars.forEach(([el, k]) => { el.style.width = (100 * w[k]).toFixed(0) + '%'; });
}
async function init() {
  status(''); $('load-text').textContent = 'Loading the face meshes…'; const [fd, ad] = await Promise.all([loadBin('assets/', 'flame'), loadBin('assets/', 'arkit')]); for (const k of ['nano', 'tiny']) rests[k] = new Float32Array(await (await fetch(MODELS[k].rest)).json()); const rest = rests.tiny;
  flame = new Flame(fd); view = FlameView($('flame'), flame); $('renderer').textContent = view.kind === 'WebGL' ? '3D mesh' : '3D mesh, drawn without WebGL (none in this browser)'; for (const k of ['nano', 'tiny']) solvers[k] = await Arkit.load({ model: k, base: new URL('../../models/arkit/', import.meta.url).href }); solver = solvers.tiny; keep = solver.names.map(n => n.startsWith('eye')); S.cur.set(rest); S.rest = rest; { const g = ad.meta.groups, c = n => { const o = [0, 0, 0]; for (let i = 0; i < g[n][1]; i++) for (let k = 0; k < 3; k++) o[k] += ad.pts[3 * (g[n][0] + i) + k] / g[n][1]; return o; }; eyes = [c('eyeL'), c('eyeR')]; flame.setRest(rest, eyes); } face = new Face2D($('face2d'), ad, flame, ad.meta.names, rests.tiny);
  $('bars').innerHTML = BARS.map(n => `<div class="bar"><span>${n}</span><i><b></b></i></div>`).join(''); bars = [...$('bars').querySelectorAll('b')].map((el, i) => [el, solver.index[BARS[i]]]);
  S.want = 'tiny'; worker.postMessage({ type: 'init', model: 'tiny', base: MODELS.tiny.base, total: MODELS.tiny.total }); loop(); $('model').onchange = () => pick($('model').value);
  $('play').onclick = () => (S.playing ? stop() : start().catch(e => { status('Error: ' + e.message); console.error(e); }));
  for (const id of ['clip', 'speaker', 'ahead']) $(id).onchange = () => { if (id === 'clip') { S.own = null; $('file-name').textContent = ''; } if (S.playing) start(); };
  $('guide').oninput = () => { const v = +$('guide').value; $('guide-v').textContent = v.toFixed(1); S.gain = v / 2; worker.postMessage({ type: 'set', options: { guide: v } }); };          // at once on the face on show; the head's motion still to be drawn follows the new setting too (it is planned up to a second ahead)
  $('file').onchange = async e => { const fl = e.target.files[0]; if (!fl) return; S.ctx = S.ctx || new AudioContext(); try { S.own = await S.ctx.decodeAudioData(await fl.arrayBuffer()); $('file-name').textContent = fl.name; $('speaker').value = 'both'; start(); } catch (err) { status('That file could not be decoded as audio.'); } };
}
init().catch(e => { status('Error: ' + e.message); console.error(e); });
