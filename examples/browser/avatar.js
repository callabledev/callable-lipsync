// The avatar page: one conversation (or your file, or your microphone) driving two TalkingHead avatars side by side,
// one by callable-lipsync (the package's LipSyncNode and driveTalkingHead) and one by HeadAudio, each set up as its
// README says. You hear the audio once, as late as callable-lipsync needs; HeadAudio hears it 0.1 s before you do, the
// upper end of the 50-100 ms its README recommends. Between clips the left avatar's model runs on silence, so it
// keeps blinking, looking and moving like someone listening; the right one has TalkingHead's own idle motion.
import { TalkingHead } from 'talkinghead';
import { NeutralToneMapping } from 'three';
import { LipSyncNode } from '../../js/web.js';
import { VERSION } from '../../js/index.js';
import { driveTalkingHead } from '../../js/talkinghead.js';
const $ = id => document.getElementById(id), HA = 'https://cdn.jsdelivr.net/npm/@met4citizen/headaudio@1.1.0/dist/', HA_LEAD = 0.1, AVATAR = 'assets/avatar.glb';
$('version').textContent = `callable-lipsync ${VERSION}`;
const MODELS = { tiny: 17.7e6, nano: 2.5e6 }, BASE = new URL('../../models/', import.meta.url).href;
const S = { ctx: null, lip: null, ha: null, heads: [], clips: {}, nodes: [], mic: null, playing: null, want: null, end: 0, own: null };
let gen = 0, loads = 0;          // gen: which press of a button is current (setup that a later press replaced stops where it is); loads: downloads running

function status(t) { $('status').textContent = t; }
function busy(on) { for (const id of ['play', 'mic']) $(id).disabled = on; }
const LIGHT = { lightAmbientIntensity: 0.6, lightDirectColor: 0xfff0e0, lightDirectIntensity: 2.2, lightDirectPhi: 0.7, lightDirectTheta: 0.4 };          // a soft warm key light (TalkingHead's default, a strong bluish one, washes this avatar's skin out)
function head(el) {          // a TalkingHead with the avatar, no lip sync of its own
  const h = new TalkingHead(el, { audioCtx: S.ctx, lipsyncModules: [], cameraView: 'head', cameraRotateEnable: true, avatarMood: 'neutral', modelFPS: 60, ...LIGHT });
  for (const m of Object.values(h.animMoods)) for (const a of m.anims) if (a.name === 'pose') a.alt = [{ delay: [5000, 30000], vs: { pose: ['straight'] } }];          // it stands straight: the other standing poses shift the hips and the head out of the picture
  h.renderer.toneMapping = NeutralToneMapping;          // skin tones as they are (ACES shifts them)
  h.scene.environmentIntensity = 0.6;          // TalkingHead's own room light, softer
  return h;
}
async function clip(key) { if (S.clips[key]) return S.clips[key]; status('Loading the audio…'); return (S.clips[key] = await S.ctx.decodeAudioData(await (await fetch(key)).arrayBuffer())); }
function stop(text) {
  gen++; for (const n of S.nodes) { try { if (n.stop) n.stop(); } catch (e) { /* not started */ } n.disconnect(); } S.nodes = [];
  if (S.mic) { S.mic.getTracks().forEach(t => t.stop()); S.mic = null; } S.playing = null; S.want = null;
  $('play').innerHTML = '▶&nbsp; Play'; $('play').classList.remove('on'); $('mic').innerHTML = '🎤&nbsp; Microphone'; $('mic').classList.remove('on'); if (text) status(text);
}
async function model(g, playback) {          // a new stream on the model chosen (downloaded first if need be); false if a later press replaced it
  const m = $('model').value;
  if (S.lip.models[m]) busy(false);          // a download for another choice no longer holds the buttons
  if (!S.lip.models[m]) { status(`Downloading ${m} (${(MODELS[m] / 1e6).toFixed(1)} MB, once)…`); loads++; busy(true); try { await S.lip.load(m); } finally { if (--loads === 0) busy(false); } }
  if (g !== gen) return false;
  return (await S.lip.start({ model: m, ahead: playback ? 0.16 : 0, playback })) && g === gen;
}
function feed(mono, playback) {          // the voice the avatars speak: to callable-lipsync now, to HeadAudio as late as its lead allows (a microphone: as late as ours, both faces the same time behind you)
  mono.connect(S.lip.input); const d = S.ctx.createDelay(2); d.delayTime.value = playback ? Math.max(0, S.lip.delay - HA_LEAD) : S.lip.delay; mono.connect(d); d.connect(S.ha); S.nodes.push(d);
}
async function play() {
  stop(); S.want = 'clip'; const g = gen;
  try { await playing(g); } catch (e) { if (g === gen) throw e; }          // a failure of a press a later one replaced is forgotten
}
async function playing(g) {
  await S.ctx.resume(); const buf = S.own || await clip($('clip').value || 'audio/talk_997.mp3'); if (g !== gen || !await model(g, true)) return;
  const speaker = $('speaker').value, src = S.ctx.createBufferSource(); src.buffer = buf; S.nodes.push(src);
  let mono = src; if (speaker !== 'both' && buf.numberOfChannels > 1) { const split = S.ctx.createChannelSplitter(2), one = S.ctx.createGain(); src.connect(split); split.connect(one, speaker === 'a' ? 0 : 1); mono = one; S.nodes.push(split, one); }
  feed(mono, true);
  const late = S.ctx.createDelay(2); late.delayTime.value = S.lip.delay; src.connect(late); late.connect(S.ctx.destination); S.nodes.push(late);          // what you hear: both speakers, as late as the faces
  const t = S.ctx.currentTime + 0.05; src.start(t); S.end = t + S.lip.delay + buf.duration; S.playing = 'clip';
  $('play').innerHTML = '■&nbsp; Stop'; $('play').classList.add('on'); status(S.own ? 'Playing your audio.' : 'Playing.');
}
async function mic() {
  stop(); S.want = 'mic'; const g = gen;
  try { await listening(g); } catch (e) { if (g === gen) throw e; }
}
async function listening(g) {
  await S.ctx.resume(); let m;
  try { m = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } }); } catch (e) { if (g === gen) { S.want = null; status('No microphone: ' + e.message); } return; }
  if (g !== gen) { m.getTracks().forEach(t => t.stop()); return; }
  S.mic = m; m.getAudioTracks()[0].onended = () => { if (g === gen) stop('The microphone stopped (unplugged, or its permission was taken back).'); };
  if (!await model(g, false)) return;
  const src = S.ctx.createMediaStreamSource(m); S.nodes.push(src); feed(src, false); S.playing = 'mic';
  $('mic').innerHTML = '■&nbsp; Stop'; $('mic').classList.add('on'); status(`Both avatars follow your microphone, ${Math.round(S.lip.delay * 1000)} ms behind you. Nothing is recorded or sent anywhere.`);
}
function watch() { requestAnimationFrame(watch); if (S.playing === 'clip' && S.lip.now() > S.end + 0.3) stop('Finished.'); }
async function init() {
  S.ctx = new AudioContext(); S.ctx.suspend();          // resumed by the first press of a button
  const progress = (t, f) => { $('load-text').textContent = t; if (f != null) $('bar').style.width = Math.min(100, 100 * f) + '%'; };
  progress('Loading the avatars…', 0);
  S.heads = [head($('ours')), head($('theirs'))];
  const got = [0, 0]; await Promise.all(S.heads.map((h, i) => h.showAvatar({ url: AVATAR, body: 'F', avatarMood: 'neutral' }, e => { if (e.lengthComputable) { got[i] = e.loaded / e.total; progress('Loading the avatars…', (got[0] + got[1]) / 4); } }).then(() => h.setPoseFromTemplate(h.poseTemplates.straight, 1))));          // straight from the start (TalkingHead starts each avatar in its side pose)
  progress('Downloading the model…', 0.5);
  S.lip = await LipSyncNode.create(S.ctx, { model: 'tiny', base: BASE, ort: new URL('./vendor/ort.wasm.min.mjs', import.meta.url).href, wasmPaths: new URL('./vendor/', import.meta.url).href,
    onprogress: m => { if (m.model === 'tiny' && !S.ready) { const total = m.total || MODELS.tiny; progress(`Downloading the model: ${(m.bytes / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`, 0.5 + 0.4 * m.bytes / total); } },
    onwarning: e => { status(e.message); console.warn(e); } });          // its stream runs from the first press on, on silence between clips
  S.lip.onerror = e => { stop(); status('Error: ' + e.message); console.error(e); };
  driveTalkingHead(S.heads[0], S.lip, { audio: false, shapes: { cheekPuff: 0.3 } });          // the page feeds the node itself; this avatar's cheekPuff is a full balloon, so a third of it
  progress('Loading HeadAudio…', 0.95);
  await S.ctx.audioWorklet.addModule(HA + 'headworklet.min.mjs'); const { HeadAudio } = await import(HA + 'headaudio.min.mjs');
  S.ha = new HeadAudio(S.ctx); await S.ha.loadModel(HA + 'model-en-mixed.bin');          // its defaults, as in its README
  const theirs = S.heads[1]; S.ha.onvalue = (key, value) => { if (theirs.mtAvatar[key]) Object.assign(theirs.mtAvatar[key], { newvalue: value, needsUpdate: true }); }; theirs.opt.update = S.ha.update.bind(S.ha);
  const fail = e => { stop(); status('Error: ' + e.message); console.error(e); };
  $('play').onclick = () => (S.playing === 'clip' ? stop('Stopped.') : play().catch(fail));
  $('mic').onclick = () => (S.playing === 'mic' ? stop('Stopped.') : mic().catch(fail));
  for (const id of ['clip', 'speaker', 'model']) $(id).onchange = () => {          // restart what plays (or is about to) with the new choice
    if (id === 'clip') { S.own = null; $('file-name').textContent = ''; }
    const was = S.playing || S.want; if (was === 'clip') play().catch(fail); else if (was === 'mic' && id === 'model') mic().catch(fail);
    else if (id === 'model') { stop(); const g = gen; model(g, true).then((ok) => { if (ok) status('Ready.'); }, (e) => { if (g === gen) fail(e); }); }          // idle: the left avatar listens with the new model
  };
  $('file').onchange = async e => { const fl = e.target.files[0], g = gen; e.target.value = ''; if (!fl) return; try { await S.ctx.resume(); const own = await S.ctx.decodeAudioData(await fl.arrayBuffer()); if (g !== gen) return; S.own = own; $('file-name').textContent = fl.name; $('speaker').value = 'both'; $('clip').value = ''; play().catch(fail); } catch (err) { if (g === gen) status('That file could not be decoded as audio.'); } };
  S.ready = true; $('loading').hidden = true; busy(false); $('file').disabled = false; status('Ready. Press play (sound on), or talk into your microphone.');
  watch();
}
init().catch(e => { $('loading').hidden = true; status('Error: ' + e.message); console.error(e); });
