// The voice-agent page: a call to a Callable voice agent (its browser SDK, from sdk.hidoba.com) with a TalkingHead avatar
// that speaks the agent's voice through callable-lipsync. The SDK plays the agent through its own AudioWorklet node; the
// page takes that node's output before it reaches the speakers and plays it DELAY seconds late: through a plain delay as
// soon as the SDK has set up its audio, then, once the call is connected and the model is up, through a LipSyncNode
// (same delay) whose frames drive the face. Every swap keeps the delay the same, so no audio is lost, doubled or repeated,
// and the delay stays for the whole call; closing the call's audio waits for it to play out. The SDK still reports its
// playback timing (to the call service) from before the delay. It relies on the SDK playing its node straight to the
// speakers (AudioClient.audioNode in AudioClient.audioContext); if that changes, the call goes on without a face.
// The model downloads when the call connects (the plain delay plays meanwhile). The visitor brings the credential: it is cleared from the page when the call ends.
import { LipSyncNode } from '../../js/web.js';
import { driveTalkingHead } from '../../js/talkinghead.js';
import { AHEAD, FPS } from '../../js/index.js';
const $ = id => document.getElementById(id), AVATAR = 'assets/avatar.glb', BASE = new URL('../../models/', import.meta.url).href;
const ORT = new URL('./vendor/ort.wasm.min.mjs', import.meta.url).href, WASM = new URL('./vendor/', import.meta.url).href;
const MARGIN = 0.08, DELAY = (AHEAD[0.16].ready + 1) / FPS + MARGIN;          // the node's delay with 0.16 s of audio ahead (tiny and nano alike): 0.32 s
const S = { head: null, call: null, client: null, path: null, lip: null, release: null, gen: 0, hungUp: false };          // path: the plain delay
const prepared = new WeakSet(), hooked = new WeakSet(), closing = new WeakSet(), connected = new WeakSet();          // clients given the delay; clients given the model (each once); contexts the SDK closed (their close waits for the delay)
const gone = (ctx) => ctx.state === 'closed' || closing.has(ctx);
// The SDK's classic scripts declare `class CallManager`: a global binding, not a property of window
const sdk = () => (typeof CallManager !== 'undefined' ? CallManager : window.CallManager);          // eslint-disable-line no-undef

function status(t) { $('status').textContent = t; }
function face(t) { $('face').textContent = t; }          // the avatar's own line, so the SDK's status messages do not hide it
function calling(on) { $('call').disabled = on; $('hangup').disabled = !on; for (const id of ['key', 'partner', 'character', 'model']) $(id).disabled = on; }
function prepare(client) {          // the SDK has its audio: the player -> a plain delay -> the speakers, from its first sound
  if (prepared.has(client) || !client.audioNode || !client.audioContext || gone(client.audioContext)) return;
  if (!S.head) { prepared.add(client); face(S.avatarFailed ? 'The avatar did not load: calls go without a face.' : 'The avatar was still loading: this call goes without a face.'); return; }          // no delay either, even if the avatar comes later
  prepared.add(client); unhook(); const ctx = client.audioContext;
  try { client.audioNode.disconnect(ctx.destination); } catch (e) { return; }          // not (yet) playing to the speakers: a connection attempt that failed, or an SDK that plays another way (then: no face)
  face('');
  S.client = client; const d = ctx.createDelay(1); d.delayTime.value = DELAY; client.audioNode.connect(d); d.connect(ctx.destination); S.path = d;
  let closed = null; const close = ctx.close.bind(ctx);
  ctx.close = () => { closing.add(ctx); if (!closed) closed = new Promise((ok) => setTimeout(ok, (DELAY + (ctx.outputLatency || 0) + (ctx.baseLatency || 0) + 0.1) * 1000)).then(close).catch(() => {}); return closed; };          // once, however often the SDK asks
  const bg = ctx.createDelay(1), play = client.playSecondaryTrack; bg.delayTime.value = DELAY; bg.connect(ctx.destination);          // its background track, if the agent has one: as late as the voice
  const n0 = client.secondarySourceNode; if (n0) { try { n0.disconnect(ctx.destination); n0.connect(bg); } catch (e) { /* not playing there */ } }          // one already playing
  if (typeof play === 'function') client.playSecondaryTrack = function (...a) { const r = play.apply(this, a), n = this.secondarySourceNode; if (n) { try { n.disconnect(ctx.destination); if (gone(ctx)) n.stop(); else n.connect(bg); } catch (e) { /* played another way */ } } return r; };          // none once the call is closing          // the SDK closes it as the call ends: the delayed tail plays first
}
async function hook(client) {          // the call is connected: the model in, the face on it
  if (client !== S.client || !S.path || hooked.has(client)) return;
  hooked.add(client); const g = ++S.gen, ctx = client.audioContext, model = $('model').value;
  let lip; face('Loading the face model…');
  try { lip = await LipSyncNode.create(ctx, { model, ahead: 0.16, margin: MARGIN, base: BASE, ort: ORT, wasmPaths: WASM, onwarning: e => { if (g === S.gen) face(e.message); console.warn(e); },
    onprogress: m => { if (g === S.gen && m.total) face(`Loading the face model: ${Math.round(100 * m.bytes / m.total)}%`); } }); }
  catch (e) { if (g === S.gen) face('The face is off for this call: ' + e.message); console.error(e); return; }          // the plain delay stays: nothing to hear
  if (g !== S.gen || client !== S.client || gone(ctx) || S.hungUp || !S.call) { lip.dispose(); return; }          // the call ended (or is ending), or another began, while the model loaded
  if (Math.abs(lip.delay - DELAY) > 1e-6) { lip.dispose(); face('The face is off for this call (its delay is not the page\'s).'); return; }
  lip.onerror = e => { console.error(e); if (S.lip === lip && (!lip.running || lip.dead)) { face('The face stopped: ' + e.message); off(); } };          // only when the node really stopped
  const old = S.path;
  try { lip.output.connect(ctx.destination); client.audioNode.connect(lip.input); } catch (e) { lip.dispose(); console.error(e); return; }          // the SDK let go of its node meanwhile: the plain delay stays
  try { client.audioNode.disconnect(old); } catch (e) { /* not connected any more */ }
  S.path = null;
  setTimeout(() => old.disconnect(), DELAY * 1000 + 100);          // the plain delay plays out what it holds first
  S.lip = lip; S.release = driveTalkingHead(S.head, lip, { audio: false }); if ($('face').textContent.startsWith('Loading')) face('');          // the call's audio is not TalkingHead's
}
function off() {          // the model out, mid-call: back to a plain delay (the node plays out what it holds first, the face with it)
  const c = S.client, lip = S.lip, release = S.release; S.lip = null; S.release = null; if (!lip) return;
  if (c && !gone(c.audioContext)) {
    try { c.audioNode.disconnect(lip.input); } catch (e) { /* already */ }
    const d = c.audioContext.createDelay(1); d.delayTime.value = DELAY; c.audioNode.connect(d); d.connect(c.audioContext.destination); S.path = d;
  }
  setTimeout(() => { if (release) release(); lip.dispose(); }, DELAY * 1000 + 100);
}
function unhook() {          // that call's audio is ours no more (it ended, or a new connection attempt replaces it): what is in the delays plays out, the face with it
  S.gen++; const lip = S.lip, path = S.path, release = S.release; S.lip = null; S.path = null; S.client = null; S.release = null;
  setTimeout(() => { if (release) release(); if (lip) lip.dispose(); if (path) path.disconnect(); }, DELAY * 1000 + 100);
}
function watch(mgr) {          // the delay goes in as soon as the SDK has its audio (it makes a new client per connection attempt)
  const tick = () => { if (S.call !== mgr || connected.has(mgr)) return; if (mgr.client) prepare(mgr.client); setTimeout(tick, 20); };          // until the call connects (a reconnect keeps its client)
  tick();
}
function ended(text) { if (S.lost && text === 'Call ended.') text = 'The connection was lost (the SDK could not reconnect). Call again.'; const clear = S.wasConnected; S.lost = false; S.call = null; S.hungUp = false; calling(false); unhook(); if (clear) $('key').value = ''; S.wasConnected = false; face(''); if (text) status(text); }          // a call that never connected keeps the key, to try again; the call is no longer current: its late callbacks are ignored
async function call() {
  const key = $('key').value.trim(), partner = $('partner').value.trim(), character = $('character').value.trim(), Call = sdk();
  if (!key || !partner || !character) { status('Fill in your API key, partner and character.'); return; }
  if (!Call) { status('The Callable SDK did not load (sdk.hidoba.com). Check your connection or content blockers.'); return; }
  calling(true); status('Calling…'); face(''); S.hungUp = false; S.called = true;
  const mine = () => S.call === mgr;          // callbacks of a call that a later one replaced are ignored
  let mgr;
  try { mgr = new Call({
    onCallStart: () => {}, onStatusUpdate: t => { if (!mine() || (S.hungUp && /error/i.test(t))) return; status(t); if (/unable to reconnect/i.test(t)) { S.lost = true; hangUp(); } },          // the SDK gives up without a callback: the call is over
    onCallError: () => { if (mine()) ended(S.hungUp ? 'Call ended.' : null); },
    onHangUp: () => { if (mine()) ended('Call ended.'); },
    onConnected: () => { if (!mine()) return; connected.add(mgr); S.wasConnected = true; status('Connected. Talk to the agent.'); try { if (mgr.client) { prepare(mgr.client); hook(mgr.client).catch(e => console.error(e)); } } catch (e) { console.error(e); } },          // nothing may throw back into the SDK
  }); } catch (e) { calling(false); status('Could not start the call: ' + (e.message || e)); return; }
  S.call = mgr; watch(mgr);
  try { await mgr.handleCall2(partner, character, key); } catch (e) { if (mine()) ended(S.hungUp ? 'Call ended.' : 'Could not start the call: ' + (e.message || e)); }
}
function hangUp() {
  const mgr = S.call, client = mgr && mgr.client; if (!mgr || S.hungUp) return; S.hungUp = true; $('hangup').disabled = true;
  setTimeout(() => { if (S.call !== mgr) return; try { if (client && !client.isStopping && client.audioContext && client.audioContext.state !== 'closed') client.stopAudio(); } catch (e) { console.error(e); } ended('Call ended.'); }, 1500);          // the SDK may not answer (after it gave up reconnecting, or if hanging up throws): its audio is stopped here
  mgr.hangUp();          // onHangUp may run in here, which ends the call
}
async function init() {
  const q = new URLSearchParams(location.search); for (const id of ['partner', 'character']) if (q.get(id)) $(id).value = q.get(id);          // never the key in a URL
  $('call').onclick = () => call(); $('hangup').onclick = () => hangUp(); calling(false);          // a call does not wait for the avatar
  try {          // the call does not need the avatar: without it, it just has no face (and no delay)
    const { TalkingHead } = await import('talkinghead');
    const head = new TalkingHead($('avatar'), { lipsyncModules: [], cameraView: 'head', cameraRotateEnable: true, avatarMood: 'neutral', modelFPS: 60 });
    await head.showAvatar({ url: AVATAR, body: 'F', avatarMood: 'neutral' }, e => { if (e.lengthComputable) $('bar').style.width = (100 * e.loaded / e.total) + '%'; });
    S.head = head; if (!S.called) status('Paste your Callable API key, then call.');          // not over a call (or its outcome)
  } catch (e) { S.avatarFailed = true; face('The avatar did not load (' + e.message + '); calls go on without a face.'); console.error(e); }
  $('loading').hidden = true;
}
init();
