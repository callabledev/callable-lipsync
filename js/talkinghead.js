// callable-lipsync driving a TalkingHead avatar (github.com/met4citizen/TalkingHead, MIT): its face (the ARKit blend
// shapes), head, upper body and eyes, from the speech it plays.
//
//   import { TalkingHead } from 'talkinghead';
//   import { LipSyncNode } from 'callable-lipsync/web';
//   import { driveTalkingHead } from 'callable-lipsync/talkinghead';
//   const ctx = new AudioContext({ sampleRate: 24000 });      // the stream's rate, if you stream to TalkingHead (see below)
//   const head = new TalkingHead(el, { audioCtx: ctx, lipsyncModules: ['en'] }); await head.showAvatar({ url: 'avatar.glb' });
//   const lip = await LipSyncNode.create(ctx);
//   const release = driveTalkingHead(head, lip);      // head.speakAudio(), its streaming and its TTS now animate through the model
//
// What TalkingHead plays (its speech and its stream) goes through the node: the model hears it `lip.delay` seconds before
// you do, so TalkingHead's own events (subtitles, word timings, the end of speech) come that much before the sound, and
// audio already in the delay still plays after it stops. Other audio can feed `lip.input` too (pass { audio: false } to
// leave TalkingHead's audio alone). Each animation frame the weights go in as TalkingHead "realtime" values, which
// override its own lip sync (it still needs a lipsync module for its text and word timings), its moods and emoji faces,
// and, with tiny, its blinks, looks and body turns; its hands and the rest of its body animation go on. TalkingHead's own
// nod to the loudness of its speech hears the audio before the delay, so it comes lip.delay seconds early. While the node
// has no frame (before the first, just after start(), or once it stopped) TalkingHead has the face back. nano has no blinks, gaze or upper
// body: with it those stay TalkingHead's. A new avatar (showAvatar) is picked up as it comes, and so are the new nodes
// TalkingHead makes when a stream asks for another sample rate. Give TalkingHead your AudioContext (its `audioCtx` option)
// and make the node in it: otherwise such a stream makes TalkingHead close its context and the node with it. The avatar
// needs ARKit blend shapes (TalkingHead's own avatars have them). Make that AudioContext at the sample rate of what TalkingHead
// streams (or resample it before streamAudio): in a shared context its stream is not resampled. The gain nodes of each
// graph TalkingHead builds stay routed until release (a stream may still play through an older one).

// TalkingHead's head and body turns, from the frame's neck and chest rotations (radians; small, so axis-angle = Euler)
const HEAD = [['headRotateX', 106], ['headRotateY', 107], ['headRotateZ', 108]], BODY = [['bodyRotateX', 100], ['bodyRotateY', 101], ['bodyRotateZ', 102]];
// TalkingHead turns the spine by a share of bodyRotate (x: 1/2 + 1/8 + 1/24, y: 1/2 + 1/2 + 1/4, z: 1/12 + 1/12 + 1/24), from
// the hips up, and the head bone by headRotate + bodyRotate. bodyRotate is the model's chest as it is (divided by the share,
// a sideways lean of the chest became a 5x larger one from the hips that slid the head out of the picture), and
// headRotate = chest + neck - (1 + share) * bodyRotate turns the head to chest + neck, as in the model.
const SHARE = [1 / 2 + 1 / 8 + 1 / 24, 1 / 2 + 1 / 2 + 1 / 4, 1 / 12 + 1 / 12 + 1 / 24];
// its own shapes that would add to ours: the mouth mixes and the visemes always, the eye mixes while the model has the eyes
const QUIET = ['mouthOpen', 'mouthSmile', 'viseme_sil', 'viseme_PP', 'viseme_FF', 'viseme_TH', 'viseme_DD', 'viseme_kk', 'viseme_CH', 'viseme_SS', 'viseme_nn', 'viseme_RR', 'viseme_aa', 'viseme_E', 'viseme_I', 'viseme_O', 'viseme_U'];
const QUIET_EYES = ['eyesClosed', 'eyesLookUp', 'eyesLookDown'];
// TalkingHead's eye contact (read each time it plans a look): off while the model has the eyes. Its head moves are fixed
// when it starts, so they stay; the model's head turns override them while it has frames.
const LOOKS = ['avatarIdleEyeContact', 'avatarSpeakingEyeContact'];
const isEye = (n) => n.startsWith('eyeBlink') || n.startsWith('eyeLook');          // blinks and gaze; eyeSquint and eyeWide are expression, always the model's
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// options: audio (default true: route TalkingHead's speech and stream through the node), head (default true: the head and
// body turns), eyes (default true: blinks and gaze from the model, with tiny; false leaves them to TalkingHead), gain
// (default 1: how far the face and head move), shapes (each blend shape's own gain on top, e.g. { cheekPuff: 0.3 }: rigs
// differ in how far a shape goes; gain and shapes leave the blinks and gaze as they are). Returns a function that gives the avatar back to TalkingHead.
export function driveTalkingHead(head, lip, { audio = true, head: turns = true, eyes = true, gain = 1, shapes = {} } = {}) {
  if (!head || !head.opt) throw new Error('callable-lipsync: driveTalkingHead needs a TalkingHead');          // before showAvatar too: the avatar is picked up when it comes
  if (audio && (head.audioCtx !== lip.ctx || head.opt.audioCtx !== lip.ctx)) throw new Error('callable-lipsync: make one AudioContext and give it to both: new TalkingHead(el, { audioCtx: ctx }) and LipSyncNode.create(ctx) (or pass { audio: false })');
  let mt = null, set = null, names = null, eyesOn = null, active = false, outTo = null, warned = false, bare = false, released = false;
  const routed = new Map();          // TalkingHead's gain nodes sent into the node -> the reverb each played to
  const before = head.opt.update, limits = new Map(), looks = new Map();

  function free(all) {          // realtime off on what we set (all: also the eye shapes); TalkingHead eases them home (base 0: some have no baseline and would stay put)
    if (!set) return;
    const back = (m) => { m.realtime = null; if (m.baseline == null) m.base = 0; m.needsUpdate = true; };
    for (const [m, , eye] of set.shapes) if (all || !eye || !eyesOn) back(m);
    for (const m of [...set.quiet, ...set.quietEyes, ...set.rot.map(([r]) => r)]) back(m);
    active = false;
  }
  function eyesTo(on) {          // hand the eyes to the model (on) or back to TalkingHead
    if (on === eyesOn) return; eyesOn = on;
    if (on) {
      const av = head.avatar || {};          // the avatar these belong to, so they go back onto it (not onto a newer one)
      for (const k of LOOKS) { looks.set(k, [head.opt[k], av, own(av, k), av[k]]); head.opt[k] = 0; if (own(av, k)) av[k] = 0; }
      for (const k of ['eyeBlinkLeft', 'eyeBlinkRight']) if (mt[k] && !limits.has(k)) { limits.set(k, mt[k].limit); mt[k].limit = null; }          // its limit mixes the brows into the lids: a frown would half-close the eyes
    } else {
      for (const [k, [o, av, wasOwn, v]] of looks) { head.opt[k] = o; if (wasOwn) av[k] = v; } looks.clear();
      for (const [k, l] of limits) if (mt[k]) mt[k].limit = l; limits.clear();
      if (set) for (const [m, , eye] of set.shapes) if (eye) { m.realtime = null; m.needsUpdate = true; } if (set) for (const m of set.quietEyes) { m.realtime = null; m.needsUpdate = true; }
    }
  }
  function build() {          // what we set on the avatar now shown
    const get = (list) => list.map((n) => mt[n]).filter(Boolean);
    set = { shapes: (names || []).map((n, i) => [mt[n], i, isEye(n), gain * (shapes[n] ?? 1)]).filter(([m]) => m), quiet: get(QUIET), quietEyes: get(QUIET_EYES),
      rot: turns ? [...HEAD, ...BODY].filter(([n]) => mt[n]).map(([n, k]) => [mt[n], k, BODY.some(([b]) => b === n)]) : [] };
  }
  function bind() {          // (again) for the avatar now shown: its morph targets, and the shape names the node knows
    if (mt === head.mtAvatar && names === lip.names) return;
    names = lip.names;
    if (mt && mt !== head.mtAvatar) {          // a new avatar: the old one's settings go back, and the values TalkingHead copied over to it are cleared
      const on = eyesOn; eyesTo(false); free(true);
      mt = head.mtAvatar; eyesOn = null; build(); free(true); if (on) eyesTo(true); return;
    }
    mt = head.mtAvatar; build();
  }
  function route() {          // TalkingHead's speech and stream into the node, its output to the reverb (again, if TalkingHead rebuilt its graph)
    if (!audio || lip.disposed) return;          // a disposed node takes no audio: what it had goes back once, in update()
    const now = [head.audioSpeechGainNode, head.audioStreamGainNode].filter((n) => n && !routed.has(n));
    if (!now.length && outTo === head.audioReverbNode) return;
    if (head.audioCtx !== lip.ctx) {
      if (!warned) { const e = new Error('callable-lipsync: TalkingHead replaced its AudioContext (give it yours, its audioCtx option); its audio no longer reaches the node'); if (lip.onerror) lip.onerror(e); else console.error(e); }
      warned = true; return;
    }
    for (const n of now) { try { n.disconnect(head.audioReverbNode); } catch (e) { /* not connected there */ } n.connect(lip.input); routed.set(n, head.audioReverbNode); }          // new ones too; the last graph's stay (a stream may still play through them)
    // (a node of an older graph may still be fed: TalkingHead keeps its stream worklet across rebuilds in the same context, so none are let go)
    if (outTo !== head.audioReverbNode) { if (outTo) { try { lip.output.disconnect(outTo); } catch (e) { /* already */ } } outTo = head.audioReverbNode; lip.output.connect(outTo); }
  }
  function unroute() {
    for (const [n, reverb] of routed) { try { n.disconnect(lip.input); } catch (e) { /* already */ } try { n.connect(reverb); } catch (e) { /* its context is gone */ } }
    if (outTo) { try { lip.output.disconnect(outTo); } catch (e) { /* already */ } } routed.clear(); outTo = null;
  }

  bind(); route();
  const rebuild = head.initAudioGraph;          // TalkingHead's own graph rebuild (a stream at another sample rate): routed at once, before any audio plays through it
  const wrapped = function (...a) { const r = rebuild.apply(this, a); if (!released) route(); return r; };
  if (typeof rebuild === 'function') head.initAudioGraph = wrapped;
  head.opt.update = (dt) => {
    if (before) before(dt);
    if (released) return;          // still called by a hook wrapped around ours after release: does nothing
    bind(); route();
    const w = lip.weights(), f = lip.frame();
    if (lip.disposed) { if (routed.size) unroute(); if (active) { eyesTo(false); free(true); } return; }          // the node is gone: TalkingHead's audio and face go back to it
    if (!lip.running) { eyesTo(false); if (active) free(true); return; }          // the node stopped: the face (eyes too) is TalkingHead's
    if (!w || !f) return;          // a new stream's first frames are on their way: the last pose holds
    if (lip.names && !set.shapes.length && !bare) { bare = true; console.warn('callable-lipsync: this avatar has none of the ARKit blend shapes: only its head turns follow the model'); }
    const nano = lip.model === 'nano'; eyesTo(eyes && !nano);
    for (const [m, i, eye, g] of set.shapes) { if (eye && !eyesOn) continue; m.realtime = eye ? w[i] : Math.min(1, g * w[i]); m.needsUpdate = true; }
    for (const m of set.quiet) { m.realtime = 0; m.needsUpdate = true; }
    if (eyesOn) for (const m of set.quietEyes) { m.realtime = 0; m.needsUpdate = true; }
    const withBody = !nano && set.rot.some(([, , body]) => body), clamp = (x) => Math.max(-1, Math.min(1, x));
    for (const [m, k, body] of set.rot) {
      if (body && nano) { if (m.realtime !== null) { m.realtime = null; m.base = 0; m.needsUpdate = true; } continue; }
      const torso = (i) => clamp(gain * f[100 + i]);          // bodyRotate for axis i
      m.realtime = body ? torso(k - 100) : withBody ? gain * (f[100 + k - 106] + f[k]) - (1 + SHARE[k - 106]) * torso(k - 106) : gain * f[k]; m.needsUpdate = true;
    }
    active = true;
  };
  const hook = head.opt.update;
  return () => {          // once; the update hook goes back only if it is still ours (someone may have wrapped it since)
    if (released) return; released = true;
    if (head.opt.update === hook) head.opt.update = before;
    if (head.initAudioGraph === wrapped) { if (own(head, 'initAudioGraph') && rebuild === Object.getPrototypeOf(head).initAudioGraph) delete head.initAudioGraph; else head.initAudioGraph = rebuild; }          // only if still ours, like the update hook
    bind(); eyesTo(false); free(true); unroute();          // bind(): a new avatar shown since the last frame is cleaned up too
  };
}
