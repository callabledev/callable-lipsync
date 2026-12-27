[![Email](https://img.shields.io/badge/Email-gray.svg?style=for-the-badge&logo=gmail)](mailto:support@callable.com.ai) [![Website](https://img.shields.io/badge/callable.com.ai-blue.svg?style=for-the-badge)](https://callable.com.ai) [![Demo](https://img.shields.io/badge/Live_demo-green.svg?style=for-the-badge)](https://research.callable.com.ai/lipsync/) [![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-lightgrey.svg?style=for-the-badge)](https://github.com/callabledev/callable-lipsync/blob/main/LICENSE)

[![PyPI version](https://img.shields.io/pypi/v/callable-lipsync)](https://pypi.org/project/callable-lipsync/) [![npm version](https://img.shields.io/npm/v/callable-lipsync)](https://www.npmjs.com/package/callable-lipsync) [![Python version](https://img.shields.io/pypi/pyversions/callable-lipsync)](https://pypi.org/project/callable-lipsync/)

<br/>
<h1 align="center">callable-lipsync</h1>
<br/>

**callable-lipsync** - a tiny pre-trained streaming speech-to-face model by [Callable](https://callable.com.ai/). Speech (audio) goes in, face animation parameters come out (FLAME 2023 Open / ARKit / GNM). Needs 160ms lookahead for lips+face and 640ms for head movements. Try the [live demo](https://research.callable.com.ai/lipsync/).

Comes in 2 sizes: `tiny` (17.1M; 36x realtime) and `nano` (2.4M; 95x realtime), on one CPU thread in Python. In a browser (WebAssembly) `tiny` runs at 7x realtime with 0.64 s of audio ahead (5x with the default 0.16 s) and `nano` at 18x.

Trained on English, might work on other languages.

**New in 0.9.0**: better timing in the browser. The face is drawn just ahead of its sound, so the two meet on the screen. See the [version history](#version-history).

<br/>

https://github.com/user-attachments/assets/97ec4c40-ae69-43ae-af04-013418704521

A recorded two-person conversation (sound on). The avatar voices one speaker and listens to the other. Both faces are drawn from the same frames of the `tiny` model: a FLAME 2023 Open head, and a 2D face driven by ARKit blendshape weights.

<br/>

| [Demo](https://research.callable.com.ai/lipsync/) | [Next to HeadAudio, on TalkingHead avatars](https://research.callable.com.ai/lipsync/avatar.html) |
|:---:|:---:|
| [<img src="https://raw.githubusercontent.com/callabledev/callable-lipsync/main/files/page-demo.jpg" width="260" />](https://research.callable.com.ai/lipsync/) | [<img src="https://raw.githubusercontent.com/callabledev/callable-lipsync/main/files/page-avatar.jpg" width="260" />](https://research.callable.com.ai/lipsync/avatar.html) |
| A FLAME head and a 2D ARKit face on a recorded conversation, your own audio file or your microphone | Two [TalkingHead](https://github.com/met4citizen/TalkingHead) avatars on the same voice: callable-lipsync and [HeadAudio](https://github.com/met4citizen/HeadAudio) |
| [Run](https://research.callable.com.ai/lipsync/) · [Code](https://github.com/callabledev/callable-lipsync/blob/main/examples/browser/app.js) | [Run](https://research.callable.com.ai/lipsync/avatar.html) · [Code](https://github.com/callabledev/callable-lipsync/blob/main/examples/browser/avatar.js) |

Everything runs in your browser: the model, the faces and the audio. No audio leaves it.

<br/>

<h2 align="center">Fast start</h2>
<br/>

<details>
<summary>Dependencies</summary>

  Python:

  - `python 3.9+`;
  - `onnxruntime>=1.17` and `numpy` (installed with the package);
  - no GPU, no PyTorch.

  JavaScript:

  - `onnxruntime-web>=1.17` (a peer dependency; 1.19 or newer to bundle the browser node's worker yourself);
  - any current browser, or Node 18+.

  The model files ship inside both packages (about 21 MB for the two models and the converters' data together). Nothing is downloaded at run time, except by `LipSyncNode`, which by default fetches them (and onnxruntime-web) from the jsDelivr CDN unless you point `base` and `ort` at your own copies (`ort`: the `ort.wasm.min.mjs` of onnxruntime-web 1.19 or newer).

</details>

**Using pip**:
`pip install callable-lipsync`

```python3
from callable_lipsync import LipSync

model = LipSync("tiny")              # or "nano"
for chunk in audio_stream:           # float32, 16 kHz mono, any chunk size
    frames = model(chunk)            # (n, 118): the frames this audio settled, 25 per second
```

A whole clip at once:

```python3
from callable_lipsync import animate

frames = animate(wav, model="tiny")  # (len(wav) // 640, 118)
```

**Using npm**:
`npm install callable-lipsync onnxruntime-web`

```js
import * as ort from 'onnxruntime-web';
import { LipSync } from 'callable-lipsync';

// in a browser: serve node_modules/callable-lipsync/models/ and point `base` at it; in Node, leave `base` out
const model = await LipSync.load(ort, { model: 'tiny', base: '/models/tiny/' });
const frames = await model.process(samples);   // Float32Array, 16 kHz mono -> [Float32Array(118), ...]
```

Python and JavaScript run the same engine: the same audio and seed give the same frames in both.

**In a web page, on any audio**: `LipSyncNode` is a Web Audio node. Connect any speech to it (text-to-speech output, an `<audio>` element, a WebRTC stream, a microphone), play its output, and ask it for the face that goes with what is being heard:

```js
import { LipSyncNode } from 'callable-lipsync/web';

const lip = await LipSyncNode.create(audioCtx, { model: 'tiny' });
speech.connect(lip.input);                   // any AudioNode
lip.output.connect(audioCtx.destination);    // the same audio, lip.delay seconds later (0.35 s by default)

function draw() {
  const weights = lip.weights();             // 51 ARKit weights to draw now, in the order of lip.names
  const frame = lip.frame();                 // or the FLAME frame (118 numbers)
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
```

The model runs in a worker, off the page's thread, and the node keeps the face in time with the sound. A screen shows what is drawn one or two refreshes later, so the node gives each face 0.03 s before its sound (`lead`; raise it for a display that is slower, such as a TV). `frame()` and `weights()` return null until the first frames of a stream (also after `start()`), so draw your resting face then. With a microphone, leave the output unconnected and create it with `{ playback: false, ahead: 0 }`. By default it loads the model and ONNX Runtime from the jsDelivr CDN; `base` and `ort` point it at your own copies.

<br/>

<h2 align="center">Key Features</h2>
<br/>

- **Tiny**

  Two sizes. `tiny` is 17.1M parameters and a 17.7 MB download. `nano` is 2.4M parameters and 2.5 MB.

- **Fast**

  One 40 ms frame takes about **1 ms** on a single CPU thread in Python and about **6 ms** in WebAssembly in a browser (`tiny`, with 0.64 s of audio ahead; 8 ms with 0.16 s, 16 ms with none). `nano` takes 0.4 ms and 2 ms.

- **The whole face, not only the lips**

  `tiny` gives lips, jaw, cheeks and brows, blinks, gaze, head and neck rotation and a little upper-body sway. `nano` gives lips, jaw, face and head rotation.

- **Streaming**

  Feed it audio in chunks of any size as it arrives. It keeps its own state and costs the same per frame however long the stream runs.

- **Works with any amount of audio ahead**

  A text-to-speech engine usually has audio ready slightly before it is heard, and the model uses that to make the head move with the words. With a live microphone it has none, and it still works: tell it how much it gets (0 to 0.64 s), the same weights handle all of it.

- **FLAME, ARKit and GNM output**

  Frames are [FLAME 2023 Open](https://flame.is.tue.mpg.de/) parameters. For avatars rigged with ARKit blendshapes, a converter in both packages turns each frame into the 51 ARKit weights; for Google's [GNM Head](https://github.com/google/GNM), another gives its parameters (see [Output](#output)).

- **No Strings Attached**

  Published under a permissive license (Apache 2.0). No telemetry, no keys, no registration, no server: the model runs where your code runs.

<br/>

<h2 align="center">Benchmarks</h2>
<br/>

<!-- benchmarks:start (generated by the research repo's compare/summary.py) -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/callabledev/callable-lipsync/main/files/benchmarks-dark.svg">
    <img alt="Benchmark summary: callable-lipsync tiny and nano against 13 other speech-to-face models on seven measures" src="https://raw.githubusercontent.com/callabledev/callable-lipsync/main/files/benchmarks-light.svg" width="100%">
  </picture>
</p>

Each column is colored by rank among the models: blue is better, red is worse, and **bold** marks the best few.

- On speech from people it has never heard (Multiface), `tiny` has the best overall score and exact timing, and it has the lowest lip error on Callable held-out.
- Both models close the lips on p, b and m nearly as often as real speakers do (90% and 88%; real 92%). In 0.7.0 it was 93% and 91%: the steadier lips of 0.8.0 cost a few closures.
- Lip reading is where they still trail: the larger SelfTalk, UniTalker and ARTalk read better.
- On VOCASET's own test the models trained on VOCASET win clearly, as expected.

<details>
<summary>The table as text, and how it was measured</summary>

| Model | Size | Audio ahead | Runs on | Head | Multiface score | Lip error, Callable held-out (mm) | Lip error, VOCASET (×10⁻⁵ m²) | Timing on Multiface (ms) | Lips close on p/b/m (real 92%) | SyncNet confidence | Lip-reading error |
|---|---|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *Real speech* |  |  |  |  | *0.00* | *0.0* | *0.0* | *0* | *92%* | – | – |
| **callable-lipsync tiny** | 17.1M | 0.16 s lips / 0.64 s head | 1 CPU thread | ✓ | **0.68** | **7.4** | 6.2 | **0** | **90%** | 5.87 | 74% |
| **callable-lipsync nano** | 2.4M | 0.16 s | 1 CPU thread | ✓ | **0.70** | **7.7** | 6.3 | **0** | 88% | **6.13** | 74% |
| UniTalker-B | 96M | whole clip | GPU |  | **0.81** | 9.5 | **1.4** | −28 | 81% | 5.76 | **67%** |
| ARTalk | 490M | 4 s windows | GPU | ✓ | 0.87 | **8.1** | 7.6 | +12 | 89% | 5.44 | **69%** |
| NVIDIA Audio2Face-3D v3.0 † | 181M | 0.75 s | GPU |  | 1.00 | 13.3 | 12.1 | −24 | **96%** | 2.13 | 80% |
| EmoTalk | 641M | whole clip | GPU |  | 1.00 | 8.2 | 4.1 | −16 | 0% | 2.56 | 85% |
| NVIDIA Audio2Face-3D v2.3 † | 18M | 0.26 s | GPU |  | 1.00 | 8.9 | 5.3 | **0** | **98%** | 4.53 | 78% |
| SelfTalk | 769M | whole clip | GPU |  | 1.11 | 9.0 | **2.6** | −80 | 90% | **6.10** | **52%** |
| CodeTalker | 319M | whole clip | GPU |  | 1.17 | 9.3 | **3.2** | −84 | 68% | **6.08** | 69% |
| HeadAudio | 3.6K | none | browser |  | 1.26 | 9.4 | 5.6 | +132 | 47% | 1.68 | 80% |
| LAM-A2E | 102M | whole clip | GPU |  | 1.30 | 9.2 | 3.9 | −80 | 18% | 3.77 | 78% |
| SAiD | 101M | whole clip | GPU |  | 1.30 | 10.0 | 4.9 | −80 | 83% | 3.36 | 79% |
| DiffPoseTalk | 129M | whole clip | GPU | ✓ | 1.57 | 11.0 | 17.2 | −96 | 38% | 5.68 | 71% |
| wawa-lipsync | rules | none | browser |  | 1.98 | 11.2 | 12.9 | +240 | 14% | 1.32 | 79% |
| DualTalk | 647M | whole clip | GPU | ✓ | 2.07 | 11.9 | 15.5 | −64 | 14% | 4.51 | 74% |
| *Still face* |  |  |  |  | *1.00* | – | – | – | *0%* | *0.68* | *77%* |

- Every model ran with its public weights and its default settings. Each output is turned into the motion of the same FLAME face and compared with the real speaker.
- Multiface (612 sentences, 10 people) is the neutral set: none of these models was trained on it. Callable held-out is held-out clips of Callable's proprietary dataset, recorded like our training data, so it favours our models. VOCASET is the field's standard test, and favours the models trained on it (UniTalker, CodeTalker, SelfTalk).
- † Audio2Face is measured on its own face for the Multiface columns. Models with ARKit output (Audio2Face, LAM-A2E, EmoTalk, SAiD) are otherwise shown through one ARKit rig on FLAME, which may cost them some lip closures.
- SyncNet and lip reading run on grey renders of the face. Their numbers are relative: the real speaker's render reads far better than any model. Ours were last run with 0.5.0 (tiny) and 0.2.0 (nano).
- Size is the parameter count, audio encoder included. Audio ahead is how much audio after a frame the model uses to make it; "whole clip" models need the whole recording first. tiny's lips use 0.16 s and its head 0.64 s; it also runs with less (0 to 0.64 s, your choice).
- Speed is not compared: ours run on one CPU thread, the others on a GPU.

</details>
<!-- benchmarks:end -->

<br/>

<h2 align="center">Models</h2>
<br/>

| | tiny | nano |
|---|:---:|:---:|
| Lips and jaw | ✅ | ✅ |
| Cheeks, brows, rest of the face | ✅ | ✅ |
| Head rotation | ✅ | ✅ |
| Blinks | ✅ | ❌ |
| Gaze | ✅ | ❌ |
| Neck separate from the chest | ✅ | ❌ |
| Upper-body sway | ✅ | ❌ |
| Works with no audio ahead (live microphone) | ✅ | ❌ |
| Head motion planned on up to 0.64 s of audio ahead | ✅ | ❌ |
| New head and eye motion on every run | ✅ | ❌ |
| Streaming, any chunk size | ✅ | ✅ |
| ARKit blendshape weights | ✅ | ✅ |
| GNM Head parameters | ✅ | ✅ |
| Python and JavaScript | ✅ | ✅ |
| Parameters | 17.1M | 2.4M |
| Size (ONNX, 8-bit weights) | 17.7 MB | 2.5 MB |
| Audio ahead | 0 to 0.64 s, your choice | 0.16 s, fixed |
| Python, one thread | 1.1 ms a frame | 0.4 ms a frame |
| Browser (WebAssembly), one thread | 5.9 ms a frame | 2.2 ms a frame |

Measured on an AMD Ryzen 7 9700X; a frame is 40 ms of audio. `tiny` at 0.64 s of audio ahead.

How much audio `tiny` gets ahead of each frame decides how well the head follows the speech:

| Audio ahead | Lips | Head, eyes, body |
|---|---|---|
| 0.64 s | full | turns and nods land on the speech (the reference) |
| 0.32 s | full | nods about 75% of that, turns about 55% |
| 0.16 s | full | nods about 40%; turns no longer follow the speech |
| none | lip error about 30% higher | natural motion, not timed to the speech |

```python3
model = LipSync("tiny", ahead=0.16)   # 0.64, 0.48, 0.32, 0.16, 0.08 or 0
```

<br/>

<h2 align="center">Output</h2>
<br/>

25 frames a second, 118 numbers each. Rotations are axis-angle, in radians.

| Numbers | What |
|---|---|
| 0..99 | FLAME 2023 Open expression |
| 100..102 | chest rotation |
| 103..105 | jaw |
| 106..108 | neck |
| 109..114 | left and right eye |
| 115..117 | travel of the upper body, metres |

`nano` fills expression, jaw and neck and leaves the rest at zero. In Python, `callable_lipsync.LAYOUT` has these as slices.

**ARKit blendshapes**

If your avatar is rigged with ARKit blendshapes (as most game-engine and phone-tracked faces are), convert the frames to the 51 ARKit weights, 0 to 1 each: `jawOpen`, `mouthFunnel`, `mouthSmileLeft`, `eyeBlinkLeft`, `browInnerUp` and the rest. The converter is in both packages and gives the same weights in both.

```python3
from callable_lipsync import LipSync, Arkit

model, arkit = LipSync("tiny"), Arkit("tiny")
weights = arkit(model(chunk))          # (n, 51), in the order of arkit.names
```

```js
import { LipSync, Arkit } from 'callable-lipsync';

const arkit = await Arkit.load({ model: 'tiny', base: '/models/arkit/' });   // in Node, leave `base` out
for (const frame of await model.process(samples)) {
  const weights = arkit.convert(frame);     // Float32Array(51), in the order of arkit.names
}
```

It takes under 0.1 ms a frame. The weights are the ones that make ARKit rigs' faces do what the frame's face does: the converter was fitted on several rigs, comparing the lips, the chin, the eyelids and the brows. On the rigs it was checked on, the lips come together in 93-100% of the frames where `tiny`'s lips do, the mouth opens 0.86-0.98 as far, and blinks close the eyes. The eight `eyeLook` weights come from the eyes' rotation. The head, neck and chest rotations and the travel are not blendshapes: apply them to your rig's bones from the frame itself.

<a name="gnm-head"></a>
**GNM Head**

<img src="https://raw.githubusercontent.com/callabledev/callable-lipsync/main/examples/browser/assets/gnm.jpg" alt="The same frame of tiny on two heads: FLAME 2023 Open on the left, GNM Head v4 on the right" width="640" />

The same frame of `tiny` on FLAME 2023 Open and on GNM Head ([video with sound](https://research.callable.com.ai/lipsync/#gnm)).

[GNM Head](https://github.com/google/GNM) is Google's open parametric head model (Apache 2.0), with its own teeth, tongue and eyes. `Gnm` turns the frames into its parameters, version 4, in the form its own code takes them. It works for `tiny` and `nano`, and gives the same numbers in both packages.

```python3
from callable_lipsync import LipSync, Gnm
from gnm.shape import gnm_numpy                # Google's package, from its repository (Python 3.12 or newer)

model, gnm = LipSync("tiny"), Gnm()
head = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)

g = gnm(model(chunk))                          # g.expression (n, 383), g.rotations (n, 4, 3), g.translation (n, 3)
vertices = head(None, g.expression, g.rotations, g.translation)   # (n, 17821, 3); None: the average face, or an identity for each frame, (n, 253)
```

```js
import { Gnm } from 'callable-lipsync';

const gnm = await Gnm.load({ base: '/models/gnm/' });                    // in Node, leave `base` out
const { expression, rotations, translation } = gnm.convert(frame);       // 383, 4 x 3 and 3 numbers
```

The converter is one fixed matrix (153 kB), fitted so that GNM's face moves as the FLAME face does, millimetre for millimetre. On speech it was not fitted on, the opening between the lips differs by about 0.2 mm on average, and the lips stay together in 96-99% of the frames where the FLAME face's do (`tiny` and `nano`). GNM has no jaw joint: its expression opens the mouth, and its teeth and tongue follow. The rotations are for its neck, head, left eye and right eye joints. Its 32 tongue shapes and the pupil size stay at zero.

<br/>

<h2 align="center">Integrations</h2>
<br/>

**Any audio in a web page**: `LipSyncNode` (`callable-lipsync/web`, see Fast start above) takes any Web Audio source. A few common ones:

```js
speechSource.connect(lip.input);                                                // text-to-speech you play with Web Audio
ctx.createMediaElementSource(audioElement).connect(lip.input);                  // an <audio> or <video> element
ctx.createMediaStreamSource(remoteStream).connect(lip.input);                   // a WebRTC call (peerConnection.ontrack's stream; in Chrome also attach it to a muted <audio> element, or no sound flows)
ctx.createMediaStreamSource(await navigator.mediaDevices.getUserMedia({ audio: true })).connect(lip.input);   // a microphone: create the node with { playback: false, ahead: 0 }
```

Play `lip.output` instead of the source itself (it is the same audio, `lip.delay` seconds later), except for a microphone, which nobody needs to hear.

**[TalkingHead](https://github.com/met4citizen/TalkingHead)** avatars: one call drives the face, head, eyes and upper body, and routes what TalkingHead plays (its speech, its streams, its text-to-speech) through the model.

```js
import { TalkingHead } from 'talkinghead';
import { LipSyncNode } from 'callable-lipsync/web';
import { driveTalkingHead } from 'callable-lipsync/talkinghead';

const ctx = new AudioContext({ sampleRate: 24000 });   // the rate of what you stream to TalkingHead, if you stream
const head = new TalkingHead(element, { audioCtx: ctx, lipsyncModules: ['en'] });
await head.showAvatar({ url: 'avatar.glb' });
const lip = await LipSyncNode.create(ctx);
const release = driveTalkingHead(head, lip);         // head.speakAudio(...) and its streams (and its TTS, with ttsEndpoint set) now animate through the model
```

Make the AudioContext at the sample rate of what you stream to TalkingHead (or resample it first): a shared context does not resample its streams. With the default 0.16 s of audio ahead the lips are complete but head turns are not timed to the words; `LipSyncNode.create(ctx, { ahead: 0.64 })` times them, for a longer delay. Rigs differ in how far a shape goes: `driveTalkingHead(head, lip, { shapes: { cheekPuff: 0.3 } })` scales one down (the [vs HeadAudio page](https://research.callable.com.ai/lipsync/avatar.html) does that for its avatar, whose cheekPuff is a full balloon).

**Any three.js avatar with ARKit blend shapes** (the 52 named shapes many web avatars carry):

```js
const meshes = [];                                   // the avatar's meshes that have morph targets
gltf.scene.traverse((o) => { if (o.morphTargetDictionary) meshes.push(o); });
function draw() {
  const w = lip.weights(), f = lip.frame();
  if (w) for (const m of meshes) lip.names.forEach((name, i) => { const k = m.morphTargetDictionary[name]; if (k !== undefined) m.morphTargetInfluences[k] = w[i]; });
  if (f) headBone.quaternion.copy(rest).multiply(turn.setFromEuler(euler.set(f[106], f[107], f[108])));    // the neck's turn on the bone's own rest pose (axis-angle, small: as Euler; check your rig's axes); the chest's f[100..102] goes on a spine bone the same way. The rotations are in the model's axes (x across the face, y up, z forward): on a rig whose bone axes differ, map them first
  renderer.render(scene, camera); requestAnimationFrame(draw);
}
const rest = headBone.quaternion.clone(), turn = new THREE.Quaternion(), euler = new THREE.Euler();
requestAnimationFrame(draw);
```

<br/>
<h2 align="center">Typical Use Cases</h2>
<br/>

- Faces for voice agents and voice bots, driven by the text-to-speech audio
- Avatars in games, apps and video calls, driven by a live microphone
- Lip sync for characters in the browser with no server and no GPU
- Batch animation of recorded speech

<br/>
<h2 align="center">Roadmap</h2>
<br/>

**Done**

- ✅ `tiny` and `nano` models, streaming, with a choice of lookahead
- ✅ Python package (`pip install callable-lipsync`)
- ✅ JavaScript package (`npm install callable-lipsync`), for browsers and Node
- ✅ FLAME 2023 Open output
- ✅ ARKit blendshape converter in both packages
- ✅ GNM Head converter in both packages (0.6.0)
- ✅ Browser demo, with your own audio or your microphone
- ✅ Benchmarks against 13 other speech-to-face models
- ✅ `LipSyncNode`: any Web Audio source in, the face in time with what is heard out
- ✅ TalkingHead avatars (`driveTalkingHead`), with a side-by-side page next to HeadAudio

**Planned**

- ⬜ Unreal Engine MetaHuman support
- ⬜ VRM model support
- ⬜ Unity support

<br/>
<h2 align="center">Version history</h2>
<br/>

| Version | Date | What changed |
|---|---|---|
| [0.9.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.9.0) | 2026-12-27 | **Better timing in the browser**: `LipSyncNode` draws the face 0.03 s ahead of its sound, to make up for the time a screen takes to show it (new option `lead`). The sound plays 0.35 s late by default, from 0.32 s. The models and the Python package's output are the same as in 0.8.0. |
| [0.8.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.8.0) | 2026-12-27 | **Steadier lips** in both models: about half as much flutter, where the lips shut, open a little and shut again at once. Firm closures stay; on p, b and m the lips meet 90% (`tiny`) and 88% (`nano`) of the time, from 93% and 91%. No added delay. |
| [0.7.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.7.0) | 2026-12-27 | **Livelier brows** in both models: they rise, drop and stay there about as far as real speakers' do. The lips, blinks and head are as before. |
| [0.6.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.6.0) | 2026-12-27 | **GNM Head output**: `Gnm` turns the frames of both models into the parameters of Google's GNM Head v4, in Python and JavaScript. The models are the same as in 0.5.0. |
| [0.5.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.5.0) | 2026-12-12 | **Livelier brows in `tiny`**: they move twice as much and follow the voice a little better, with the lips as accurate as before. |
| [0.4.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.4.0) | 2026-12-04 | **New ARKit converter**, fitted on several rigs: lips and blinks close, brows keep their size, and the cheeks no longer puff by mistake. Its data is 39 kB instead of 1.2 MB. |
| [0.3.1](https://github.com/callabledev/callable-lipsync/releases/tag/v0.3.1) | 2026-11-30 | `driveTalkingHead` keeps the body and head where the model puts them, and its new `shapes` option scales single blend shapes for a rig. |
| [0.3.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.3.0) | 2026-11-30 | **In a web page, on any audio**: `LipSyncNode` keeps the face in time with what is heard, `driveTalkingHead` drives TalkingHead avatars, and the demo follows your microphone. |
| [0.2.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.2.0) | 2026-11-29 | **Lips that close**: on p, b and m the lips meet 93% (`tiny`) and 91% (`nano`) of the time, up from 75% and 45%. Real speakers: 92%. |
| [0.1.0](https://github.com/callabledev/callable-lipsync/releases/tag/v0.1.0) | 2026-11-28 | First release: `tiny` and `nano`, streaming, for Python and JavaScript, with ARKit output and a browser demo. |

<br/>
<h2 align="center">Links</h2>
<br/>

- [Live demo](https://research.callable.com.ai/lipsync/), and its [source](https://github.com/callabledev/callable-lipsync/tree/main/examples/browser): both models on a recorded conversation, your own audio or your microphone, a 3D head and a 2D face, and tiny and nano side by side (with head motion on or off)
- [Next to HeadAudio](https://research.callable.com.ai/lipsync/avatar.html), on two TalkingHead avatars
- [The browser node](https://github.com/callabledev/callable-lipsync/blob/main/js/web.js) and [the TalkingHead adapter](https://github.com/callabledev/callable-lipsync/blob/main/js/talkinghead.js)
- The ARKit converter [in JavaScript](https://github.com/callabledev/callable-lipsync/blob/main/js/arkit.js) and [in Python](https://github.com/callabledev/callable-lipsync/blob/main/src/callable_lipsync/arkit.py)
- The GNM converter [in JavaScript](https://github.com/callabledev/callable-lipsync/blob/main/js/gnm.js) and [in Python](https://github.com/callabledev/callable-lipsync/blob/main/src/callable_lipsync/gnm.py)
- [Python example](https://github.com/callabledev/callable-lipsync/blob/main/examples/python/wav_to_frames.py) and [Node example](https://github.com/callabledev/callable-lipsync/blob/main/examples/node/wav_to_frames.mjs)
- [The engine in JavaScript](https://github.com/callabledev/callable-lipsync/blob/main/js/engine.js) and [in Python](https://github.com/callabledev/callable-lipsync/blob/main/src/callable_lipsync/engine.py)
- [Callable](https://callable.com.ai)

<br/>
<h2 align="center">Get In Touch</h2>
<br/>

Try the models, create an [issue](https://github.com/callabledev/callable-lipsync/issues/new), or [email](mailto:support@callable.com.ai) us. More about what we build at [callable.com.ai](https://callable.com.ai).

**Limitations**

- One speaker at a time. Feed it a mix of two voices and it will lip-sync both.
- Measured mostly on English. It listens to sound, not text, so other languages work, but we have not measured how well.
- No tongue and no teeth in the output (on GNM Head, its own follow the jaw).
- Input is 16 kHz mono. Resample other audio first (`LipSyncNode` does it for you).
- Lip reading trails the larger models (SelfTalk, UniTalker, ARTalk): see the benchmarks.
- In a page, the model needs its audio ahead of time: `LipSyncNode` plays its output `lip.delay` late (0.35 s by default). With a microphone and `tiny` (no audio ahead), the face follows the voice about 0.16 s behind it; `nano` always waits for 0.16 s of audio, so 0.32 s.
- `LipSyncNode` needs AudioWorklet: a page served over https (or localhost) in a current browser. `tiny` takes about 20% of one CPU core while it runs with 0.16 s ahead and about 40% with none (as for a microphone); `nano` about 6%.
- `lip.load()` sets the new model up on the worker that runs the stream. On a slow CPU (two cores) that can hold the face for half a second or more when you switch models mid-speech; await `lip.load()` for both models before the speech starts, and switch with `lip.start({ model })`.
- ARKit rigs differ in how far each shape moves the face, so the same weights open one rig's mouth a little more than another's; the converter's weights are the best fit across the rigs it was fitted on.
- Below about 0.3 s of audio ahead, head motion stops following the words (the lips do not need more than 0.16 s).

**Model card**

| | |
|---|---|
| Model | callable-lipsync tiny and nano, by Callable |
| License | [Apache 2.0](https://github.com/callabledev/callable-lipsync/blob/main/LICENSE) (weights and code) |
| Training data | Callable's proprietary dataset |

**Citations**

```
@misc{callable-lipsync,
  author = {Callable},
  title = {callable-lipsync: a tiny streaming speech-to-face model},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/callabledev/callable-lipsync}},
  email = {support@callable.com.ai}
}
```

<br/>
<h2 align="center">Third-party material</h2>
<br/>

The browser demo uses the [FLAME 2023 Open](https://flame.is.tue.mpg.de/) head model (CC BY 4.0), conversations from [DailyTalkContiguous](https://huggingface.co/datasets/kyutai/DailyTalkContiguous) (CC BY-SA 4.0, unmodified), [ONNX Runtime Web](https://onnxruntime.ai/) and [three.js](https://threejs.org/). The demo video uses the same head model and one of those conversations. The vs HeadAudio page uses [TalkingHead](https://github.com/met4citizen/TalkingHead) and [HeadAudio](https://github.com/met4citizen/HeadAudio) (MIT, loaded from a CDN) and TalkingHead's `mpfb.glb` avatar (CC0, made with Blender and [MPFB](https://github.com/makehumancommunity/mpfb2)), made smaller for the web.

The GNM converter's data was fitted to the shapes of [GNM Head](https://github.com/google/GNM) (Google, Apache 2.0) and FLAME 2023 Open (CC BY 4.0); neither model is included in the packages.
