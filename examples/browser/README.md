# Browser demo

Both models running in a browser tab on a recorded conversation, your own audio file or your microphone: a 3D head and a 2D face driven by the same frames, and tiny and nano side by side.

From the repository's root:

```bash
python -m http.server 8000
```

then open http://localhost:8000/examples/browser/ (the page loads the models from `models/` and the engine from `js/`). From another device it needs https: browsers give audio worklets only to secure pages (https or localhost).

- `app.js`: the page, on the package's `LipSyncNode` (`js/web.js`): the voice the avatar speaks goes into it, the page plays the whole clip `lip.delay` seconds late through its own delay (you hear both speakers), and each animation frame asks the node for the face that goes with what is heard; the model runs in its worker, one WebAssembly thread
- `compare.js`: the collapsible "Compare tiny and nano side by side" section: one `LipSyncNode` per model on the same audio, played as late as the slower one needs, each head showing its own frame for what is heard; "Head motion" off holds the chest, neck and travel at rest
- `flame_math.js`, `flame_view.js`: FLAME 2023 Open skinning on the CPU and its three.js view
- `avatar.html`, `avatar.js`: two [TalkingHead](https://github.com/met4citizen/TalkingHead) avatars on the same voice, one driven by callable-lipsync (`js/talkinghead.js`), one by [HeadAudio](https://github.com/met4citizen/HeadAudio); TalkingHead, HeadAudio and three.js load from the jsDelivr CDN. `assets/avatar.glb` is TalkingHead's CC0 `mpfb.glb` (made with Blender and MPFB), made smaller by `scripts/build_avatar.py`
- `face2d.js`: a vector face drawn from the 51 ARKit blendshape weights that the package's converter (`js/arkit.js`) gives for each frame

Third-party material here: the [FLAME 2023 Open](https://flame.is.tue.mpg.de/) head model (CC BY 4.0), conversations from
[DailyTalkContiguous](https://huggingface.co/datasets/kyutai/DailyTalkContiguous) (CC BY-SA 4.0, unmodified),
[ONNX Runtime Web](https://onnxruntime.ai/) and [three.js](https://threejs.org/) (MIT).
