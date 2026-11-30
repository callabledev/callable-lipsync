# Browser demo

Both models running in a browser tab on a recorded conversation, your own audio file or your microphone: a 3D head and a 2D face driven by the same frames.

From the repository's root:

```bash
python -m http.server 8000
```

then open http://localhost:8000/examples/browser/ (the page loads the models from `models/` and the engine from `js/`). From another device it needs https: browsers give audio worklets only to secure pages (https or localhost).

- `app.js`: the page, on the package's `LipSyncNode` (`js/web.js`): the voice the avatar speaks goes into it, the page plays the whole clip `lip.delay` seconds late through its own delay (you hear both speakers), and each animation frame asks the node for the face that goes with what is heard; the model runs in its worker, one WebAssembly thread
- `flame_math.js`, `flame_view.js`: FLAME 2023 Open skinning on the CPU and its three.js view
- `face2d.js`: a vector face drawn from the 51 ARKit blendshape weights that the package's converter (`js/arkit.js`) gives for each frame

Third-party material here: the [FLAME 2023 Open](https://flame.is.tue.mpg.de/) head model (CC BY 4.0), conversations from
[DailyTalkContiguous](https://huggingface.co/datasets/kyutai/DailyTalkContiguous) (CC BY-SA 4.0, unmodified),
[ONNX Runtime Web](https://onnxruntime.ai/) and [three.js](https://threejs.org/) (MIT).
