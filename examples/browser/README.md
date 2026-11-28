# Browser demo

Both models running in a browser tab on a recorded conversation: a 3D head and a 2D face driven by the same frames.

From the repository's root:

```bash
python -m http.server 8000
```

then open http://localhost:8000/examples/browser/ (the page loads the models from `models/` and the engine from `js/`).

- `app.js`, `worker.js`: the page; the engine runs in a worker, one WebAssembly thread
- `flame_math.js`, `flame_view.js`: FLAME 2023 Open skinning on the CPU and its three.js view
- `face2d.js`: a vector face drawn from the 51 ARKit blendshape weights that the package's converter (`js/arkit.js`) gives for each frame

Third-party material here: the [FLAME 2023 Open](https://flame.is.tue.mpg.de/) head model (CC BY 4.0), conversations from
[DailyTalkContiguous](https://huggingface.co/datasets/kyutai/DailyTalkContiguous) (CC BY-SA 4.0, unmodified),
[ONNX Runtime Web](https://onnxruntime.ai/) and [three.js](https://threejs.org/) (MIT).
