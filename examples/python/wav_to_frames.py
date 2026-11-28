"""A 16 kHz mono 16-bit wav -> frames (n, 118) as .npy, fed in 40 ms chunks as a live stream would be.

    pip install callable-lipsync
    python wav_to_frames.py speech.wav frames.npy [tiny|nano]
"""
import sys
import time
import wave

import numpy as np

from callable_lipsync import LAYOUT, Arkit, LipSync

wav, out, model = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "tiny")
with wave.open(wav) as w:
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), "need 16 kHz mono 16-bit PCM"
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768

lipsync = LipSync(model, ahead=0.64, seed=0)
t0 = time.perf_counter()
frames = [lipsync(x[i:i + 640]) for i in range(0, len(x), 640)] + [lipsync.flush()]
frames = np.concatenate(frames)
ms = (time.perf_counter() - t0) / len(frames) * 1000
np.save(out, frames)
print(f"{len(frames)} frames, {ms:.2f} ms each ({40 / ms:.0f}x real time) -> {out}")
print("jaw opening, first second:", np.round(frames[:25, LAYOUT["jaw"]][:, 0], 3))

arkit = Arkit(model)          # the same frames as ARKit blendshape weights
weights = arkit(frames)
np.save(out.replace(".npy", "") + "_arkit.npy", weights)
busiest = np.argsort(-weights.mean(0))[:5]
print("ARKit weights", weights.shape, "| most used:", ", ".join(f"{arkit.names[i]} {weights[:, i].mean():.2f}" for i in busiest))
