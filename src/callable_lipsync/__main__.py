"""callable-lipsync speech.wav frames.npy [--model tiny|nano] [--ahead 0.64] [--seed 0]

A 16 kHz mono 16-bit wav -> a .npy of frames (n, 118) at 25 fps."""
import argparse
import wave

import numpy as np

from . import AHEAD, MODELS, animate


def read_wav(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise SystemExit(f"{path}: need 16 kHz mono 16-bit PCM (got {w.getframerate()} Hz, {w.getnchannels()} ch, {8 * w.getsampwidth()} bit)")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def main():
    p = argparse.ArgumentParser(prog="callable-lipsync", description="Speech to face animation frames.")
    p.add_argument("wav"); p.add_argument("out")
    p.add_argument("--model", default="tiny", choices=MODELS)
    p.add_argument("--ahead", type=float, default=0.64, choices=sorted(AHEAD))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    frames = animate(read_wav(a.wav), model=a.model, ahead=a.ahead, seed=a.seed)
    np.save(a.out, frames)
    print(f"{len(frames)} frames ({len(frames) / 25:.1f} s) -> {a.out}")


if __name__ == "__main__":
    main()
