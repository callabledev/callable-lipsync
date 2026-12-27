"""Fewer extra closures of the lips (meta.json only; the engines do it, see `steady` in engine.py and js/engine.js).

Between two closures that follow each other quickly the lips open a little, and in people one of the two is usually no
closure at all, only a small opening. The models tend to shut the lips there too, which looks like a flutter. How hard the lips press
on each other tells the two apart, so the engines leave the second closure a little open unless it is a firm one. For that they need:
  read  (103,)  the gap between the lips in mm (on a 50 mm wide mouth; negative: how far they overlap) for a frame's expression and jaw,
  zero          and what to add to it: the face's own geometry, straightened out around the frames where the lips nearly touch
  move  (103,)  the change of expression and jaw that opens the lips by 1 mm: the way the model's own lips part when they
                nearly touch, with the eyes, brows and forehead held still

Usage: steadier_lips.py <models/tiny or models/nano> <FLAME_masks.pkl> <16 kHz mono wav> [...]"""
import json, pickle, sys, wave
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / 'src'))
from callable_lipsync import Arkit, LipSync

TOUCH = 2.7          # mm between the two points of the inner lips when the lips just touch, seen from the front (FLAME 2023 Open's lips curl in behind that line)
d, masks, wavs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
asset = root / 'examples' / 'browser' / 'assets'; J = json.loads((asset / 'flame.json').read_text()); buf = (asset / 'flame.bin').read_bytes()
arr = lambda k: np.frombuffer(buf, J['arrays'][k]['dtype'], int(np.prod(J['arrays'][k]['shape'])), J['arrays'][k]['offset']).reshape(J['arrays'][k]['shape']).astype('f8')
E = arr('expr').reshape(100, -1, 3) * 1000; m = pickle.load(open(masks, 'rb'), encoding='latin1')
upper = np.unique(np.concatenate([m[k] for k in ('eye_region', 'left_eye_region', 'right_eye_region', 'forehead')])); lower = np.setdiff1d(m['face'], np.r_[upper, m['left_eyeball'], m['right_eyeball']])
M = lambda v: E[:, v].reshape(100, -1).T
Eu, El = M(upper), M(lower); H = 3 * Eu.T @ Eu + El.T @ El; G = np.linalg.solve(H + 1e-6 * np.trace(H) / 100 * np.eye(100), El.T @ El)

a = Arkit(d.name); X = []
for w in wavs:
    with wave.open(w) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), w; x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype('f4') / 32768
    s = LipSync(path=d, seed=0); s.engine.steady = s.engine.brows = 0; X.append(np.concatenate([s(x), s.flush()]).astype('f8'))
X = np.concatenate(X); F = np.c_[X[:, :100], X[:, 103:106]]
def lips(F):          # the gap between the lips, mm
    x = np.zeros((len(F), 118)); x[:, :100] = F[:, :100]; x[:, 103:106] = F[:, 100:]; P = a._points(x); return (P[:, a._pts['ULi'], 1] - P[:, a._pts['LLi'], 1]) * a._s - TOUCH
gap = lips(F); near = (gap > -1.5) & (gap < 4); C = F[near] - F[near].mean(0); y = gap[near] - gap[near].mean()
mid = F[near].mean(0); step = 1e-3 * np.eye(103); read = (lips(mid + step) - lips(mid - step)) / 2e-3; zero = float((gap[near] - F[near] @ read).mean())          # the face's own geometry, straightened out around the frames where the lips nearly touch
move = C.T @ y / (y @ y); move[:100] = G @ move[:100]; move /= move @ read
V = np.linalg.norm((move[:100] @ E.reshape(100, -1)).reshape(-1, 3), axis=1); e = np.abs(F @ read + zero - gap)[near]; opened = lips(mid[None] + 2 * move)[0] - lips(mid[None])[0]
assert abs(opened - 2) < 0.1 and move[100] > 0, (opened, move[100])
print(f"{d.name}: {len(X)} frames; `read` is within {e.mean():.2f} mm on average ({np.percentile(e, 99):.2f} at the 99th percentile) where the lips nearly touch; opening them 1 mm turns the jaw {np.degrees(move[100]):.2f} degrees, and moves the eyes and forehead {V[upper].mean():.3f} mm")
meta = json.loads((d / 'meta.json').read_text()); meta['lips'] = {'read': [round(float(v), 5) for v in read], 'zero': round(float(zero), 4), 'move': [round(float(v), 6) for v in move]}
(d / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
