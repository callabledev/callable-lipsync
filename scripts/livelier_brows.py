"""The brows' slow motion, made larger (meta.json only; the engines do it, see `brows` in engine.py and js/engine.js).

People raise or lower their brows and stay there for a second or two. The models, which hear only the speech, get the
quick beats of the brows as large as people's, but this slow part only half (tiny) to 60% (nano) as large. This writes `brows` into meta.json:
  read  (100,)  the brows' height in mm (on a 50 mm wide mouth) for a frame's expression: the mean of three points along each brow
  move  (100,)  the change of expression that raises the brows by 1 mm: the way the model's own brows move most, with the
                eyelids, the mouth and the rest of the face held still (least squares over FLAME 2023 Open's vertices;
                FLAME_masks.pkl's eye regions below the brows are the lids, the eye region and forehead above them the brows)
  gain  how much of the slow part to add, set so that the brows move about as far as real speakers'

Usage: livelier_brows.py <models/tiny or models/nano> <FLAME_masks.pkl> <gain> <16 kHz mono wav> [...]"""
import json, pickle, sys, wave
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / 'src'))
from callable_lipsync import Arkit, LipSync

d, masks, gain, wavs = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4:]
asset = root / 'examples' / 'browser' / 'assets'; J = json.loads((asset / 'flame.json').read_text()); buf = (asset / 'flame.bin').read_bytes()
arr = lambda k: np.frombuffer(buf, J['arrays'][k]['dtype'], int(np.prod(J['arrays'][k]['shape'])), J['arrays'][k]['offset']).reshape(J['arrays'][k]['shape']).astype('f8')
T = arr('template') * 1000; E = arr('expr').reshape(100, -1, 3) * 1000
m = pickle.load(open(masks, 'rb'), encoding='latin1')
eyes = np.union1d(m['left_eye_region'], m['right_eye_region']); balls = np.union1d(m['left_eyeball'], m['right_eyeball']); upper = np.union1d(m['eye_region'], m['forehead'])
lid = eyes[T[eyes, 1] < 36]; brow = upper[T[upper, 1] > 38]; rest = np.setdiff1d(m['face'], np.union1d(np.union1d(upper, eyes), balls))
M = lambda v: E[:, v].reshape(100, -1).T
El, Eb, Er = M(lid), M(brow), M(rest); H = 3 * El.T @ El + Eb.T @ Eb + 3 * Er.T @ Er; G = np.linalg.solve(H + 1e-6 * np.trace(H) / 100 * np.eye(100), Eb.T @ Eb)

a = Arkit(d.name); P = [a._pts[k] for k in ('BIl', 'BMl', 'BOl', 'BIr', 'BMr', 'BOr')]; read = a._expr[:, P, 1].mean(1) * a._s
C = []
for w in wavs:
    with wave.open(w) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), w; x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype('f4') / 32768
    s = LipSync(path=d, seed=0); s.engine.meta.pop('brows', None); s.engine.brow_gain = 0.0
    e = np.concatenate([s(x), s.flush()])[:, :100].astype('f8'); y = e[0].copy(); slow = np.empty_like(e)
    for i, r in enumerate(e): y += 0.04 / 0.6 * (r - y); slow[i] = y
    C.append((slow - slow.mean(0)) @ G.T)
C = np.concatenate(C); h = C @ read; move = (C * h[:, None]).sum(0) / (h * h).sum(); move /= move @ read
V = np.linalg.norm((move @ E.reshape(100, -1)).reshape(-1, 3), axis=1)
print(f"{d.name}: this direction is {1 - ((C - np.outer(h, move)) @ Eb.T).var() / (C @ Eb.T).var():.0%} of the brows' slow motion; raising them 1 mm moves the lids {V[lid].mean():.2f} mm and the rest of the face {V[rest].mean():.2f} mm on average")
meta = json.loads((d / 'meta.json').read_text()); meta['brows'] = {'gain': gain, 'read': [round(float(v), 5) for v in read], 'move': [round(float(v), 5) for v in move]}
(d / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
