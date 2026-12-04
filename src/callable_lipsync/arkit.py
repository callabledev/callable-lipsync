"""Frames as ARKit blendshape weights.

    from callable_lipsync import LipSync, Arkit
    model, arkit = LipSync("tiny"), Arkit("tiny")
    weights = arkit(model(chunk))          # (n, 51), each 0..1, in the order of arkit.names

The weights are the ones that make ARKit rigs' faces do what the frame's face does. The converter was fitted on
several ARKit rigs: on each it knows where 21 points of the face go for every shape (the lips' middles, two inner-lip
points towards each corner, the corners, the chin, both eyelids, three points along each brow). It puts the same
points on the frame's face and solves for the weights that move them the same way on those rigs: the lips' gaps and
the chin count most. Shapes faces seldom make in speech (cheekPuff, jawLeft, mouthLeft, ...) and differences between
a left and a right shape cost extra. Mouth and brows are measured in mm on a 50 mm wide mouth, eyelids against a full
blink, so the weights do not depend on a face's size. The eight eyeLook weights come from the eyes'
rotation. The head, neck and chest rotations and the travel are not blendshapes: apply those to your rig's bones from
the frame itself.
"""
import json
import warnings
from pathlib import Path

import numpy as np

LOOK = ("eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight")
LIDS = ("ULl", "LLl", "ULr", "LLr")


def _data_path():
    here = Path(__file__).resolve().parent
    for p in (here / "data" / "arkit", here.parent.parent / "models" / "arkit"):
        if (p / "arkit.json").exists():
            return p
    raise FileNotFoundError("callable-lipsync: the ARKit converter's data was not found")


def _rotations(r):          # axis-angle (n, 3) -> matrices (n, 3, 3)
    r = np.asarray(r, np.float64); t = np.linalg.norm(r, axis=1); small = t < 1e-9; k = r / np.where(small, 1, t)[:, None]
    c, s = np.cos(t), np.sin(t); v = 1 - c; x, y, z = k.T; R = np.empty((len(r), 3, 3))
    R[:, 0, 0] = c + x * x * v; R[:, 0, 1] = x * y * v - z * s; R[:, 0, 2] = x * z * v + y * s
    R[:, 1, 0] = y * x * v + z * s; R[:, 1, 1] = c + y * y * v; R[:, 1, 2] = y * z * v - x * s
    R[:, 2, 0] = z * x * v - y * s; R[:, 2, 1] = z * y * v + x * s; R[:, 2, 2] = c + z * z * v
    if small.any():
        a = r[small]; o = np.ones(len(a)); R[small] = np.stack([o, -a[:, 2], a[:, 1], a[:, 2], o, -a[:, 0], -a[:, 1], a[:, 0], o], 1).reshape(-1, 3, 3)
    return R


def _box(H, b, start=None, tol=1e-9):
    """The weights in 0..1 that minimise w.H.w / 2 - b.w, exactly (an active-set solve: the problem has one answer, so
    where it starts, `start` = (at 0, at 1) from the last frame, changes only how long it takes). -> (w, (at 0, at 1))"""
    n = len(b); w = np.zeros(n); lo = np.ones(n, bool); hi = np.zeros(n, bool)
    if start is not None:
        lo, hi = start[0].copy(), start[1].copy(); w[hi] = 1
    for _ in range(20 * n):
        fr = ~(lo | hi)
        while fr.any():          # the best weights with the bound ones held; walk towards them until none leaves 0..1
            z = w.copy(); z[fr] = np.linalg.solve(H[np.ix_(fr, fr)], b[fr] - H[np.ix_(fr, ~fr)] @ w[~fr])
            out = fr & ((z < -tol) | (z > 1 + tol))
            if not out.any():
                w = z; break
            step = np.where(z[out] < 0, w[out] / np.maximum(w[out] - z[out], 1e-300), (1 - w[out]) / np.maximum(z[out] - w[out], 1e-300)); a = max(0.0, float(step.min()))
            w = w + a * (z - w); hit = np.flatnonzero(out)[step <= a + 1e-12]
            lo[hit[z[hit] < 0]] = True; hi[hit[z[hit] > 1]] = True; w[lo] = 0; w[hi] = 1; fr = ~(lo | hi)
        g = H @ w - b; bad = np.where(lo, -g, np.where(hi, g, 0.0))          # a bound weight that would rather move inward
        k = int(bad.argmax())
        if bad[k] <= 1e-10:
            break
        lo[k] = hi[k] = False
    return np.clip(w, 0, 1), (lo, hi)


class Arkit:
    """The converter for one model's frames.

    model       "tiny" or "nano": whose resting face the weights are measured from (or `rest`: your own frame of 118,
                whose eyes then count as open: the eyelid weights are measured from them)
    look_range  the eye rotation, in radians, that counts as an eyeLook weight of 1
    """

    def __init__(self, model="tiny", rest=None, look_range=0.5, jaw=None, ridge=None):
        if jaw is not None or ridge is not None:
            warnings.warn("callable-lipsync: Arkit's jaw and ridge options are no longer used (the converter is fitted on ARKit rigs)", DeprecationWarning, stacklevel=2)
        p = _data_path(); meta = json.loads((p / "arkit.json").read_text()); buf = (p / "arkit.bin").read_bytes()
        for k, a in meta["arrays"].items():
            setattr(self, "_" + k, np.frombuffer(buf, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"]).astype(np.float64))
        #: the 51 ARKit blendshape names, in the order of the weights
        self.names = list(meta["names"])
        self.index = {n: i for i, n in enumerate(self.names)}
        self.rest = np.asarray(meta["rest"][model] if rest is None else rest, np.float64)
        self.look_range = look_range
        self._pts = {k: i for i, k in enumerate(meta["points"])}; self._mouth, self._upper = list(meta["mouth"]), list(meta["upper"])
        self._offset = np.asarray(meta["eye_offset"][model], np.float64) if rest is None else np.zeros(len(meta["eye_offset"]["tiny"]))          # the model's usual open eyes against its resting face; your own rest's eyes are open
        r = self._points(self.rest[None])[0]; self._r = r
        self._s = 50.0 / np.linalg.norm(r[self._pts["CL"]] - r[self._pts["CR"]])          # mm on a 50 mm mouth, per metre
        self._e = float(meta["eye_unit"])          # eyelids: a full blink = 9, per metre
        self._start = {"mouth": None, "upper": None}          # which weights sat at 0 or 1 in the last frame solved: where the next solve starts

    def _points(self, f):          # frames (n, 118) -> the 21 points (n, 21, 3), the head still
        e = f[:, :100]; R = _rotations(f[:, 103:106]); feat = (R - np.eye(3)).reshape(-1, 9)
        v = self._template[None] + np.einsum("fi,iuc->fuc", e, self._expr) + np.einsum("fp,puc->fuc", feat, self._jaw_dirs)
        J = (self._jaw_joint + e @ self._jaw_joint_expr)[:, None]
        return v + self._jaw_weight[None, :, None] * (np.einsum("fcd,fud->fuc", R, v - J) + J - v)

    def _features(self, p):
        """points (n, 21, 3) -> mouth (n, 36) and upper face (n, 32) features, against the resting face"""
        d = p - self._r[None]; P = self._pts; n = len(p)
        m = d[:, [P[k] for k in ("ULi", "LLi", "ULo", "LLo", "CL", "CR", "CH", "UL", "LL", "UR", "LR")]] * self._s; y = lambda k: d[:, P[k], 1] * self._s
        mouth = np.concatenate([m.reshape(n, -1), np.stack([y("ULi") - y("LLi"), y("UL") - y("LL"), y("UR") - y("LR")], 1)], 1)
        names = ("ULl", "LLl", "ULr", "LLr", "BIl", "BMl", "BOl", "BIr", "BMr", "BOr"); sc = np.array([self._e if k in LIDS else self._s for k in names])
        u = d[:, [P[k] for k in names]] * sc[None, :, None]; ey = lambda k: d[:, P[k], 1] * self._e
        upper = np.concatenate([u.reshape(n, -1), np.stack([ey("ULl") - ey("LLl"), ey("ULr") - ey("LLr")], 1)], 1) - self._offset
        return mouth, upper

    def __call__(self, frames):
        """Frames (n, 118), or one frame (118,) -> weights (n, 51) or (51,), float32."""
        f = np.asarray(frames, np.float64); one = f.ndim == 1; f = f.reshape(-1, 118); out = np.zeros((len(f), len(self.names)), np.float32)
        for i in range(0, len(f), 512):
            out[i:i + 512] = self._solve(f[i:i + 512])
        return out[0] if one else out

    def _solve(self, f):
        mouth, upper = self._features(self._points(f)); bm = mouth @ self._mouth_G.T; bu = upper @ self._upper_G.T; w = np.zeros((len(f), len(self.names)))
        for i in range(len(f)):
            w[i, self._mouth], self._start["mouth"] = _box(self._mouth_H, bm[i], self._start["mouth"])
            w[i, self._upper], self._start["upper"] = _box(self._upper_H, bu[i], self._start["upper"])
        look = lambda name, x: w.__setitem__((slice(None), self.index[name]), np.clip(x / self.look_range, 0, 1))          # +x is the face's left; turning about +x looks down, about +y towards the face's left
        look("eyeLookDownLeft", f[:, 109]); look("eyeLookUpLeft", -f[:, 109]); look("eyeLookOutLeft", f[:, 110]); look("eyeLookInLeft", -f[:, 110])
        look("eyeLookDownRight", f[:, 112]); look("eyeLookUpRight", -f[:, 112]); look("eyeLookInRight", f[:, 113]); look("eyeLookOutRight", -f[:, 113])
        return w
