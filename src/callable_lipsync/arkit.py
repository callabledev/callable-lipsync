"""Frames as ARKit blendshape weights.

    from callable_lipsync import LipSync, Arkit
    model, arkit = LipSync("tiny"), Arkit("tiny")
    weights = arkit(model(chunk))          # (n, 51), each 0..1, in the order of arkit.names

The 51 ARKit shapes are displacements of the FLAME head's vertices, so a frame's weights are the mix of them closest
to how far the frame's face is from the model's resting face. jawOpen comes straight from the jaw's rotation and the
eight eyeLook weights from the eyes'; the rest are solved from the face's shape. The head, neck and chest rotations
and the travel are not blendshapes: apply those to your rig's bones from the frame itself.
"""
import json
from pathlib import Path

import numpy as np

LOOK = ("eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight")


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


class Arkit:
    """The converter for one model's frames.

    model       "tiny" or "nano": whose resting face the weights are measured from (or `rest`: your own frame of 118)
    jaw         the jaw rotation, in radians past rest, that counts as jawOpen = 1
    look_range  the eye rotation, in radians, that counts as an eyeLook weight of 1
    """

    def __init__(self, model="tiny", rest=None, jaw=0.35, look_range=0.5, ridge=0.01):
        p = _data_path(); meta = json.loads((p / "arkit.json").read_text()); buf = (p / "arkit.bin").read_bytes()
        for k, a in meta["arrays"].items():
            setattr(self, "_" + k, np.frombuffer(buf, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"]).astype(np.int64 if a["dtype"] == "uint32" else np.float64))
        #: the 51 ARKit blendshape names, in the order of the weights
        self.names = list(meta["names"])
        self.index = {n: i for i, n in enumerate(self.names)}
        self.rest = np.asarray(meta["rest"][model] if rest is None else rest, np.float64)
        self.jaw, self.look_range = jaw, look_range
        K = len(self.names); jo = self.index["jawOpen"]
        self._rest_points = self._points(self.rest[None])[0]
        A = self._shapes.copy()
        step = self.rest.copy(); step[103] += 0.05          # jawOpen is the jaw's own rotation: the direction it starts in, from rest
        A[jo] = (self._points(step[None])[0] - self._rest_points) * jaw / 0.05
        self._A = A; self._G = A @ A.T; self._lam = ridge * np.trace(self._G) / K
        self._free = np.flatnonzero([n not in LOOK and n != "jawOpen" for n in self.names])
        self._H = self._G[np.ix_(self._free, self._free)] + self._lam * np.eye(len(self._free))
        self._active = None          # which weights sat at 0 or 1 in the last frame solved: where the next solve starts (the answer does not depend on it)

    def _points(self, f):          # frames (n, 118) -> the compared points in the head's frame, flat (n, 3 * (skin + points))
        e = f[:, :100]; R = _rotations(f[:, 103:106]); feat = (R - np.eye(3)).reshape(-1, 9)
        v = self._template[None] + np.einsum("fi,iuc->fuc", e, self._expr) + np.einsum("fp,puc->fuc", feat, self._jaw_dirs)
        J = (self._jaw_joint + e @ self._jaw_joint_expr)[:, None]
        v = v + self._jaw_weight[None, :, None] * (np.einsum("fcd,fud->fuc", R, v - J) + J - v)
        pts = (v[:, self._corners] * self._bary[None, :, :, None]).sum(2) * self._point_weight[None, :, None]
        return np.concatenate([v[:, self._skin].reshape(len(f), -1), pts.reshape(len(f), -1)], 1)

    def __call__(self, frames):
        """Frames (n, 118), or one frame (118,) -> weights (n, 51) or (51,), float32."""
        f = np.asarray(frames, np.float64); one = f.ndim == 1; f = f.reshape(-1, 118); out = np.zeros((len(f), len(self.names)), np.float32)
        for i in range(0, len(f), 512):
            out[i:i + 512] = self._solve(f[i:i + 512])
        return out[0] if one else out

    def _box(self, b, tol=1e-9):
        """The weights in 0..1 that minimise w.H.w / 2 - b.w, exactly (an active-set solve: the problem has one answer)."""
        H = self._H; n = len(b); w = np.zeros(n); lo = np.ones(n, bool); hi = np.zeros(n, bool)
        if self._active is not None:
            lo, hi = self._active[0].copy(), self._active[1].copy(); w[hi] = 1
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
        self._active = (lo, hi)
        return np.clip(w, 0, 1)

    def _solve(self, f):
        K = len(self.names); jo = self.index["jawOpen"]
        d = self._points(f) - self._rest_points
        wj = np.clip((f[:, 103] - self.rest[103]) / self.jaw, 0, 1); d -= wj[:, None] * self._A[jo]          # the jaw's turn is known; the other shapes explain what is left
        b = d @ self._A[self._free].T; w = np.zeros((len(f), K))
        for i in range(len(f)):
            w[i, self._free] = self._box(b[i])
        w[:, jo] = wj
        look = lambda name, x: w.__setitem__((slice(None), self.index[name]), np.clip(x / self.look_range, 0, 1))          # +x is the face's left; turning about +x looks down, about +y towards the face's left
        look("eyeLookDownLeft", f[:, 109]); look("eyeLookUpLeft", -f[:, 109]); look("eyeLookOutLeft", f[:, 110]); look("eyeLookInLeft", -f[:, 110])
        look("eyeLookDownRight", f[:, 112]); look("eyeLookUpRight", -f[:, 112]); look("eyeLookInRight", f[:, 113]); look("eyeLookOutRight", -f[:, 113])
        return w
