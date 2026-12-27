"""Frames as parameters of GNM Head, Google's parametric head model (github.com/google/GNM, version 4).

    from callable_lipsync import LipSync, Gnm
    model, gnm = LipSync("tiny"), Gnm()
    g = gnm(model(chunk))          # g.expression (n, 383), g.rotations (n, 4, 3), g.translation (n, 3)

These are the arguments of Google's own model: vertices = GNM(identity, g.expression, g.rotations, g.translation), with
any identity. GNM has no jaw joint: its expression opens the mouth. The converter is one fixed matrix, from the frame's
expression and its jaw rotation (as a matrix, less the identity) to GNM's two eye regions and lower face, fitted so that
GNM's face moves as the frame's FLAME face does, millimetre for millimetre, the gap between the lips above all. GNM's
teeth and tongue follow the jaw; its 32 tongue shapes and the pupil stay 0, as the model does not predict them.
The chest rotation turns GNM's neck joint (its root), the neck rotation its head joint, the eyes their own joints.
"""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .arkit import _rotations


class GnmFrames(NamedTuple):
    """GNM Head parameters, float32: of n frames, or of one (without the first axis)."""
    expression: np.ndarray          # (n, 383)
    rotations: np.ndarray           # (n, 4, 3): neck, head, left eye, right eye; axis-angle, radians
    translation: np.ndarray         # (n, 3), metres


def _data_path():
    here = Path(__file__).resolve().parent
    for p in (here / "data" / "gnm", here.parent.parent / "models" / "gnm"):
        if (p / "gnm.json").exists():
            return p
    raise FileNotFoundError("callable-lipsync: the GNM converter's data was not found")


class Gnm:
    """The converter. It has no settings and no state, and serves both tiny and nano."""

    def __init__(self):
        p = _data_path(); meta = json.loads((p / "gnm.json").read_text()); a = meta["arrays"]["matrix"]
        self._matrix = np.frombuffer((p / "gnm.bin").read_bytes(), a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"]).astype(np.float64)
        #: the version of GNM Head the coefficients are for
        self.version = meta["version"]
        #: the joints, in the order of the rotations
        self.joints = list(meta["joints"])
        self._size = int(meta["expression"])

    def __call__(self, frames):
        """Frames (n, 118), or one frame (118,) -> GnmFrames."""
        f = np.asarray(frames, np.float64); one = f.ndim == 1; f = f.reshape(-1, 118); n = len(f)
        x = np.concatenate([f[:, :100], (_rotations(f[:, 103:106]) - np.eye(3)).reshape(n, 9)], 1)
        expression = np.zeros((n, self._size), np.float32); expression[:, :len(self._matrix)] = x @ self._matrix.T
        rotations = np.stack([f[:, 100:103], f[:, 106:109], f[:, 109:112], f[:, 112:115]], 1).astype(np.float32); translation = f[:, 115:118].astype(np.float32)
        return GnmFrames(expression[0], rotations[0], translation[0]) if one else GnmFrames(expression, rotations, translation)
