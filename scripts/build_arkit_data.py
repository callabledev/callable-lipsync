"""The data the ARKit converter needs, cut down from the browser demo's meshes: models/arkit/arkit.bin + arkit.json.

The converter compares a frame's face with the resting face at 448 skin vertices and 118 control points (the corners
of the triangles they sit on), so only those vertices of the head model are kept: their template position, how each
of the 100 expression numbers and the jaw's rotation move them, and where the jaw's joint is.

    python scripts/build_arkit_data.py        (reads examples/browser/assets)
"""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
src = root / "examples" / "browser" / "assets"


def load(name):
    meta = json.loads((src / f"{name}.json").read_text()); buf = (src / f"{name}.bin").read_bytes()
    return meta, {k: np.frombuffer(buf, a["dtype"], int(np.prod(a["shape"])), a["offset"]).reshape(a["shape"]) for k, a in meta["arrays"].items()}


fm, F = load("flame"); am, A = load("arkit")
nv = fm["vertices"]; names = am["names"]; g = am["groups"]; K = len(names)
S = A["subset"].astype(np.int64); tri = A["ptri"].astype(np.int64); P = len(tri)
U, inv = np.unique(np.concatenate([S, tri.reshape(-1)]), return_inverse=True)
template = F["template"].reshape(nv, 3); expr = F["expr"].reshape(100, nv, 3); posedirs = F["posedirs"].reshape(36, nv, 3); jreg = F["jreg"].reshape(5, nv); weights = F["weights"].reshape(nv, 5)
assert np.allclose(weights[U].sum(1), 1, atol=1e-4)
wt = np.full(P, np.sqrt(6.0), np.float32)          # a control point counts 6 times a skin vertex, the lips' 14 times, the nose's not at all
for k in ("lipo", "lipi"):
    wt[g[k][0]:g[k][0] + g[k][1]] = np.sqrt(14.0)
for k in ("nose", "bridge"):
    wt[g[k][0]:g[k][0] + g[k][1]] = 0
base = np.concatenate([A["D"].reshape(K, len(S) * 3), (A["dpts"].reshape(K, P, 3) * wt[None, :, None]).reshape(K, P * 3)], 1)          # every shape as a displacement of the compared points
arrays = dict(template=template[U], expr=expr[:, U], jaw_dirs=posedirs[9:18][:, U], jaw_weight=weights[U, 2], jaw_joint=jreg[2] @ template, jaw_joint_expr=np.einsum("v,ivc->ic", jreg[2], expr),
              skin=inv[:len(S)].astype(np.uint32), corners=inv[len(S):].reshape(P, 3).astype(np.uint32), bary=A["pbary"].reshape(P, 3), point_weight=wt, shapes=base)
out = root / "models" / "arkit"; out.mkdir(parents=True, exist_ok=True); idx = {}; off = 0
with open(out / "arkit.bin", "wb") as f:
    for k, v in arrays.items():
        v = np.ascontiguousarray(v, np.uint32 if v.dtype == np.uint32 else np.float32); f.write(v.tobytes()); idx[k] = dict(offset=off, shape=list(v.shape), dtype=str(v.dtype)); off += v.nbytes
rest = {m: [round(float(x), 5) for x in json.loads((src / n).read_text())] for m, n in (("tiny", "rest.json"), ("nano", "rest_nano.json"))}
(out / "arkit.json").write_text(json.dumps(dict(names=names, arrays=idx, rest=rest, vertices=len(U), skin=len(S), points=P), indent=1))
print(f"{out}: {len(U)} vertices, {off / 1e6:.2f} MB")
