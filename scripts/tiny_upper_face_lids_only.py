"""tiny: the brows and forehead from the face, not from the upper-face numbers (model files only; no engine change).

tiny's face graph gives the whole face, brows included. On top of it the head graph's Z numbers (plain regression on the
audio) plus a drawn blink's track, through the open graph's (Z, 100) matrix, give the eye region and forehead. Regression
keeps only what the audio determines of the brows: they moved about half as much as the face graph's or nano's, and
mostly not with them.

This keeps the regression's eyelids and nothing else of it, and every blink as it was:
  G     (100, 100): the change of expression that moves the eyelids as a given change does, and leaves the brows,
        forehead and the rest of the face still (least squares over FLAME 2023 Open's vertices; FLAME_masks.pkl's
        eye regions below the brows are the lids, the eye region and forehead above them the brows)
  open  the (Z, 100) matrix W becomes (2Z, 100): [W G^T ; W]: the first Z numbers through G, the second Z as before
  head  its Z numbers padded with Z zeros (the first half)
  tables.bin  the blink track (len, Z) goes in the second half (len, 2Z)
The engines (Python and JavaScript) take Z from the files.

Usage: tiny_upper_face_lids_only.py <models/tiny> <FLAME_masks.pkl> [lid top mm = 36] [brow bottom mm = 38]
Run it once: it refuses files already converted."""
import json, pickle, sys
from pathlib import Path
import numpy as np, onnx
from onnx import helper, numpy_helper as nh

d, masks = Path(sys.argv[1]), sys.argv[2]; LID_TOP = float(sys.argv[3]) if len(sys.argv) > 3 else 36.0; BROW_LOW = float(sys.argv[4]) if len(sys.argv) > 4 else 38.0
meta = json.loads((d / 'meta.json').read_text()); Z = meta['Z']; assert meta['tables']['template']['shape'][1] == Z, 'already converted'

# G, on the FLAME 2023 Open head the browser examples draw (vertices in mm)
asset = Path(__file__).resolve().parent.parent / 'examples' / 'browser' / 'assets'; J = json.loads((asset / 'flame.json').read_text()); buf = (asset / 'flame.bin').read_bytes()
arr = lambda k: np.frombuffer(buf, J['arrays'][k]['dtype'], int(np.prod(J['arrays'][k]['shape'])), J['arrays'][k]['offset']).reshape(J['arrays'][k]['shape']).astype('f8')
T = arr('template') * 1000; E = arr('expr').reshape(100, -1, 3) * 1000
m = pickle.load(open(masks, 'rb'), encoding='latin1')
eyes = np.union1d(m['left_eye_region'], m['right_eye_region']); balls = np.union1d(m['left_eyeball'], m['right_eyeball']); upper = np.union1d(m['eye_region'], m['forehead'])
lid = eyes[T[eyes, 1] < LID_TOP]; brow = upper[T[upper, 1] > BROW_LOW]; rest = np.setdiff1d(m['face'], np.union1d(np.union1d(upper, eyes), balls))
M = lambda v: E[:, v].reshape(100, -1).T
El, Eb, Er = M(lid), M(brow), M(rest); H = El.T @ El + Eb.T @ Eb + Er.T @ Er
G = np.linalg.solve(H + 1e-6 * np.trace(H) / 100 * np.eye(100), El.T @ El)
print('lids %d, brows and forehead %d, rest of the face %d vertices' % (len(lid), len(brow), len(rest)))

# open: z (N, Z) @ W (Z, 100), W stored as 8-bit q * per-column scale -> z (N, 2Z) @ [W G^T ; W] in float
g = onnx.load(d / 'open.onnx'); mm = next(n for n in g.graph.node if n.op_type == 'MatMul' and n.input[0] == 'z'); wname = mm.input[1]
ini = {i.name: i for i in g.graph.initializer}; W = nh.to_array(ini[wname + '_q']).astype('f8') * nh.to_array(ini[wname + '_s']).astype('f8'); assert W.shape == (Z, 100)
drop = [n for n in g.graph.node if wname in n.output or n.output[0] == wname + '_f']
for n in drop: g.graph.node.remove(n)
for k in ('_q', '_s'): g.graph.initializer.remove(ini[wname + k])
g.graph.initializer.append(nh.from_array(np.vstack([W @ G.T, W]).astype('f4'), wname))
zin = next(i for i in g.graph.input if i.name == 'z'); zin.type.tensor_type.shape.dim[1].dim_value = 2 * Z
onnx.checker.check_model(g); onnx.save(g, d / 'open.onnx')

# head: z (N, Z) -> (N, 2Z), zeros after
h = onnx.load(d / 'head.onnx'); src = next(n for n in h.graph.node if 'z' in n.output); src.output[list(src.output).index('z')] = 'z_mean'
h.graph.initializer.append(nh.from_array(np.array([0, 0, 0, Z], 'i8'), 'z_pads'))
h.graph.node.append(helper.make_node('Pad', ['z_mean', 'z_pads'], ['z']))
zo = next(o for o in h.graph.output if o.name == 'z'); zo.type.tensor_type.shape.dim[1].dim_value = 2 * Z
onnx.checker.check_model(h); onnx.save(h, d / 'head.onnx')

# tables: the blink track into the second half
tb = bytearray((d / 'tables.bin').read_bytes()); t = meta['tables']['template']; L = t['shape'][0]; assert t['offset'] + L * Z * 4 == len(tb), 'the template is the last table'
old = np.frombuffer(bytes(tb[t['offset']:]), 'f4').reshape(L, Z); new = np.zeros((L, 2 * Z), 'f4'); new[:, Z:] = old
tb = tb[:t['offset']] + new.tobytes(); (d / 'tables.bin').write_bytes(bytes(tb))

meta['Z'] = 2 * Z; t['shape'] = [L, 2 * Z]
for k in ('open', 'head'): meta['sizes'][k] = (d / f'{k}.onnx').stat().st_size
meta['bytes'] = sum(meta['sizes'].values()) + len(tb); meta['weights'] += Z * 100
(d / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
print('Z %d -> %d; open %d bytes, head %d, tables %d; total %d' % (Z, 2 * Z, meta['sizes']['open'], meta['sizes']['head'], len(tb), meta['bytes']))
