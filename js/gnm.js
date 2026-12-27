// Frames as parameters of GNM Head, Google's parametric head model (github.com/google/GNM, version 4).
//
//   import { LipSync, Gnm } from 'callable-lipsync';
//   const gnm = await Gnm.load({ base: '/models/gnm/' });   // in Node, leave `base` out
//   const { expression, rotations, translation } = gnm.convert(frame);   // 383, 4 x 3 and 3 numbers
//
// These are the arguments of Google's own model, with any identity. GNM has no jaw joint: its expression opens the mouth.
// The converter is one fixed matrix, from the frame's expression and its jaw rotation (as a matrix, less the identity)
// to GNM's two eye regions and lower face, fitted so that GNM's face moves as the frame's FLAME face does, millimetre
// for millimetre, the gap between the lips above all. GNM's teeth and tongue follow the jaw; its 32 tongue shapes and
// the pupil stay 0, as the model does not predict them. The chest rotation turns GNM's neck joint (its root), the neck
// rotation its head joint, the eyes their own joints. The Python package gives the same numbers.
import { rotation } from './arkit.js';

export class Gnm {
  // base: URL of the folder with gnm.json and gnm.bin (browser); load: your own (name) => ArrayBuffer
  static async load({ base = null, load = null } = {}) {
    if (!load) { const { loader } = await import('./index.js'); load = await loader('gnm', base); }
    const meta = JSON.parse(new TextDecoder().decode(await load('gnm.json'))); return new Gnm(meta, await load('gnm.bin'));
  }
  constructor(meta, buf) {
    if (ArrayBuffer.isView(buf)) buf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);          // a Node Buffer from your own load
    const a = meta.arrays.matrix; [this.rows, this.cols] = a.shape; this.matrix = new Float32Array(buf, a.offset, this.rows * this.cols);
    this.version = meta.version; this.joints = meta.joints; this.x = new Float64Array(this.cols); this.R = new Float64Array(9);
    this.out = { expression: new Float32Array(meta.expression), rotations: new Float32Array(12), translation: new Float32Array(3) };
  }
  // A frame (118 numbers) -> { expression (383), rotations (12: neck, head, left eye, right eye; axis-angle, radians),
  // translation (3, metres) }. The returned arrays are reused by the next call: copy them to keep them.
  convert(f) {
    const { x, rows, cols, matrix: M, out } = this, R = rotation(f[103], f[104], f[105], this.R);
    for (let i = 0; i < 100; i++) x[i] = f[i]; for (let i = 0; i < 9; i++) x[100 + i] = R[i] - (i % 4 === 0 ? 1 : 0);
    for (let r = 0, o = 0; r < rows; r++, o += cols) { let s = 0; for (let c = 0; c < cols; c++) s += M[o + c] * x[c]; out.expression[r] = s; }
    for (let i = 0; i < 3; i++) { out.rotations[i] = f[100 + i]; out.rotations[3 + i] = f[106 + i]; out.rotations[6 + i] = f[109 + i]; out.rotations[9 + i] = f[112 + i]; out.translation[i] = f[115 + i]; }
    return out;
  }
}
