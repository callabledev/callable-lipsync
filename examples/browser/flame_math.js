// FLAME 2023 Open on the CPU: a frame of callable-lipsync (118 numbers: 100 expression, 3 chest rotation, 3 jaw,
// 3 neck, 3 left eye, 3 right eye, 3 travel in m) -> the mesh's vertices. Joints: 0 root, 1 neck, 2 jaw, 3 and 4 eyes.
export async function loadBin(base, name) {          // <name>.json + <name>.bin -> {arrays..., meta}
  const meta = await (await fetch(base + name + '.json')).json(), buf = await (await fetch(base + name + '.bin')).arrayBuffer(); return viewBin(meta, buf);
}
export function viewBin(meta, buf) {
  const C = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array, uint8: Uint8Array }, o = { meta };
  for (const [k, a] of Object.entries(meta.arrays)) o[k] = new C[a.dtype](buf, a.offset, a.shape.reduce((x, y) => x * y, 1)); return o;
}
export function rodrigues(x, y, z, R) {          // axis-angle -> row-major 3x3 into R
  const t = Math.hypot(x, y, z); if (t < 1e-9) { R.set([1, -z, y, z, 1, -x, -y, x, 1]); return R; }
  const kx = x / t, ky = y / t, kz = z / t, c = Math.cos(t), s = Math.sin(t), v = 1 - c;
  R[0] = c + kx * kx * v; R[1] = kx * ky * v - kz * s; R[2] = kx * kz * v + ky * s; R[3] = ky * kx * v + kz * s; R[4] = c + ky * ky * v; R[5] = ky * kz * v - kx * s; R[6] = kz * kx * v - ky * s; R[7] = kz * ky * v + kx * s; R[8] = c + kz * kz * v; return R;
}
const mul = (A, B, C) => { for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]; return C; };

export class Flame {
  constructor(d) { Object.assign(this, d); this.nv = d.template.length / 3; this.ve = new Float32Array(this.nv * 3); this.out = new Float32Array(this.nv * 3); this.J = new Float32Array(15); this.R = [0, 1, 2, 3].map(() => new Float32Array(9)); this.Rw = [0, 1, 2, 3, 4].map(() => new Float32Array(9)); this.tw = new Float32Array(15); this.Rg = new Float32Array(9); }
  // For blend's `gain`: the resting frame the face's shape is scaled about, and the eyes' centres (template space). Around the eyes the gain fades to 1, so a blink stays a blink.
  setRest(rest, eyes) {
    this.blend(rest); this.vr = new Float32Array(this.ve); const T = this.template, m = this.mask = new Float32Array(this.nv);
    for (let i = 0; i < this.nv; i++) { let d = 9; for (const e of eyes) d = Math.min(d, Math.hypot((T[3 * i] - e[0]) / 0.021, (T[3 * i + 1] - e[1]) / 0.011, (T[3 * i + 2] - e[2]) / 0.03)); const u = Math.min(1, Math.max(0, (d - 1) / 0.6)); m[i] = u * u * (3 - 2 * u); }
  }
  // The template with the frame's expression (kept in this.ve) and the joints there (this.J). gain: how far the face's shape goes from the resting one (1: as the frame says).
  blend(f, gain = 1) {
    const v = this.ve, n = v.length, E = this.expr; v.set(this.template);
    for (let i = 0; i < 100; i++) { const c = f[i]; if (Math.abs(c) < 1e-4) continue; const e = E.subarray(i * n, (i + 1) * n); for (let k = 0; k < n; k++) v[k] += c * e[k]; }
    if (gain !== 1 && this.vr) { const r = this.vr, m = this.mask; for (let i = 0; i < this.nv; i++) { const g = 1 + (gain - 1) * m[i]; if (g === 1) continue; for (let c = 0; c < 3; c++) { const k = 3 * i + c; v[k] = r[k] + g * (v[k] - r[k]); } } }
    const J = this.J, jr = this.jreg, nv = this.nv; J.fill(0);
    for (let j = 0; j < 5; j++) { let x = 0, y = 0, z = 0; const r = jr.subarray(j * nv, (j + 1) * nv); for (let k = 0; k < nv; k++) { const w = r[k]; if (w !== 0) { x += w * v[3 * k]; y += w * v[3 * k + 1]; z += w * v[3 * k + 2]; } } J[3 * j] = x; J[3 * j + 1] = y; J[3 * j + 2] = z; }
  }
  // After blend(f): the posed vertices. only: vertex ids (a subset; default all); face: only the jaw moves, head frame (what the ARKit solve compares).
  pose(f, { only = null, face = false, out = null } = {}) {
    const R = this.R, I = [1, 0, 0, 0, 1, 0, 0, 0, 1], J = this.J, Rw = this.Rw, tw = this.tw, n3 = this.nv * 3, Pd = this.posedirs, W = this.weights, v = this.ve;
    const a = face ? [[0, 0, 0], [f[103], f[104], f[105]], [0, 0, 0], [0, 0, 0]] : [[f[106], f[107], f[108]], [f[103], f[104], f[105]], [f[109], f[110], f[111]], [f[112], f[113], f[114]]];
    a.forEach((x, j) => rodrigues(x[0], x[1], x[2], R[j])); const feat = new Float32Array(36); for (let j = 0; j < 4; j++) for (let k = 0; k < 9; k++) feat[j * 9 + k] = R[j][k] - I[k];
    Rw[0].set(I); tw.set(J.subarray(0, 3), 0);
    for (const [j, p] of [[1, 0], [2, 1], [3, 1], [4, 1]]) { mul(Rw[p], R[j - 1], Rw[j]); const dx = J[3 * j] - J[3 * p], dy = J[3 * j + 1] - J[3 * p + 1], dz = J[3 * j + 2] - J[3 * p + 2], A = Rw[p]; tw[3 * j] = A[0] * dx + A[1] * dy + A[2] * dz + tw[3 * p]; tw[3 * j + 1] = A[3] * dx + A[4] * dy + A[5] * dz + tw[3 * p + 1]; tw[3 * j + 2] = A[6] * dx + A[7] * dy + A[8] * dz + tw[3 * p + 2]; }
    const Rg = face ? I : rodrigues(f[100], f[101], f[102], this.Rg), tx = face ? 0 : f[115], ty = face ? 0 : f[116], tz = face ? 0 : f[117], N = only ? only.length : this.nv, o = out || (only ? new Float32Array(N * 3) : this.out), act = []; for (let p = 0; p < 36; p++) if (Math.abs(feat[p]) > 1e-7) act.push(p);
    for (let i = 0; i < N; i++) {
      const k = only ? only[i] : i; let x = v[3 * k], y = v[3 * k + 1], z = v[3 * k + 2];
      for (const p of act) { const c = feat[p], b = p * n3 + 3 * k; x += c * Pd[b]; y += c * Pd[b + 1]; z += c * Pd[b + 2]; }
      let ox = 0, oy = 0, oz = 0;
      for (let j = 0; j < 5; j++) { const w = W[k * 5 + j]; if (w === 0) continue; const A = Rw[j], dx = x - J[3 * j], dy = y - J[3 * j + 1], dz = z - J[3 * j + 2]; ox += w * (A[0] * dx + A[1] * dy + A[2] * dz + tw[3 * j]); oy += w * (A[3] * dx + A[4] * dy + A[5] * dz + tw[3 * j + 1]); oz += w * (A[6] * dx + A[7] * dy + A[8] * dz + tw[3 * j + 2]); }
      ox -= J[0]; oy -= J[1]; oz -= J[2];
      if (face) { o[3 * i] = ox + J[0]; o[3 * i + 1] = oy + J[1]; o[3 * i + 2] = oz + J[2]; } else { o[3 * i] = Rg[0] * ox + Rg[1] * oy + Rg[2] * oz + tx; o[3 * i + 1] = Rg[3] * ox + Rg[4] * oy + Rg[5] * oz + ty; o[3 * i + 2] = Rg[6] * ox + Rg[7] * oy + Rg[8] * oz + tz; }
    }
    return o;
  }
}
