// Frames as ARKit blendshape weights.
//
//   import { LipSync, Arkit } from 'callable-lipsync';
//   const arkit = await Arkit.load({ model: 'tiny', base: '/models/arkit/' });   // in Node, leave `base` out
//   const weights = arkit.convert(frame);      // Float32Array(51), each 0..1, in the order of arkit.names
//
// The 51 ARKit shapes are displacements of the FLAME head's vertices, so a frame's weights are the mix of them closest
// to how far the frame's face is from the model's resting face. jawOpen comes straight from the jaw's rotation and the
// eight eyeLook weights from the eyes'; the rest are solved from the face's shape (exactly: the problem has one answer,
// so the Python package gives the same weights). The head, neck and chest rotations and the travel are not
// blendshapes: apply those to your rig's bones from the frame itself.
const LOOK = ['eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight'];

function rotation(x, y, z, R) {          // axis-angle -> row-major 3x3
  const t = Math.hypot(x, y, z); if (t < 1e-9) { R[0] = 1; R[1] = -z; R[2] = y; R[3] = z; R[4] = 1; R[5] = -x; R[6] = -y; R[7] = x; R[8] = 1; return R; }
  const kx = x / t, ky = y / t, kz = z / t, c = Math.cos(t), s = Math.sin(t), v = 1 - c;
  R[0] = c + kx * kx * v; R[1] = kx * ky * v - kz * s; R[2] = kx * kz * v + ky * s; R[3] = ky * kx * v + kz * s; R[4] = c + ky * ky * v; R[5] = ky * kz * v - kx * s; R[6] = kz * kx * v - ky * s; R[7] = kz * ky * v + kx * s; R[8] = c + kz * kz * v; return R;
}

export class Arkit {
  // options: model 'tiny' or 'nano' (whose resting face the weights are measured from) or rest (your own frame of 118);
  // base: URL of the folder with arkit.json and arkit.bin (browser); load: your own (name) => ArrayBuffer;
  // jaw: the jaw rotation, in radians past rest, that counts as jawOpen = 1; lookRange: the same for the eyeLook weights
  static async load({ model = 'tiny', base = null, load = null, ...options } = {}) {
    if (!load) { const { loader } = await import('./index.js'); load = await loader('arkit', base); }
    const meta = JSON.parse(new TextDecoder().decode(await load('arkit.json'))); return new Arkit(meta, await load('arkit.bin'), { model, ...options });
  }
  constructor(meta, buf, { model = 'tiny', rest = null, jaw = 0.35, lookRange = 0.5, ridge = 0.01 } = {}) {
    const d = {}; for (const [k, a] of Object.entries(meta.arrays)) { const n = a.shape.reduce((x, y) => x * y, 1); d[k] = a.dtype === 'uint32' ? new Uint32Array(buf, a.offset, n) : Float64Array.from(new Float32Array(buf, a.offset, n)); }
    Object.assign(this, d); this.names = meta.names; this.index = Object.fromEntries(this.names.map((n, i) => [n, i])); this.U = meta.vertices; this.nS = meta.skin; this.P = meta.points; this.jaw = jaw; this.lookRange = lookRange;
    this.rest = Float64Array.from(rest || meta.rest[model]); const K = this.K = this.names.length, n = this.n = 3 * (this.nS + this.P), jo = this.index.jawOpen;
    this.v = new Float64Array(this.U * 3); this.R = new Float64Array(9); this.restPoints = this.points(this.rest, new Float64Array(n));
    const A = this.A = Float64Array.from(this.shapes), step = Float64Array.from(this.rest); step[103] += 0.05; const p = this.points(step, new Float64Array(n));          // jawOpen is the jaw's own rotation: the direction it starts in, from rest
    for (let k = 0; k < n; k++) A[jo * n + k] = (p[k] - this.restPoints[k]) * jaw / 0.05;
    const free = this.free = []; this.names.forEach((x, i) => { if (!LOOK.includes(x) && i !== jo) free.push(i); }); const m = this.m = free.length, H = this.H = new Float64Array(m * m); let tr = 0;
    for (let a = 0; a < K; a++) { let s = 0; for (let k = 0; k < n; k++) s += A[a * n + k] * A[a * n + k]; tr += s; }
    for (let a = 0; a < m; a++) for (let b = a; b < m; b++) { let s = 0; const X = free[a] * n, Y = free[b] * n; for (let k = 0; k < n; k++) s += A[X + k] * A[Y + k]; H[a * m + b] = H[b * m + a] = s; }
    const lam = ridge * tr / K; for (let a = 0; a < m; a++) H[a * m + a] += lam;
    this.d = new Float64Array(n); this.b = new Float64Array(m); this.w = new Float64Array(m); this.z = new Float64Array(m); this.lo = new Uint8Array(m).fill(1); this.hi = new Uint8Array(m); this.L = new Float64Array(m * m); this.rhs = new Float64Array(m); this.out = new Float32Array(K);
  }
  points(f, out) {          // a frame -> the compared points in the head's frame: the skin vertices, then the control points (weighted)
    const U = this.U, v = this.v, E = this.expr, R = rotation(f[103], f[104], f[105], this.R), T = this.template, PD = this.jaw_dirs, JE = this.jaw_joint_expr, n3 = U * 3; v.set(T); let jx = this.jaw_joint[0], jy = this.jaw_joint[1], jz = this.jaw_joint[2];
    for (let i = 0; i < 100; i++) { const c = f[i]; if (c === 0) continue; const o = i * n3; for (let k = 0; k < n3; k++) v[k] += c * E[o + k]; jx += c * JE[3 * i]; jy += c * JE[3 * i + 1]; jz += c * JE[3 * i + 2]; }
    for (let p = 0; p < 9; p++) { const c = R[p] - (p % 4 === 0 ? 1 : 0); if (c === 0) continue; const o = p * n3; for (let k = 0; k < n3; k++) v[k] += c * PD[o + k]; }
    for (let u = 0; u < U; u++) { const w = this.jaw_weight[u]; if (w === 0) continue; const x = v[3 * u] - jx, y = v[3 * u + 1] - jy, z = v[3 * u + 2] - jz; v[3 * u] += w * (R[0] * x + R[1] * y + R[2] * z - x); v[3 * u + 1] += w * (R[3] * x + R[4] * y + R[5] * z - y); v[3 * u + 2] += w * (R[6] * x + R[7] * y + R[8] * z - z); }
    const nS = this.nS, S = this.skin, C = this.corners, B = this.bary, W = this.point_weight;
    for (let i = 0; i < nS; i++) for (let c = 0; c < 3; c++) out[3 * i + c] = v[3 * S[i] + c];
    for (let i = 0; i < this.P; i++) for (let c = 0; c < 3; c++) out[3 * (nS + i) + c] = W[i] * (B[3 * i] * v[3 * C[3 * i] + c] + B[3 * i + 1] * v[3 * C[3 * i + 1] + c] + B[3 * i + 2] * v[3 * C[3 * i + 2] + c]);
    return out;
  }
  box() {          // the weights in 0..1 that minimise w.H.w / 2 - b.w, exactly (an active-set solve, started from where the last frame's ended; the answer does not depend on the start)
    const { H, b, w, z, lo, hi, m, L, rhs } = this, tol = 1e-9, ix = []; for (let i = 0; i < m; i++) w[i] = hi[i] ? 1 : lo[i] ? 0 : w[i];
    for (let it = 0; it < 20 * m; it++) {
      for (;;) {          // the best weights with the bound ones held; walk towards them until none leaves 0..1
        ix.length = 0; for (let i = 0; i < m; i++) if (!lo[i] && !hi[i]) ix.push(i); const q = ix.length; if (!q) break;
        for (let a = 0; a < q; a++) { let s = b[ix[a]]; for (let j = 0; j < m; j++) if (lo[j] || hi[j]) s -= H[ix[a] * m + j] * w[j]; rhs[a] = s; }
        for (let a = 0; a < q; a++) for (let c = 0; c <= a; c++) { let s = H[ix[a] * m + ix[c]]; for (let k = 0; k < c; k++) s -= L[a * m + k] * L[c * m + k]; L[a * m + c] = a === c ? Math.sqrt(s) : s / L[c * m + c]; }          // Cholesky
        for (let a = 0; a < q; a++) { let s = rhs[a]; for (let k = 0; k < a; k++) s -= L[a * m + k] * rhs[k]; rhs[a] = s / L[a * m + a]; }
        for (let a = q - 1; a >= 0; a--) { let s = rhs[a]; for (let k = a + 1; k < q; k++) s -= L[k * m + a] * rhs[k]; rhs[a] = s / L[a * m + a]; }
        let step = Infinity, any = false; for (let a = 0; a < q; a++) { const i = ix[a], t = rhs[a]; z[i] = t; if (t < -tol) { any = true; step = Math.min(step, w[i] / Math.max(w[i] - t, 1e-300)); } else if (t > 1 + tol) { any = true; step = Math.min(step, (1 - w[i]) / Math.max(t - w[i], 1e-300)); } }
        if (!any) { for (let a = 0; a < q; a++) w[ix[a]] = z[ix[a]]; break; }
        step = Math.max(0, step);
        for (let a = 0; a < q; a++) { const i = ix[a], t = z[i], s = t < -tol ? w[i] / Math.max(w[i] - t, 1e-300) : t > 1 + tol ? (1 - w[i]) / Math.max(t - w[i], 1e-300) : Infinity; w[i] += step * (t - w[i]); if (s <= step + 1e-12) { if (t < 0) { lo[i] = 1; w[i] = 0; } else { hi[i] = 1; w[i] = 1; } } }
      }
      let k = -1, worst = 1e-10; for (let i = 0; i < m; i++) { if (!lo[i] && !hi[i]) continue; let g = -b[i]; for (let j = 0; j < m; j++) g += H[i * m + j] * w[j]; const bad = lo[i] ? -g : g; if (bad > worst) { worst = bad; k = i; } }          // a bound weight that would rather move inward
      if (k < 0) break; lo[k] = hi[k] = 0;
    }
    return w;
  }
  // A frame (118 numbers) -> its 51 weights. The returned array is reused by the next call: copy it to keep it.
  convert(f) {
    const { n, A, d, b, free, m, out } = this, jo = this.index.jawOpen, r = this.restPoints, wj = Math.min(1, Math.max(0, (f[103] - this.rest[103]) / this.jaw)), X = jo * n; this.points(f, d);
    for (let k = 0; k < n; k++) d[k] -= r[k] + wj * A[X + k];          // the jaw's turn is known; the other shapes explain what is left
    for (let a = 0; a < m; a++) { let s = 0; const o = free[a] * n; for (let k = 0; k < n; k++) s += A[o + k] * d[k]; b[a] = s; }
    const w = this.box(); out.fill(0); for (let a = 0; a < m; a++) out[free[a]] = Math.min(1, Math.max(0, w[a])); out[jo] = wj;
    const R = this.lookRange, set = (name, x) => { out[this.index[name]] = Math.min(1, Math.max(0, x / R)); };          // +x is the face's left; turning about +x looks down, about +y towards the face's left
    set('eyeLookDownLeft', f[109]); set('eyeLookUpLeft', -f[109]); set('eyeLookOutLeft', f[110]); set('eyeLookInLeft', -f[110]);
    set('eyeLookDownRight', f[112]); set('eyeLookUpRight', -f[112]); set('eyeLookInRight', f[113]); set('eyeLookOutRight', -f[113]);
    return out;
  }
}
