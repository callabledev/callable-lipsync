// A 2D vector face driven by ARKit blendshape weights. 118 control points on FLAME (jaw line, nose, and MediaPipe's
// dense contours of lips, eyes and brows: arkit.bin pts), each ARKit shape a displacement of them (dpts); the picture
// is smooth curves through the points. The head's turn, lean and travel move the points as a whole; teeth, tongue,
// hair, ears and shoulders are drawn around them.
import { rodrigues } from './flame_math.js';
const C = { skin: '#f4cfb3', skin2: '#eebf9f', edge: '#d39a79', shadow: 'rgba(150, 84, 58, 0.30)', hair: '#2e2420', hair2: '#4a3a33', brow: '#30241f', white: '#fdfcf9', iris: '#4f86a6', iris2: '#2c5873', pupil: '#101318', lash: '#2a1f1c', lip: '#d5837c', lip2: '#bd6663', mouth: '#4a141b', tongue: '#d8707a', teeth: '#fbf8f0', gum: '#dd8a8e', nose: '#cf9778', shirt: '#35596d', shirt2: '#2a4758', blush: 'rgba(236, 120, 110, 0.20)' };
const BROW = 2.5, NECK = 0.052;          // brow motion gain; how much of FLAME's long neck the picture leaves out (m)
function smooth(ctx, P, closed, tension = 0.5, move = true) {          // a Catmull-Rom curve through points [[x, y], ...]
  const n = P.length, g = i => (closed ? P[(i + n) % n] : P[Math.min(n - 1, Math.max(0, i))]); if (move) ctx.moveTo(P[0][0], P[0][1]); else ctx.lineTo(P[0][0], P[0][1]);
  for (let i = 0; i < (closed ? n : n - 1); i++) { const a = g(i - 1), b = g(i), c = g(i + 1), d = g(i + 2); ctx.bezierCurveTo(b[0] + (c[0] - a[0]) * tension / 3, b[1] + (c[1] - a[1]) * tension / 3, c[0] - (d[0] - b[0]) * tension / 3, c[1] - (d[1] - b[1]) * tension / 3, c[0], c[1]); }
  if (closed) ctx.closePath();
}
export class Face2D {
  // rest: the model's resting frame. jawOpen moves the control points as FLAME's jaw does from there (1 = `jaw` rad), which is what the converter means by jawOpen; the shape set's own jawOpen is not FLAME's jaw.
  constructor(canvas, data, flame, names, rest = null, jaw = 0.35) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.pts = new Float32Array(data.pts); this.dpts = new Float32Array(data.dpts);
    if (rest) {
      const P = data.ptri.length / 3, only = new Uint32Array(data.ptri), B = data.pbary, jo = names.indexOf('jawOpen'), at = f => { flame.blend(f); const v = flame.pose(f, { only, face: true, out: new Float32Array(only.length * 3) }), o = new Float32Array(P * 3); for (let i = 0; i < P; i++) for (let c = 0; c < 3; c++) o[3 * i + c] = B[3 * i] * v[9 * i + c] + B[3 * i + 1] * v[9 * i + 3 + c] + B[3 * i + 2] * v[9 * i + 6 + c]; return o; };
      const step = new Float32Array(rest); step[103] += 0.05; const a = at(rest), b = at(step); for (let k = 0; k < P * 3; k++) this.dpts[jo * P * 3 + k] = (b[k] - a[k]) * jaw / 0.05;
    } this.g = data.meta.groups; this.N = this.pts.length / 3;
    const g0 = this.g, K0 = names.length, N0 = this.N, li = g0.lipi[0]; for (let j = 1; j < 10; j++) { const a = 3 * (li + j), b = 3 * (li + 20 - j); for (const c of [1, 2]) { const mid = (this.pts[a + c] + this.pts[b + c]) / 2; this.pts[a + c] = this.pts[b + c] = mid; } }          // FLAME's inner lip points sit 1.5 mm apart with the mouth shut: at rest the 2D mouth is a closed line
    for (let k = 0; k < K0; k++) { for (const n of ['nose', 'bridge']) this.dpts.fill(0, (k * N0 + g0[n][0]) * 3, (k * N0 + g0[n][0] + g0[n][1]) * 3); for (const n of ['browL', 'browR']) for (let i = (k * N0 + g0[n][0]) * 3; i < (k * N0 + g0[n][0] + g0[n][1]) * 3; i++) this.dpts[i] *= BROW; }          // the nose is rigid; FLAME's brows travel about 2 mm, drawn larger here to be seen
    this.outline = data.outline; this.neck = data.meta.neck; this.flame = flame; this.ix = Object.fromEntries(names.map((x, i) => [x, i])); this.K = names.length; this.p = new Float32Array(this.N * 3); this.Rn = new Float32Array(9); this.Rg = new Float32Array(9);
    flame.blend(new Float32Array(118)); let top = -1; for (let i = 1; i < this.outline.length; i += 2) top = Math.max(top, this.outline[i]); this.bottom = this.neck[2] + NECK - 0.075 - flame.J[1]; this.top = top + 0.016 - flame.J[1];          // the picture's extent in y, from the root joint
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement); this.resize();
  }
  resize() { const p = this.canvas.parentElement, r = Math.min(window.devicePixelRatio, 2); this.w = p.clientWidth; this.h = p.clientHeight; this.canvas.width = Math.round(this.w * r); this.canvas.height = Math.round(this.h * r); this.ctx.setTransform(r, 0, 0, r, 0, 0); }
  // weights: the frame's ARKit weights; f: the frame (for the head's pose); call after flame.blend(f) (the joints).
  draw(w, f) {
    const { ctx, pts, dpts, p, K, N, g } = this, J = this.flame.J, Rn = rodrigues(f[106], f[107], f[108], this.Rn), Rg = rodrigues(f[100], f[101], f[102], this.Rg); p.set(pts);
    for (let k = 0; k < K; k++) { const c = w[k]; if (c < 1e-3) continue; const d = dpts.subarray(k * N * 3, (k + 1) * N * 3); for (let i = 0; i < N * 3; i++) p[i] += c * d[i]; }
    const span = this.top - this.bottom, s = Math.min(this.h / (span * 1.04), this.w / 0.40), cx = this.w / 2, cy = this.h / 2 + s * (this.top + this.bottom) / 2;          // px per m; the root joint sits at the origin
    const body = (a, b, c) => [cx + s * (Rg[0] * a + Rg[1] * b + Rg[2] * c + f[115]), cy - s * (Rg[3] * a + Rg[4] * b + Rg[5] * c + f[116])], B = (x, y, z) => body(x - J[0], y - J[1], z - J[2]);
    const H = (x, y, z) => { x -= J[3]; y -= J[4]; z -= J[5]; return body(Rn[0] * x + Rn[1] * y + Rn[2] * z + J[3] - J[0], Rn[3] * x + Rn[4] * y + Rn[5] * z + J[4] - J[1], Rn[6] * x + Rn[7] * y + Rn[8] * z + J[5] - J[2]); };
    const P = []; for (let i = 0; i < N; i++) P.push(H(p[3 * i], p[3 * i + 1], p[3 * i + 2])); const G = n => P.slice(g[n][0], g[n][0] + g[n][1]), R = (n, i) => { const k = 3 * (g[n][0] + i); return [pts[k], pts[k + 1], pts[k + 2]]; }, m = v => v * s;
    const fill = (c, path) => { ctx.beginPath(); path(); ctx.fillStyle = c; ctx.fill(); }, stroke = (c, wd, path, alpha = 1) => { ctx.beginPath(); path(); ctx.strokeStyle = c; ctx.lineWidth = m(wd); ctx.globalAlpha = alpha; ctx.stroke(); ctx.globalAlpha = 1; };
    ctx.clearRect(0, 0, this.w, this.h); ctx.lineJoin = ctx.lineCap = 'round';
    const jaw = G('jaw'), jx = Math.abs(pts[0]), ey = R('eyeL', 0)[1], by = Math.max(R('browL', 7)[1], R('browR', 7)[1]), chin = R('jaw', 8), [nx0, nx1, ny0] = this.neck, ny = ny0 + NECK;
    // shoulders and neck: the shirt follows the chest, the neck joins it to the head
    const neck = [H(-0.045, chin[1] + 0.06, -0.03), B(-0.049, ny + 0.03, -0.02), B(-0.055, ny - 0.03, -0.02), B(0.055, ny - 0.03, -0.02), B(0.049, ny + 0.03, -0.02), H(0.045, chin[1] + 0.06, -0.03)];
    fill(C.skin2, () => smooth(ctx, neck, true, 0.3));
    ctx.save(); ctx.beginPath(); smooth(ctx, neck, true, 0.3); ctx.clip(); ctx.translate(0, m(0.016)); fill(C.shadow, () => smooth(ctx, jaw, true, 0.5)); ctx.restore();          // the jaw's shadow on the neck
    const sh = [[-0.6, ny - 0.2], [-0.32, ny - 0.085], [-0.2, ny - 0.04], [-0.12, ny - 0.008], [-0.058, ny + 0.008], [-0.03, ny - 0.012], [0, ny - 0.02], [0.03, ny - 0.012], [0.058, ny + 0.008], [0.12, ny - 0.008], [0.2, ny - 0.04], [0.32, ny - 0.085], [0.6, ny - 0.2]].map(q => B(q[0], q[1], -0.02));          // the shoulders run on past the picture's edge: a shirt that ended at the shoulder showed its end whenever the body swayed
    fill(C.shirt, () => { smooth(ctx, sh, false, 0.45); ctx.lineTo(sh[12][0], this.h + 10); ctx.lineTo(sh[0][0], this.h + 10); ctx.closePath(); }); stroke(C.shirt2, 0.004, () => smooth(ctx, sh.slice(4, 9), false, 0.45));
    // the skull: its outline above the eyes, and the same pushed out for the hair behind it
    const skull = [], back = [], hc = ey + 0.03; for (let i = 0; i < this.outline.length / 2; i++) { const ox = this.outline[2 * i], oy = this.outline[2 * i + 1]; if (oy <= ey + 0.012) continue; const x = Math.sign(ox) * Math.min(Math.abs(ox), jx + 0.006 + (oy - ey) * 0.5); skull.push(H(x, oy, -0.02)); back.push(H(x * 1.1, hc + (oy - hc) * 1.13 + 0.004, -0.03)); }
    fill(C.hair, () => { ctx.moveTo(...H(jx + 0.012, ey + 0.008, -0.03)); smooth(ctx, back, false, 0.5, false); ctx.lineTo(...H(-jx - 0.012, ey + 0.008, -0.03)); ctx.closePath(); });          // down to the ears' tops only: lower, it showed as a dark gap between cheek and ear when the head turned
    for (const sd of [-1, 1]) { const e = [[jx - 0.016, ey + 0.01], [jx + 0.001, ey + 0.012], [jx + 0.014, ey + 0.016], [jx + 0.018, ey - 0.006], [jx + 0.01, ey - 0.036], [jx - 0.001, ey - 0.04], [jx - 0.016, ey - 0.038]].map(q => H(sd * q[0], q[1], -0.03)); fill(C.skin2, () => { smooth(ctx, e, false, 0.6); ctx.closePath(); }); stroke(C.edge, 0.0014, () => smooth(ctx, e, false, 0.6)); stroke(C.edge, 0.0014, () => smooth(ctx, [[jx + 0.004, ey + 0.004], [jx + 0.011, ey + 0.002], [jx + 0.009, ey - 0.02]].map(q => H(sd * q[0], q[1], -0.03)), false), 0.7); }
    // the face
    const shape = jaw.concat(skull), fc = H(0, ey - 0.02, 0.08), grad = ctx.createRadialGradient(fc[0], fc[1], m(0.02), fc[0], fc[1], m(0.13)); grad.addColorStop(0, C.skin); grad.addColorStop(1, C.skin2);
    fill(grad, () => smooth(ctx, shape, true, 0.5)); stroke(C.edge, 0.0014, () => smooth(ctx, jaw, false, 0.5));
    ctx.save(); ctx.beginPath(); smooth(ctx, shape, true, 0.5); ctx.clip();
    for (const sd of [-1, 1]) { const c = H(sd * 0.043, ey - 0.047, 0.06), gr = ctx.createRadialGradient(c[0], c[1], 0, c[0], c[1], m(0.024)); gr.addColorStop(0, C.blush); gr.addColorStop(1, 'rgba(236, 120, 110, 0)'); fill(gr, () => ctx.arc(c[0], c[1], m(0.024), 0, 7)); } ctx.restore();
    // hair in front: a hairline with a side part, up to the skull's outline
    const line = [[-jx - 0.005, ey - 0.012, 0.0], [-jx + 0.004, by + 0.012, 0.02], [-0.058, by + 0.038, 0.06], [-0.03, by + 0.05, 0.09], [-0.012, by + 0.036, 0.1], [0.012, by + 0.058, 0.1], [0.045, by + 0.05, 0.08], [jx - 0.008, by + 0.026, 0.03], [jx + 0.005, ey - 0.012, 0.0]].map(q => H(q[0], q[1], q[2]));
    fill(C.hair, () => { smooth(ctx, line, false, 0.5); for (let i = 0; i < back.length; i++) ctx.lineTo(back[i][0], back[i][1]); ctx.closePath(); });
    stroke(C.hair2, 0.0028, () => smooth(ctx, [[-0.005, by + 0.07, 0.05], [0.025, by + 0.076, 0.05], [0.05, by + 0.066, 0.03]].map(q => H(q[0], q[1], q[2])), false), 0.7);
    // nose
    const br = G('bridge'), ns = G('nose'); stroke(C.nose, 0.002, () => smooth(ctx, [[br[2][0] * 0.5 + ns[0][0] * 0.5, br[2][1]], [br[3][0] * 0.45 + ns[0][0] * 0.55, br[3][1] * 0.6 + br[2][1] * 0.4], ns[0]], false, 0.8), 0.4); stroke(C.nose, 0.0024, () => smooth(ctx, ns, false, 0.7)); for (const k of [1, 3]) fill('rgba(120, 64, 48, 0.45)', () => ctx.ellipse(ns[k][0], ns[k][1] - m(0.0008), m(0.0026), m(0.0013), 0, 0, 7));
    // brows
    for (const n of ['browL', 'browR']) fill(C.brow, () => smooth(ctx, G(n), true, 0.5));
    // eyes: the iris moves with the eyeLook shapes, behind the lids
    for (const [n, side, L] of [['eyeL', 1, 'Left'], ['eyeR', -1, 'Right']]) {
      const e = G(n), look = k => w[this.ix['eyeLook' + k + L]] || 0; let ex = 0, eyy = 0, ez = 0; for (let i = 0; i < 16; i++) { const q = R(n, i); ex += q[0] / 16; eyy += q[1] / 16; ez += q[2] / 16; }
      const c = H(ex + side * (look('Out') - look('In')) * 0.0075, eyy + (look('Up') - look('Down')) * 0.0055 + 0.0006, ez), upper = [e[8], ...e.slice(9), e[0]], ir = ctx.createRadialGradient(c[0], c[1], m(0.0015), c[0], c[1], m(0.0064)); ir.addColorStop(0, C.iris); ir.addColorStop(0.75, C.iris); ir.addColorStop(1, C.iris2);
      ctx.save(); ctx.beginPath(); smooth(ctx, e, true, 0.5); ctx.fillStyle = C.white; ctx.fill(); ctx.clip();
      fill(ir, () => ctx.arc(c[0], c[1], m(0.0064), 0, 7)); fill(C.pupil, () => ctx.arc(c[0], c[1], m(0.0027), 0, 7)); fill('rgba(255, 255, 255, 0.9)', () => ctx.arc(c[0] - m(0.0022), c[1] - m(0.0022), m(0.0012), 0, 7));
      stroke('#3b2a24', 0.0042, () => smooth(ctx, upper, false, 0.5), 0.28); ctx.restore();          // the upper lid's shadow on the eye
      stroke(C.lash, 0.0024, () => { smooth(ctx, upper, false, 0.5); ctx.lineTo(e[0][0] + side * m(0.0025), e[0][1] - m(0.0012)); }); stroke(C.edge, 0.0012, () => smooth(ctx, e.slice(0, 9), false, 0.5), 0.8);
      stroke(C.edge, 0.0013, () => smooth(ctx, upper.slice(1, -1).map(q => [q[0], q[1] - m(0.0042)]), false, 0.5), 0.7);          // the lid's crease
    }
    // mouth: lips, the opening, tongue and teeth behind it (the upper teeth stay with the head, the lower ones and the tongue go with the chin)
    const lo = G('lipo'), li = G('lipi'), i0 = g.lipi[0], dj = [p[24] - pts[24], p[25] - pts[25], p[26] - pts[26]];
    fill(C.lip, () => smooth(ctx, lo, true, 0.5)); fill(C.lip2, () => { smooth(ctx, [lo[0], ...lo.slice(11).reverse(), lo[10]], false, 0.5); smooth(ctx, [li[10], ...li.slice(11), li[0]], false, 0.5, false); ctx.closePath(); });
    stroke('rgba(255, 255, 255, 0.9)', 0.0016, () => smooth(ctx, [3, 4, 5, 6, 7].map(k => [(lo[k][0] * 0.62 + li[k][0] * 0.38), (lo[k][1] * 0.62 + li[k][1] * 0.38)]), false, 0.5), 0.28);
    ctx.save(); ctx.beginPath(); smooth(ctx, li, true, 0.5); ctx.fillStyle = C.mouth; ctx.fill(); ctx.clip();
    const rest = k => [pts[3 * (i0 + k)], pts[3 * (i0 + k) + 1], pts[3 * (i0 + k) + 2]], up = [0, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10].map(rest), dn = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(rest), x0 = Math.abs(up[0][0]), zt = up[5][2] - 0.005, ym = up[5][1], yl = dn[5][1];
    // teeth, drawn flat: each tooth at an adult's average size as seen from the front (the arch turns away, so the side teeth look narrower: [width, height, how far its edge is from the incisors' line] in m). The upper incisors end 2 mm below the line where the lips meet; the lower ones reach that line when the jaw is closed, behind the upper ones
    const ys = (ym + yl) / 2, ue = ys - 0.002, le = ys, dl = [0, 0, 0], tint = ['#fbf8f0', '#f7f3e9', '#ece6d9', '#ddd5c6', '#cbc2b3', '#b9b0a2'];
    for (const n of ['jawOpen', 'jawLeft', 'jawRight', 'jawForward']) { const k = this.ix[n], c = k == null ? 0 : w[k], o = (k * N + i0 + 5) * 3; if (c > 1e-3) for (let a = 0; a < 3; a++) dl[a] += c * dpts[o + a]; }          // the lower teeth go with the jaw alone: as far as the jaw shapes carry the lower lip, not the shapes that move only the lip
    const row = (spec, edge, sg, d) => {          // sg -1: crowns hang down from the gum (upper), 1: stand up (lower)
      const T = (x, y) => H(x + d[0], y + d[1], zt + d[2]), half = spec.reduce((a, t) => a + t[0], 0);
      fill(C.gum, () => { for (const q of [[-half - 0.002, edge - sg * 0.0058], [half + 0.002, edge - sg * 0.0058], [half + 0.002, edge - sg * 0.02], [-half - 0.002, edge - sg * 0.02]]) ctx.lineTo(...T(q[0], q[1])); ctx.closePath(); });
      for (const side of [-1, 1]) { let x = half; for (let k = spec.length - 1; k >= 0; k--) {          // from the back teeth to the front ones
        const [tw, th, off, tip] = spec[k], x1 = side * x, x0 = side * (x - tw), xc = (x0 + x1) / 2, e = edge - sg * off, Y = fr => e - sg * fr * th, X = fr => x0 + (x1 - x0) * fr; x -= tw;
        const o = [[X(0.03), Y(0.14)], [X(0.16), Y(0.02 + tip * 0.6)], [xc, Y(-tip)], [X(0.84), Y(0.02 + tip * 0.6)], [X(0.97), Y(0.14)], [X(0.985), Y(0.5)], [X(0.9), Y(0.84)], [X(0.72), Y(0.97)], [xc, Y(1)], [X(0.28), Y(0.97)], [X(0.1), Y(0.84)], [X(0.015), Y(0.5)]].map(q => T(q[0], q[1]));
        fill(tint[k], () => smooth(ctx, o, true, 0.45)); stroke('#7a6654', 0.00035, () => smooth(ctx, o, true, 0.45), 0.45);
      } }
    };
    const tg = H(dl[0], le - 0.0055 + dl[1], zt - 0.004 + dl[2]); fill(C.tongue, () => ctx.ellipse(tg[0], tg[1], m(0.015), m(0.0065), 0, 0, 7));
    row([[0.0050, 0.0090, 0, 0], [0.0052, 0.0095, 0, 0], [0.0048, 0.0105, 0.0002, 0.05], [0.0036, 0.0080, 0.0010, 0.02], [0.0028, 0.0075, 0.0010, 0], [0.0024, 0.0070, 0.0008, 0]], le, 1, dl);
    row([[0.0085, 0.0105, 0, 0], [0.0062, 0.0090, 0.0008, 0], [0.0048, 0.0100, 0.0002, 0.06], [0.0036, 0.0085, 0.0006, 0.02], [0.0028, 0.0080, 0.0008, 0], [0.0024, 0.0075, 0.0010, 0]], ue, -1, [0, 0, 0]);
    stroke('#000', 0.004, () => smooth(ctx, [li[10], ...li.slice(11), li[0]], false, 0.5), 0.18); ctx.restore();          // the upper lip's shadow inside
    stroke('#8a3c40', 0.0011, () => smooth(ctx, li, true, 0.5), 0.9);
  }
}
