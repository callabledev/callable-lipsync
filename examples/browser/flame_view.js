// The FLAME 2023 Open mesh in three.js: vertices come from flame_math.js every frame.
import * as THREE from 'three'; import { OrbitControls } from './vendor/OrbitControls.js';
class GLView {
  constructor(canvas, flame) {
    this.canvas = canvas; this.flame = flame; const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); r.setPixelRatio(Math.min(window.devicePixelRatio, 2)); r.outputColorSpace = THREE.SRGBColorSpace;
    const s = this.scene = new THREE.Scene(), g = this.geometry = new THREE.BufferGeometry(), zero = new Float32Array(118); flame.blend(zero); const rest = flame.pose(zero);
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(rest), 3)); const col = new Float32Array(flame.colors.length); for (let i = 0; i < col.length; i++) col[i] = Math.pow(flame.colors[i] / 255, 2.2); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(new THREE.BufferAttribute(new Uint16Array(flame.faces), 1)); g.computeVertexNormals();
    s.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0.0 }))); s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0x1b0a0d, side: THREE.BackSide })));          // the inside of the mouth: back faces, dark
    s.add(new THREE.HemisphereLight(0xffffff, 0x30364a, 1.1)); const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(-0.6, 0.7, 1.5); s.add(key); const rim = new THREE.DirectionalLight(0x8fb4ff, 0.9); rim.position.set(1.2, 0.4, -0.8); s.add(rim);
    let lo = Infinity, hi = -Infinity; for (let i = 1; i < rest.length; i += 3) { lo = Math.min(lo, rest[i]); hi = Math.max(hi, rest[i]); } const H = (hi - lo) / 0.86, fov = 20;
    this.target = new THREE.Vector3(0, (hi + lo) / 2 + 0.01, 0.02); this.dist = H / (2 * Math.tan(fov * Math.PI / 360)); this.camera = new THREE.PerspectiveCamera(fov, 1, 0.05, 20);
    const c = this.controls = new OrbitControls(this.camera, canvas); c.enableDamping = true; c.enablePan = false; c.minDistance = this.dist * 0.5; c.maxDistance = this.dist * 2; c.minPolarAngle = Math.PI * 0.2; c.maxPolarAngle = Math.PI * 0.8; this.reset(); canvas.addEventListener('dblclick', () => this.reset());
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement); this.resize();
  }
  reset() { this.camera.position.set(this.target.x, this.target.y, this.target.z + this.dist); this.controls.target.copy(this.target); this.controls.update(); }
  resize() { const p = this.canvas.parentElement, w = p.clientWidth, h = p.clientHeight; if (!w || !h) return; this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); }
  // After flame.blend(f): pose and draw.
  draw(f) { const a = this.geometry.attributes.position; this.flame.pose(f, { out: a.array }); a.needsUpdate = true; this.geometry.computeVertexNormals(); this.controls.update(); this.renderer.render(this.scene, this.camera); }
}

// The same mesh without WebGL: triangles sorted back to front on a 2D canvas, flat-shaded (back faces dark: the inside of the mouth).
class CanvasView {
  constructor(canvas, flame) {
    this.canvas = canvas; this.flame = flame; this.ctx = canvas.getContext('2d'); const zero = new Float32Array(118); flame.blend(zero); const rest = flame.pose(zero); this.v = new Float32Array(rest.length); this.p = new Float32Array(rest.length);
    let lo = Infinity, hi = -Infinity; for (let i = 1; i < rest.length; i += 3) { lo = Math.min(lo, rest[i]); hi = Math.max(hi, rest[i]); } this.fov = 20; this.target = [0, (hi + lo) / 2 + 0.01, 0.02]; this.dist = (hi - lo) / 0.86 / (2 * Math.tan(this.fov * Math.PI / 360)); this.yaw = 0; this.pitch = 0;
    const F = flame.faces, nf = F.length / 3, C = flame.colors; this.nf = nf; this.fc = new Float32Array(nf * 3); for (let i = 0; i < nf; i++) for (let c = 0; c < 3; c++) this.fc[3 * i + c] = (C[3 * F[3 * i] + c] + C[3 * F[3 * i + 1] + c] + C[3 * F[3 * i + 2] + c]) / 3;
    this.z = new Float32Array(nf); this.order = new Uint32Array(nf); this.shade = new Float32Array(nf);
    let drag = null; canvas.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, this.yaw, this.pitch]; canvas.setPointerCapture(e.pointerId); }); canvas.addEventListener('pointermove', e => { if (drag) { this.yaw = Math.max(-1.2, Math.min(1.2, drag[2] + (e.clientX - drag[0]) * 0.008)); this.pitch = Math.max(-0.6, Math.min(0.6, drag[3] + (e.clientY - drag[1]) * 0.008)); } }); canvas.addEventListener('pointerup', () => { drag = null; }); canvas.addEventListener('dblclick', () => { this.yaw = this.pitch = 0; });
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement); this.resize();
  }
  resize() { const p = this.canvas.parentElement, r = Math.min(window.devicePixelRatio, 1.5); this.w = p.clientWidth; this.h = p.clientHeight; this.canvas.width = Math.round(this.w * r); this.canvas.height = Math.round(this.h * r); this.ctx.setTransform(r, 0, 0, r, 0, 0); }
  draw(f) {
    const { ctx, v, p, flame, nf, z, order, shade, fc } = this, F = flame.faces, n = flame.nv; flame.pose(f, { out: v });
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), foc = this.h / 2 / Math.tan(this.fov * Math.PI / 360), [tx, ty, tz] = this.target;
    for (let i = 0; i < n; i++) { const x = v[3 * i] - tx, y = v[3 * i + 1] - ty, zz = v[3 * i + 2] - tz, x1 = cy * x + sy * zz, z1 = -sy * x + cy * zz, y2 = cp * y - sp * z1, z2 = sp * y + cp * z1, d = this.dist - z2; p[3 * i] = this.w / 2 + foc * x1 / d; p[3 * i + 1] = this.h / 2 - foc * y2 / d; p[3 * i + 2] = z2; v[3 * i] = x1; v[3 * i + 1] = y2; v[3 * i + 2] = z2; }
    const lx = -0.33, ly = 0.42, lz = 0.85;
    for (let i = 0; i < nf; i++) {
      const a = 3 * F[3 * i], b = 3 * F[3 * i + 1], c = 3 * F[3 * i + 2], area = (p[b] - p[a]) * (p[c + 1] - p[a + 1]) - (p[c] - p[a]) * (p[b + 1] - p[a + 1]); z[i] = p[a + 2] + p[b + 2] + p[c + 2]; order[i] = i;
      if (area >= 0) { shade[i] = -1; continue; }          // facing away (y runs down on the screen)
      const ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2], wx = v[c] - v[a], wy = v[c + 1] - v[a + 1], wz = v[c + 2] - v[a + 2], nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx, l = Math.hypot(nx, ny, nz) || 1; shade[i] = 0.38 + 0.72 * Math.max(0, (nx * lx + ny * ly + nz * lz) / l);
    }
    order.sort((a, b) => z[a] - z[b]); ctx.clearRect(0, 0, this.w, this.h); ctx.lineWidth = 0.6; ctx.lineJoin = 'round';
    for (let k = 0; k < nf; k++) {
      const i = order[k], a = 3 * F[3 * i], b = 3 * F[3 * i + 1], c = 3 * F[3 * i + 2], s = shade[i], col = s < 0 ? '#1b0a0d' : `rgb(${Math.min(255, fc[3 * i] * s) | 0},${Math.min(255, fc[3 * i + 1] * s) | 0},${Math.min(255, fc[3 * i + 2] * s) | 0})`;
      ctx.beginPath(); ctx.moveTo(p[a], p[a + 1]); ctx.lineTo(p[b], p[b + 1]); ctx.lineTo(p[c], p[c + 1]); ctx.closePath(); ctx.fillStyle = ctx.strokeStyle = col; ctx.fill(); ctx.stroke();
    }
  }
}
// WebGL when the browser has it, the canvas renderer otherwise (the canvas element is replaced: one that failed to give a WebGL context cannot give a 2D one).
export function FlameView(canvas, flame) {
  const probe = document.createElement('canvas'); if (probe.getContext('webgl2') || probe.getContext('webgl')) { try { const v = new GLView(canvas, flame); v.kind = 'WebGL'; return v; } catch (e) { const c = canvas.cloneNode(false); canvas.replaceWith(c); canvas = c; } }
  const v = new CanvasView(canvas, flame); v.kind = 'canvas'; return v;
}
