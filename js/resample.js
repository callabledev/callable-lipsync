// A streaming resampler: audio at any rate in, 16 kHz (or any rate) out, anti-aliased by a windowed-sinc filter.
// Output sample j is the input at time j / outRate from the stream's first sample: no delay, so timestamps stay exact
// (the output for a moment is ready once the input is `reach` seconds past it). The same input cut into different
// chunks gives the same output.
//
//   const r = new Resampler(48000);           // to 16 kHz
//   const y = r.push(block);                  // Float32Array: the output samples this block completes (possibly none)
export class Resampler {
  constructor(inRate, outRate = 16000, { zeros = 16, phases = 256 } = {}) {
    this.step = inRate / outRate; this.same = inRate === outRate;          // input samples per output sample
    const down = Math.min(1, outRate / inRate), fc = 0.45 * down;          // cutoff, cycles per input sample: 0.9 of the lower Nyquist
    this.R = zeros / down; this.P = phases; this.reach = this.R / inRate;          // the kernel's half-width in input samples
    const n = Math.ceil(this.R * phases) + 2, T = this.table = new Float64Array(n);
    for (let k = 0; k < n; k++) { const x = k / phases; if (x >= this.R) break; const w = 0.5 + 0.5 * Math.cos(Math.PI * x / this.R), a = 2 * Math.PI * fc * x; T[k] = w * (x === 0 ? 2 * fc : Math.sin(a) / (Math.PI * x)); }
    this.buf = new Float32Array(4096); this.base = 0; this.n = 0; this.j = 0;          // input samples [base, n) are held; j: the next output sample
  }
  push(x) {
    if (this.same) { this.n += x.length; this.j += x.length; return Float32Array.from(x); }
    const keep = Math.min(this.n, Math.max(this.base, Math.floor(this.j * this.step - this.R) - 1)), held = this.n - keep;          // drop the input no output needs any more
    if (keep > this.base || held + x.length > this.buf.length) {
      const size = Math.max(this.buf.length, 2 ** Math.ceil(Math.log2(held + x.length))), b = size > this.buf.length ? new Float32Array(size) : this.buf;
      if (b === this.buf) b.copyWithin(0, keep - this.base, this.n - this.base);
      else b.set(this.buf.subarray(keep - this.base, this.n - this.base));
      this.buf = b; this.base = keep;
    }
    this.buf.set(x, this.n - this.base); this.n += x.length;
    const out = [], { buf, base, step, R, P, table } = this;
    for (;;) {
      const p = this.j * step, hi = Math.floor(p + R); if (hi >= this.n) break;
      let s = 0, ws = 0;
      for (let i = Math.ceil(p - R); i <= hi; i++) {
        const d = Math.abs(i - p) * P, k = Math.floor(d), h = table[k] + (d - k) * (table[k + 1] - table[k]); ws += h; if (i >= 0) s += h * buf[i - base];
      }
      out.push(s / ws); this.j++;
    }
    return Float32Array.from(out);
  }
}
