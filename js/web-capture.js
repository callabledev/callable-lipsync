// The AudioWorklet half of LipSyncNode (web.js): passes its input, mixed to mono by the node, to the worker that runs the
// model, every 20 ms (at any sample rate), each chunk tagged with the audio clock's sample index of its first sample. Self-contained (no
// imports), so a bundler can copy it as it is.
class CallableLipSyncCapture extends AudioWorkletProcessor {
  constructor() {
    super(); this.to = null; this.on = false; this.pending = null; this.alive = true; this.stream = 0; this.size = Math.max(128, Math.round(sampleRate * 0.02)); this.buf = null; this.n = 0; this.t = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'port') this.to = m.port;
      else if (m.type === 'start') { this.send(); this.pending = m; this.on = false; }          // the stream starts with the next block
      else if (m.type === 'stop') { this.send(); this.pending = null; if (this.on && this.to) this.to.postMessage({ type: 'stop', stream: this.stream }); this.on = false; }          // the worker drops what it still holds of the stream
      else if (m.type === 'set') { if (this.pending) this.pending.expressiveness = m.expressiveness; else if (this.to) this.to.postMessage({ ...m, stream: this.stream }); }          // in order with the stream's start
      else if (m.type === 'close') { this.send(); this.alive = false; this.on = false; if (this.to) this.to.close(); }
    };
  }
  send() {
    if (this.on && this.n && this.to) { const x = this.buf.subarray(0, this.n); this.to.postMessage({ type: 'audio', stream: this.stream, frame: this.t, samples: x }, [x.buffer]); }
    this.buf = null; this.n = 0;
  }
  process(inputs) {
    if (!this.alive) return false;
    if (this.pending && this.to) { const m = this.pending; this.pending = null; this.stream = m.stream; this.on = true; this.to.postMessage({ ...m, frame: currentFrame, rate: sampleRate }); }
    if (!this.on) return true;
    const ch = inputs[0] && inputs[0][0], len = ch ? ch.length : (typeof renderQuantumSize !== 'undefined' ? renderQuantumSize : 128);
    if (!this.buf) { this.buf = new Float32Array(Math.max(this.size, len)); this.t = currentFrame; }
    if (ch) this.buf.set(ch, this.n); else this.buf.fill(0, this.n, this.n + len);          // nothing connected: silence
    this.n += len; if (this.n >= this.size || this.n + len > this.buf.length) this.send();
    return true;
  }
}
registerProcessor('callable-lipsync-capture', CallableLipSyncCapture);
