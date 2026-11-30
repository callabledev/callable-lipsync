// The node's worker made slower than real time (every 40 ms of audio costs 60 ms more to run), to test that it skips
// ahead instead of falling further and further behind.
import { LipSync } from '../../js/index.js';
import '../../js/web-worker.js';
const process = LipSync.prototype.process, spin = (ms) => { const t = performance.now(); while (performance.now() - t < ms) { /* busy */ } };
LipSync.prototype.process = function (samples) { spin(60 * samples.length / 640); return process.call(this, samples); };
