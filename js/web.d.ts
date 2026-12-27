import type { ModelName } from './index.js';
export interface LipSyncNodeOptions {
  model?: ModelName;
  /** Seconds of audio the model hears before a frame is due. More: better head motion, longer delay. Default 0.16. nano ignores it (keeping it for a switch to tiny) and always uses 0.16; `delay` shows what is in effect. */
  ahead?: 0.64 | 0.48 | 0.32 | 0.16 | 0.08 | 0;
  seed?: number | null;
  /** 1 to 3 (tiny): how strongly head and eyes react to the speech. Default 2. */
  expressiveness?: number;
  /** true (default): the audio is heard through `output`, frames follow it. false: a microphone or audio not played here. */
  playback?: boolean;
  /** Also compute the 51 ARKit weights (default true). */
  arkit?: boolean;
  /** Seconds added to the delay for the computation, 0 to 1 (default 0.08). */
  margin?: number;
  /** Seconds the face is drawn before its sound is heard, 0 to 0.5 (default 0.03): a screen shows a drawing one or two refreshes
   * later, so the two then meet. Added to `delay`. Raise it for a display that shows its picture late, such as a TV. Not used with playback: false. */
  lead?: number;
  /** URL of the folder with tiny/, nano/ and arkit/, relative to the page (default: this version's models on the jsDelivr CDN). */
  base?: string | URL;
  /** URL of onnxruntime-web's ort.wasm.min.mjs, relative to the page (default: the jsDelivr CDN). */
  ort?: string | URL;
  /** Where onnxruntime-web's .wasm files are: with `ort` (the same version), or for a `worker` that bundles onnxruntime-web. */
  wasmPaths?: string | URL | Record<string, string | URL>;
  /** URLs of web-worker.js and web-capture.js (exported as callable-lipsync/web-worker and /web-capture), to run files instead of
   * the built-in code started from blob: URLs, e.g. under a Content-Security-Policy without blob: (then serve them from the page's
   * origin). A web-worker.js run through a bundler also uses the bundler's onnxruntime-web. */
  worker?: string | URL;
  worklet?: string | URL;
  onprogress?: (p: { model: ModelName; bytes: number; total: number }) => void;
  /** Set from the start, so they also see warnings and stream errors inside create() (a failed create() itself rejects). */
  onerror?: (err: Error) => void;
  onwarning?: (err: Error) => void;
  /** Start the stream at once (default true; else the model only loads). */
  start?: boolean;
}
export interface ModelInfo { model: ModelName; ms: number; bytes: number; weights: number; names: string[] | null }
export declare class LipSyncNode {
  /** A real-time AudioContext (for a recording, use LipSync). */
  static create(ctx: AudioContext, options?: LipSyncNodeOptions): Promise<LipSyncNode>;
  readonly ctx: AudioContext;
  /** Connect the speech here. */
  readonly input: GainNode;
  /** The same audio, `delay` seconds later: play this one. */
  readonly output: DelayNode;
  /** Seconds between the audio at `input` and the same audio at `output` (with playback: false, its frame). */
  readonly delay: number;
  readonly model: ModelName; readonly ahead: number; readonly seed: number | null; readonly expressiveness: number; readonly playback: boolean; readonly margin: number; readonly lead: number;
  /** The ARKit blendshape names, in the order of weights(). */
  readonly names: string[] | null;
  readonly running: boolean;
  /** ms: compute time in all, frames: frames made, late: frames not ready when due, restarts: times the stream started over
   * after falling behind (each restart draws a new head motion, seed + n with a fixed seed). */
  readonly stats: { ms: number; frames: number; late: number; restarts: number };
  /** The stream stopped or the worker failed. */
  onerror: ((err: Error) => void) | null;
  /** Something is missing but it runs, e.g. no ARKit weights (default: console.warn). */
  onwarning: ((err: Error) => void) | null;
  onprogress: ((p: { model: ModelName; bytes: number; total: number }) => void) | null;
  load(model: ModelName): Promise<ModelInfo>;
  /** A new stream (head motion and blinks drawn anew, unless a fixed `seed` repeats them; frame() and weights() give null until its first frames; a new `ahead` or `playback` changes the output's delay at once). Resolves to true once running,
   * false if a later start()/stop() replaced it; rejects (the old stream goes on) if the model fails to load. */
  start(options?: Pick<LipSyncNodeOptions, 'model' | 'ahead' | 'seed' | 'expressiveness' | 'playback'>): Promise<boolean>;
  stop(): void;
  set(options: { expressiveness?: number }): void;
  /** The audio clock's time of what is heard now (playback) or just came in. */
  now(): number;
  /** The FLAME frame (118 numbers) to draw now, for what is heard `lead` seconds from now; null before the first; the array is reused. With a `time`: exactly that moment's frame as a new array, or null if it is not there (not computed yet, or already dropped). */
  frame(time?: number): Float32Array | null;
  /** Its 51 ARKit weights, null before the first (or with arkit: false); like frame(). A worker restart after falling behind
   * holds the last face until the new stream's first frame. */
  weights(time?: number): Float32Array | null;
  /** Stop for good: the worker ends, pending load()/start() calls reject. */
  dispose(): void;
}
