import type { LipSyncNode } from './web.js';
export interface DriveOptions {
  /** Route TalkingHead's speech and stream through the node (default true). */
  audio?: boolean;
  /** The head and body turns from the model (default true). */
  head?: boolean;
  /** Blinks and gaze from the model (default true); false leaves them to TalkingHead. */
  eyes?: boolean;
  /** How far the face and head move (default 1). */
  gain?: number;
  /** Each blend shape's own gain on top of `gain`, e.g. { cheekPuff: 0.3 } (rigs differ in how far a shape goes); not the blinks and gaze, which stay as the model has them. */
  shapes?: Record<string, number>;
}
/** Drive a TalkingHead avatar (its ARKit blend shapes, head and body) from the node. Returns a function that gives it back. */
export declare function driveTalkingHead(head: unknown, lip: LipSyncNode, options?: DriveOptions): () => void;
