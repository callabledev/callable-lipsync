// A worker that throws while it starts: LipSyncNode.create() must reject, not hang.
throw new Error('this worker does not start');
