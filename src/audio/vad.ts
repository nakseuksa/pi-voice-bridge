import { CAPTURE_FRAME_SAMPLES } from './chunker.ts';

export interface VadEngine {
  init(): Promise<void>;
  /**
   * Scores a single 512-sample (1024-byte) 16 kHz mono Int16LE PCM frame and returns
   * speech probability in [0, 1].
   */
  scoreFrame(pcm16Frame: Uint8Array): Promise<number>;
  reset(): void;
  dispose(): Promise<void>;
}

export function pcm16ToFloat32(pcm16: Uint8Array): Float32Array {
  const sampleCount = Math.floor(pcm16.byteLength / 2);
  const out = new Float32Array(sampleCount);
  const view = new DataView(pcm16.buffer, pcm16.byteOffset, sampleCount * 2);
  for (let i = 0; i < sampleCount; i += 1) {
    out[i] = view.getInt16(i * 2, true) / 32_768;
  }
  return out;
}

interface FluidVadInstance {
  push(samples: Float32Array): { free(): void }[];
  reset(): void;
  free(): void;
  readonly lastProbability: number;
}

/**
 * Lazy-loaded Silero VAD v6 engine backed by @fluidinference/fluidvad (pure WASM).
 * Never loaded until init() is called (i.e. only when entering VAD mode).
 */
export function createFluidVadEngine(options?: {
  readonly threshold?: number;
  readonly createVadImpl?: (config: {
    readonly threshold: number;
    readonly negativeThreshold: number;
    readonly minSpeechDuration: number;
    readonly minSilenceDuration: number;
    readonly speechPadding: number;
  }) => Promise<FluidVadInstance>;
}): VadEngine {
  let instance: FluidVadInstance | null = null;
  let initPromise: Promise<void> | null = null;
  let disposed = false;

  return {
    async init() {
      if (instance || disposed) return;
      if (initPromise) return initPromise;
      const task = (async () => {
        const threshold = options?.threshold ?? 0.5;
        const negativeThreshold = Math.max(0.05, Math.min(threshold - 0.05, threshold - 0.15));
        const createVad =
          options?.createVadImpl ??
          (async (cfg) => {
            const mod = await import('@fluidinference/fluidvad');
            return mod.createVad(cfg);
          });
        if (disposed) return;
        const created = await createVad({
          threshold,
          negativeThreshold,
          minSpeechDuration: 0,
          minSilenceDuration: 0.1,
          speechPadding: 0,
        });
        if (disposed || instance) {
          created.free();
          return;
        }
        instance = created;
      })();
      initPromise = task.finally(() => {
        if (initPromise === task) initPromise = null;
      });
      return initPromise;
    },
    async scoreFrame(pcm16Frame: Uint8Array): Promise<number> {
      if (disposed || !instance) {
        throw new Error('FluidVadEngine is not initialized.');
      }
      const samples = pcm16ToFloat32(pcm16Frame);
      if (samples.length !== CAPTURE_FRAME_SAMPLES) {
        // Pad or slice to 512 samples for Silero v6
        const aligned = new Float32Array(CAPTURE_FRAME_SAMPLES);
        aligned.set(samples.subarray(0, CAPTURE_FRAME_SAMPLES));
        const events = instance.push(aligned);
        for (const ev of events) ev.free();
        return instance.lastProbability;
      }
      const events = instance.push(samples);
      for (const ev of events) ev.free();
      return instance.lastProbability;
    },
    reset() {
      instance?.reset();
    },
    async dispose() {
      disposed = true;
      if (instance) {
        instance.free();
        instance = null;
      }
    },
  };
}

export function createFakeVadEngine(
  scorer: (frame: Uint8Array, index: number) => number,
): VadEngine & { readonly resetCount: number; readonly disposed: boolean } {
  let initialized = false;
  let disposed = false;
  let resetCount = 0;
  let index = 0;

  return {
    get resetCount() {
      return resetCount;
    },
    get disposed() {
      return disposed;
    },
    async init() {
      initialized = true;
      disposed = false;
    },
    async scoreFrame(frame: Uint8Array) {
      if (!initialized || disposed) throw new Error('FakeVadEngine not initialized.');
      const prob = scorer(frame, index);
      index += 1;
      return prob;
    },
    reset() {
      resetCount += 1;
    },
    async dispose() {
      disposed = true;
      initialized = false;
    },
  };
}

export const DEFAULT_MAX_QUEUED_VAD_FRAMES = 30; // ~960 ms @ 32 ms/frame

/**
 * Strictly serializes VAD frame inference with bounded backpressure.
 * Drops oldest queued frames when queue exceeds maxQueuedFrames to prevent latency snowball.
 */
export class SerialVadQueue {
  private readonly maxQueuedFrames: number;
  private readonly onFrame: (frame: Uint8Array) => Promise<void>;
  private readonly onOverload?: (droppedCount: number) => void;
  private readonly onError?: (err: unknown) => void;
  private readonly queue: Uint8Array[] = [];
  private processing = false;
  private drainPromise: Promise<void> | null = null;
  private closed = false;
  private totalDropped = 0;

  constructor(options: {
    readonly onFrame: (frame: Uint8Array) => Promise<void>;
    readonly maxQueuedFrames?: number;
    readonly onOverload?: (droppedCount: number) => void;
    readonly onError?: (err: unknown) => void;
  }) {
    this.onFrame = options.onFrame;
    this.maxQueuedFrames = options.maxQueuedFrames ?? DEFAULT_MAX_QUEUED_VAD_FRAMES;
    if (options.onOverload) this.onOverload = options.onOverload;
    if (options.onError) this.onError = options.onError;
  }

  get droppedCount(): number {
    return this.totalDropped;
  }

  enqueue(frame: Uint8Array): void {
    if (this.closed) return;
    if (this.queue.length >= this.maxQueuedFrames) {
      this.queue.shift();
      this.totalDropped += 1;
      this.onOverload?.(this.totalDropped);
    }
    this.queue.push(frame);
    if (!this.processing) {
      this.drainPromise = this.drain();
    }
  }

  clear(): void {
    this.queue.length = 0;
  }

  /**
   * Stops accepting frames, discards any queued unprocessed frames (intentional on mute/stop/mode-switch
   * so partial audio is never sent unexpectedly), and waits for the currently executing frame to settle.
   */
  async discardAndClose(): Promise<void> {
    this.closed = true;
    this.queue.length = 0;
    if (this.drainPromise) {
      await this.drainPromise;
    }
  }

  private async drain(): Promise<void> {
    this.processing = true;
    try {
      while (!this.closed && this.queue.length > 0) {
        const next = this.queue.shift();
        if (!next) continue;
        try {
          await this.onFrame(next);
        } catch (err) {
          this.onError?.(err);
        }
      }
    } finally {
      this.processing = false;
      this.drainPromise = null;
    }
  }
}
