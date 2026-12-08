export const CAPTURE_SAMPLE_RATE = 16_000;
export const CAPTURE_CHANNELS = 1;
export const CAPTURE_FRAME_SAMPLES = 512; // 32 ms @ 16 kHz (matches Silero VAD v6)
export const CAPTURE_FRAME_BYTES = CAPTURE_FRAME_SAMPLES * 2; // Int16 = 1024 bytes

/**
 * Re-frames arbitrary stdout byte chunks into exact 1024-byte Int16-aligned PCM16 frames.
 * On flush(), emits remaining even bytes and drops any trailing lone odd byte to avoid Int16 misalignment.
 */
export class FrameChunker {
  private readonly frameBytes: number;
  private pending: Buffer = Buffer.alloc(0);

  constructor(frameBytes = CAPTURE_FRAME_BYTES) {
    if (!Number.isInteger(frameBytes) || frameBytes <= 0 || frameBytes % 2 !== 0) {
      throw new RangeError(`frameBytes must be a positive even integer, got ${String(frameBytes)}`);
    }
    this.frameBytes = frameBytes;
  }

  push(chunk: Uint8Array, onFrame: (frame: Uint8Array) => void): void {
    if (chunk.byteLength === 0) return;
    this.pending = this.pending.byteLength === 0
      ? Buffer.from(chunk)
      : Buffer.concat([this.pending, Buffer.from(chunk)]);

    while (this.pending.byteLength >= this.frameBytes) {
      const frame = Buffer.from(this.pending.subarray(0, this.frameBytes));
      this.pending = this.pending.subarray(this.frameBytes);
      onFrame(frame);
    }
  }

  flush(): Uint8Array | null {
    const evenLength = this.pending.byteLength - (this.pending.byteLength % 2);
    const tail = evenLength > 0 ? Buffer.from(this.pending.subarray(0, evenLength)) : null;
    this.pending = Buffer.alloc(0);
    return tail;
  }

  reset(): void {
    this.pending = Buffer.alloc(0);
  }
}
