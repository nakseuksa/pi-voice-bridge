import type { DuplexMode } from '../config/settings.ts';
import { computePcm16Rms } from '../core/audio-guard.ts';
import { CAPTURE_FRAME_SAMPLES, CAPTURE_SAMPLE_RATE } from './chunker.ts';

export const FRAME_DURATION_MS = (CAPTURE_FRAME_SAMPLES / CAPTURE_SAMPLE_RATE) * 1000; // 32 ms

export interface SegmenterConfig {
  readonly duplex: DuplexMode;
  readonly threshold: number;
  readonly silenceDurationMs: number;
  readonly prefixPaddingMs: number;
  readonly minSpeechMs: number;
  readonly bargeInMinSpeechMs: number;
  readonly echoCooldownMs: number;
  readonly maxUtteranceMs: number;
  readonly minRmsThreshold: number;
}

export interface SegmenterFrameContext {
  readonly isPlaying: boolean;
  readonly echoCooldownUntilMs: number;
  readonly nowMs: number;
}

export type SegmenterEvent =
  | { readonly type: 'speech_started' }
  | { readonly type: 'barge_in_confirmed' }
  | {
      readonly type: 'utterance';
      readonly pcm16: Uint8Array;
      readonly durationMs: number;
      readonly truncatedByMaxDuration: boolean;
    };

export function computeHysteresisThresholds(threshold: number): {
  readonly positive: number;
  readonly negative: number;
} {
  const positive = Math.max(0.2, Math.min(0.95, threshold));
  const negative = Math.max(0.05, Math.min(positive - 0.05, positive - 0.15));
  return { positive, negative };
}

/**
 * Pure utterance segmentation state machine decoupled from WASM VAD inference.
 * Handles hysteresis, prefix padding, half-duplex echo suppression + cooldown,
 * full-duplex confirmed barge-in (preserving prefix + confirmation frames),
 * minSpeechMs blip filtering, and maxUtteranceMs hard splitting.
 */
export class UtteranceSegmenter {
  private readonly config: SegmenterConfig;
  private readonly positiveThreshold: number;
  private readonly negativeThreshold: number;
  private readonly prefixFrameCount: number;

  private readonly prefixRing: Uint8Array[] = [];
  private speechFrames: Uint8Array[] = [];
  private inSpeech = false;
  private confirmedBargeIn = false;
  private speechMs = 0;
  private silenceMs = 0;
  private totalUtteranceMs = 0;
  private bargeInCandidateFrames: Uint8Array[] = [];
  private bargeInCandidateMs = 0;
  private halfDuplexSuppressed = false;

  constructor(config: SegmenterConfig) {
    this.config = config;
    const { positive, negative } = computeHysteresisThresholds(config.threshold);
    this.positiveThreshold = positive;
    this.negativeThreshold = negative;
    this.prefixFrameCount = Math.max(0, Math.round(config.prefixPaddingMs / FRAME_DURATION_MS));
  }

  get thresholds(): { readonly positive: number; readonly negative: number } {
    return { positive: this.positiveThreshold, negative: this.negativeThreshold };
  }

  get isSpeaking(): boolean {
    return this.inSpeech;
  }

  /**
   * Returns true if half-duplex shielding dropped this frame and caller should reset underlying VAD state.
   */
  processFrame(
    frame: Uint8Array,
    probability: number,
    ctx: SegmenterFrameContext,
  ): { readonly events: readonly SegmenterEvent[]; readonly resetVad: boolean } {
    const events: SegmenterEvent[] = [];

    // INV-6: Half-duplex strictly drops all frames during playback and echo cooldown.
    if (
      this.config.duplex === 'half' &&
      (ctx.isPlaying || ctx.nowMs < ctx.echoCooldownUntilMs)
    ) {
      const shouldReset = !this.halfDuplexSuppressed || this.inSpeech || this.prefixRing.length > 0;
      this.halfDuplexSuppressed = true;
      this.resetInternal();
      return { events, resetVad: shouldReset };
    }
    this.halfDuplexSuppressed = false;

    // Full-duplex during active playback: require sustained speech >= bargeInMinSpeechMs + RMS gate
    // before confirming barge-in, while preserving any pre-playback speechFrames + prefix + candidate frames.
    if (this.config.duplex === 'full' && ctx.isPlaying && !this.confirmedBargeIn) {
      const frameRms = computePcm16Rms(frame);
      const isStrongVoice =
        probability >= this.positiveThreshold && frameRms >= this.config.minRmsThreshold;

      if (isStrongVoice) {
        this.bargeInCandidateFrames.push(Buffer.from(frame));
        this.bargeInCandidateMs += FRAME_DURATION_MS;
        if (this.inSpeech) {
          this.silenceMs = 0;
        }

        if (this.bargeInCandidateMs >= this.config.bargeInMinSpeechMs) {
          const alreadyInSpeech = this.inSpeech;
          this.confirmedBargeIn = true;
          this.inSpeech = true;
          if (alreadyInSpeech) {
            this.speechFrames = [...this.speechFrames, ...this.bargeInCandidateFrames];
            this.speechMs += this.bargeInCandidateMs;
          } else {
            this.speechFrames = [...this.prefixRing, ...this.bargeInCandidateFrames];
            this.prefixRing.length = 0;
            this.speechMs = this.bargeInCandidateMs;
          }
          this.totalUtteranceMs = this.speechFrames.length * FRAME_DURATION_MS;
          this.silenceMs = 0;
          this.bargeInCandidateFrames = [];
          this.bargeInCandidateMs = 0;
          events.push({ type: 'barge_in_confirmed' });
          if (!alreadyInSpeech) {
            events.push({ type: 'speech_started' });
          }
        }
      } else if (this.inSpeech) {
        // User was already speaking before playback began; preserve existing speech frames instead of discarding them.
        if (this.bargeInCandidateFrames.length > 0) {
          this.speechFrames.push(...this.bargeInCandidateFrames);
          this.speechMs += this.bargeInCandidateMs;
          this.totalUtteranceMs += this.bargeInCandidateFrames.length * FRAME_DURATION_MS;
          this.bargeInCandidateFrames = [];
          this.bargeInCandidateMs = 0;
        }
        this.speechFrames.push(Buffer.from(frame));
        this.totalUtteranceMs += FRAME_DURATION_MS;
        if (probability >= this.negativeThreshold) {
          this.speechMs += FRAME_DURATION_MS;
          this.silenceMs = 0;
        } else {
          this.silenceMs += FRAME_DURATION_MS;
        }
        if (this.totalUtteranceMs >= this.config.maxUtteranceMs) {
          const emitted = this.finishUtterance(true);
          if (emitted) events.push(emitted);
        } else if (this.silenceMs >= this.config.silenceDurationMs) {
          const emitted = this.finishUtterance(false);
          if (emitted) events.push(emitted);
        }
      } else {
        // Not sustained speech: roll candidate frames back into prefix ring and reset candidate counter
        for (const f of this.bargeInCandidateFrames) {
          this.pushPrefix(f);
        }
        this.bargeInCandidateFrames = [];
        this.bargeInCandidateMs = 0;
        this.pushPrefix(Buffer.from(frame));
      }
      return { events, resetVad: false };
    }

    if (!ctx.isPlaying) {
      this.confirmedBargeIn = false;
      this.bargeInCandidateFrames = [];
      this.bargeInCandidateMs = 0;
    }

    if (!this.inSpeech) {
      if (probability >= this.positiveThreshold) {
        this.inSpeech = true;
        this.speechFrames = [...this.prefixRing, Buffer.from(frame)];
        this.prefixRing.length = 0;
        this.speechMs = FRAME_DURATION_MS;
        this.totalUtteranceMs = this.speechFrames.length * FRAME_DURATION_MS;
        this.silenceMs = 0;
        events.push({ type: 'speech_started' });
      } else {
        this.pushPrefix(Buffer.from(frame));
      }
      return { events, resetVad: false };
    }

    // Currently inside speech
    this.speechFrames.push(Buffer.from(frame));
    this.totalUtteranceMs += FRAME_DURATION_MS;

    if (probability >= this.negativeThreshold) {
      this.speechMs += FRAME_DURATION_MS;
      this.silenceMs = 0;
    } else {
      this.silenceMs += FRAME_DURATION_MS;
    }

    if (this.totalUtteranceMs >= this.config.maxUtteranceMs) {
      const emitted = this.finishUtterance(true);
      if (emitted) events.push(emitted);
      return { events, resetVad: false };
    }

    if (this.silenceMs >= this.config.silenceDurationMs) {
      const emitted = this.finishUtterance(false);
      if (emitted) events.push(emitted);
      return { events, resetVad: false };
    }

    return { events, resetVad: false };
  }

  flush(): SegmenterEvent | null {
    if (!this.inSpeech) {
      this.resetInternal();
      return null;
    }
    return this.finishUtterance(false);
  }

  reset(): void {
    this.halfDuplexSuppressed = false;
    this.resetInternal();
  }

  private pushPrefix(frame: Uint8Array): void {
    if (this.prefixFrameCount === 0) return;
    this.prefixRing.push(frame);
    while (this.prefixRing.length > this.prefixFrameCount) {
      this.prefixRing.shift();
    }
  }

  private finishUtterance(truncatedByMaxDuration: boolean): SegmenterEvent | null {
    const validSpeech = this.speechMs >= this.config.minSpeechMs;
    const frames = this.speechFrames;
    const durationMs = this.totalUtteranceMs;
    this.resetSpeechOnly();

    if (!validSpeech || frames.length === 0) {
      return null;
    }

    return {
      type: 'utterance',
      pcm16: Buffer.concat(frames),
      durationMs,
      truncatedByMaxDuration,
    };
  }

  private resetSpeechOnly(): void {
    this.speechFrames = [];
    this.inSpeech = false;
    this.speechMs = 0;
    this.silenceMs = 0;
    this.totalUtteranceMs = 0;
  }

  private resetInternal(): void {
    this.resetSpeechOnly();
    this.prefixRing.length = 0;
    this.bargeInCandidateFrames = [];
    this.bargeInCandidateMs = 0;
    this.confirmedBargeIn = false;
  }
}
