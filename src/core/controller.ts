import { CAPTURE_SAMPLE_RATE, type AudioMedia } from '../audio/media.ts';
import { UtteranceSegmenter } from '../audio/segmenter.ts';
import { createFluidVadEngine, SerialVadQueue, type VadEngine } from '../audio/vad.ts';
import type { BusyDeliveryMode, InputMode, VoiceSettings } from '../config/settings.ts';
import { computePcm16Rms, filterAsrHallucination } from './audio-guard.ts';
import {
  activateSession,
  beginAsr,
  beginManualRecording,
  beginStopping,
  bumpSpeechEpoch,
  canSpeakForSnapshot,
  failCapture,
  finishAsr,
  initialVoiceState,
  markCaptureReady,
  noteNonVoiceInput,
  noteVoiceDispatch,
  resetInactive,
  setAgentState,
  setEchoCooldown,
  setLastError,
  setSpeechState,
  stopManualRecording,
  switchInputMode,
  toggleMuteState,
  type VoiceState,
} from './state.ts';
import {
  canBypassSummary,
  extractFinalAssistantMessage,
  fallbackCleanMarkdown,
  redactSecrets,
  truncateForSummary,
} from './text.ts';
import { encodeWav } from './wav.ts';
import {
  ProviderError,
  sanitizeErrorMessage,
  type AsrProvider,
  type SummarizerProvider,
  type TtsProvider,
} from '../providers/types.ts';

export interface VoiceHost {
  sendVoiceMessage(
    text: string,
    options: {
      readonly busyDelivery: BusyDeliveryMode;
      readonly mode: InputMode;
      readonly durationMs: number;
    },
  ): void;
  fillEditor(text: string): string | void;
  onStateChange(state: VoiceState): void;
  notify(message: string, level: 'info' | 'warning' | 'error'): void;
  isBusy?(): boolean;
  beep?(): void;
}

export interface VoiceControllerDeps {
  readonly settings: VoiceSettings;
  readonly media: AudioMedia;
  readonly asr: AsrProvider;
  readonly summarizer: SummarizerProvider;
  readonly tts: TtsProvider;
  readonly host: VoiceHost;
  readonly createVadEngine?: (threshold: number) => VadEngine;
  readonly now?: () => number;
}

interface PendingAsrJob {
  readonly seq: number;
  readonly generation: number;
  readonly pcm16: Uint8Array;
  readonly durationMs: number;
  readonly rms: number;
  readonly mode: InputMode;
}

interface CompletedAsrEntry {
  readonly text: string;
  readonly durationMs: number;
  readonly mode: InputMode;
}

const MAX_ASR_CONCURRENCY = 2;
const CONFIRM_VOICE_TTL_MS = 5 * 60_000;
const MAX_PENDING_CONFIRM_TRANSCRIPTS = 10;
const VAD_ERROR_NOTIFY_COOLDOWN_MS = 5_000;
const MAX_CONSECUTIVE_VAD_ERRORS = 5;
const ASR_5XX_RETRY_DELAY_MS = 500;

interface PendingConfirmState {
  readonly transcripts: readonly string[];
  readonly editorText: string;
  readonly updatedAtMs: number;
}

function normalizeConfirmText(text: string): string {
  return text.trim().replace(/\s+/g, ' ').toLowerCase();
}

function computeTextSimilarity(a: string, b: string): number {
  if (a === b) return 1;
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 1;
  // Use Levenshtein similarity for typical utterance lengths; Dice bigrams for very long prompts
  if (maxLen > 600) {
    if (a.length < 2 || b.length < 2) return 0;
    const counts = new Map<string, number>();
    for (let i = 0; i < a.length - 1; i += 1) {
      const bg = a.slice(i, i + 2);
      counts.set(bg, (counts.get(bg) ?? 0) + 1);
    }
    let overlap = 0;
    for (let i = 0; i < b.length - 1; i += 1) {
      const bg = b.slice(i, i + 2);
      const c = counts.get(bg) ?? 0;
      if (c > 0) {
        overlap += 1;
        counts.set(bg, c - 1);
      }
    }
    return (2 * overlap) / (a.length - 1 + (b.length - 1));
  }

  let prev = new Uint16Array(b.length + 1);
  let curr = new Uint16Array(b.length + 1);
  for (let j = 0; j <= b.length; j += 1) prev[j] = j;
  for (let i = 1; i <= a.length; i += 1) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= b.length; j += 1) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j]! + 1, curr[j - 1]! + 1, prev[j - 1]! + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return 1 - prev[b.length]! / maxLen;
}

function matchesPendingConfirm(
  submittedText: string,
  pending: PendingConfirmState,
  nowMs: number,
): boolean {
  if (nowMs - pending.updatedAtMs > CONFIRM_VOICE_TTL_MS) return false;
  const submitted = normalizeConfirmText(submittedText);
  if (submitted.length === 0) return false;

  const editorNorm = normalizeConfirmText(pending.editorText);
  if (submitted === editorNorm) return true;

  for (const rawTranscript of pending.transcripts) {
    const tNorm = normalizeConfirmText(rawTranscript);
    if (!tNorm) continue;
    if (submitted === tNorm) return true;
    // User appended extra text around a non-trivial voice transcript
    if (
      submitted.includes(tNorm) &&
      (tNorm.length >= 6 || tNorm.length / submitted.length >= 0.35)
    ) {
      return true;
    }
    if (computeTextSimilarity(submitted, tNorm) >= 0.5) {
      return true;
    }
  }

  // User trimmed part of the combined editor text or fixed minor ASR typos
  if (
    editorNorm.includes(submitted) &&
    submitted.length >= 2 &&
    submitted.length / editorNorm.length >= 0.5
  ) {
    return true;
  }
  return computeTextSimilarity(submitted, editorNorm) >= 0.5;
}

function abortableDelay(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export class VoiceController {
  private readonly settings: VoiceSettings;
  private readonly media: AudioMedia;
  private readonly asr: AsrProvider;
  private readonly summarizer: SummarizerProvider;
  private readonly tts: TtsProvider;
  private readonly host: VoiceHost;
  private readonly createVadEngineFn: (threshold: number) => VadEngine;
  private readonly now: () => number;

  private current: VoiceState;
  private unsubCapture: (() => void) | null = null;
  private unsubMediaError: (() => void) | null = null;

  // Manual recording buffers & timers
  private manualFrames: Uint8Array[] = [];
  private manualMaxTimer: ReturnType<typeof setTimeout> | null = null;
  private manualCountdownTimer: ReturnType<typeof setInterval> | null = null;

  // VAD runtime (lazy, single-flight + generation guarded)
  private vadEngine: VadEngine | null = null;
  private vadPendingEngine: VadEngine | null = null;
  private vadEngineInitPromise: Promise<VadEngine> | null = null;
  private vadStartSeq = 0;
  private vadQueue: SerialVadQueue | null = null;
  private segmenter: UtteranceSegmenter | null = null;
  private consecutiveVadErrors = 0;

  // Ordered ASR queue (INV-5)
  private nextUtteranceSeq = 0;
  private nextEmitSeq = 1;
  private asrGeneration = 0;
  private activeAsrCount = 0;
  private readonly pendingAsrQueue: PendingAsrJob[] = [];
  private readonly completedAsr = new Map<number, CompletedAsrEntry | null>();
  private readonly asrAbortControllers = new Set<AbortController>();

  // VAD coalescing window
  private coalesceTexts: string[] = [];
  private coalesceDurationMs = 0;
  private coalesceFirstAddedAtMs: number | null = null;
  private coalesceTimer: ReturnType<typeof setTimeout> | null = null;

  // Pending editor-confirmed voice transcript tracking (H-3)
  private pendingConfirm: PendingConfirmState | null = null;

  // Active speech pipeline cancellation (INV-2)
  private speechAbort: AbortController | null = null;
  private activeSpeechPromise: Promise<void> | null = null;

  // Lifecycle stop serialization & idle waiters (L-1, L-16)
  private stopPromise: Promise<void> | null = null;
  private idleWaiters: (() => void)[] = [];

  constructor(deps: VoiceControllerDeps) {
    this.settings = deps.settings;
    this.media = deps.media;
    this.asr = deps.asr;
    this.summarizer = deps.summarizer;
    this.tts = deps.tts;
    this.host = deps.host;
    this.createVadEngineFn =
      deps.createVadEngine ?? ((threshold) => createFluidVadEngine({ threshold }));
    this.now = deps.now ?? (() => Date.now());
    this.current = initialVoiceState(deps.settings.inputMode);
  }

  get state(): VoiceState {
    return this.current;
  }

  async start(modeOverride?: InputMode): Promise<void> {
    if (this.stopPromise) {
      await this.stopPromise;
    }
    if (this.current.lifecycle === 'active') return;
    const mode = modeOverride ?? this.settings.inputMode;

    this.attachMediaListeners();
    this.replace(activateSession(this.current, mode));

    if (mode === 'vad') {
      await this.startVadPipeline();
    }
  }

  async stop(): Promise<void> {
    if (this.stopPromise) {
      return this.stopPromise;
    }
    if (this.current.lifecycle === 'inactive') return;

    const task = (async () => {
      this.replace(beginStopping(this.current));

      this.clearManualTimers();
      this.clearCoalesceTimer(true);
      this.pendingConfirm = null;
      this.abortSpeechInternal();
      this.abortAllAsr();
      this.manualFrames = [];

      await this.teardownVadPipeline();
      await this.media.stopCapture().catch(() => null);
      this.detachMediaListeners();

      this.replace(resetInactive(this.current));
      this.resolveIdleWaitersIfIdle();
    })();

    const wrapped = task.finally(() => {
      if (this.stopPromise === wrapped) this.stopPromise = null;
    });
    this.stopPromise = wrapped;
    return wrapped;
  }

  async toggleTalk(): Promise<void> {
    if (this.current.lifecycle === 'inactive') {
      await this.start('manual');
    }
    if (this.current.lifecycle !== 'active') return;

    if (this.current.mode !== 'manual') {
      await this.toggleMute();
      return;
    }

    if (this.current.capture === 'starting' || this.current.capture === 'recording') {
      await this.stopManualAndTranscribe();
    } else {
      await this.startManualRecording();
    }
  }

  async startManualRecording(): Promise<void> {
    if (this.current.lifecycle === 'inactive') {
      await this.start('manual');
    }
    if (this.current.lifecycle === 'active' && this.current.mode === 'manual' && this.current.capture === 'muted') {
      this.safeNotify('Microphone is muted; run /voice mute to unmute.', 'info');
      return;
    }
    const next = beginManualRecording(this.current);
    if (!next) return;

    // INV-2: Immediately cancel any active summary/TTS/playback before opening mic
    this.abortSpeechInternal();
    this.manualFrames = [];
    this.replace(next);

    try {
      await this.media.startCapture();
      if (this.current.lifecycle !== 'active' || this.current.capture !== 'starting') {
        await this.media.stopCapture().catch(() => null);
        return;
      }
      this.replace(markCaptureReady(this.current, this.now()));
      if (this.settings.audio.beepOnReady) {
        this.safeBeep();
      }
      this.armManualMaxTimers();
    } catch (err) {
      const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      this.replace(setLastError(stopManualRecording(this.current), msg));
      this.safeNotify(`Microphone start failed: ${msg}`, 'error');
    }
  }

  async stopManualAndTranscribe(): Promise<void> {
    if (
      this.current.lifecycle !== 'active' ||
      this.current.mode !== 'manual' ||
      (this.current.capture !== 'starting' && this.current.capture !== 'recording')
    ) {
      return;
    }

    this.clearManualTimers();
    this.replace(stopManualRecording(this.current));

    const tail = await this.media.stopCapture().catch(() => null);
    if (tail && tail.byteLength > 0) {
      this.manualFrames.push(tail);
    }

    const pcm16 = Buffer.concat(this.manualFrames);
    this.manualFrames = [];

    const durationMs = Math.round((pcm16.byteLength / 2 / CAPTURE_SAMPLE_RATE) * 1000);
    if (durationMs < this.settings.manual.minRecordingMs) {
      this.safeNotify(
        `Recording too short (${String(durationMs)}ms < ${String(this.settings.manual.minRecordingMs)}ms); discarded.`,
        'info',
      );
      return;
    }

    const rms = computePcm16Rms(pcm16);
    if (rms < this.settings.asr.minRmsThreshold) {
      this.safeNotify(
        `Recording too quiet (RMS=${rms.toFixed(4)} < ${String(this.settings.asr.minRmsThreshold)}); check microphone volume.`,
        'warning',
      );
      return;
    }

    this.enqueueAsrJob(pcm16, durationMs, rms, 'manual');
  }

  async cancelRecording(): Promise<boolean> {
    if (
      this.current.lifecycle !== 'active' ||
      this.current.mode !== 'manual' ||
      (this.current.capture !== 'starting' && this.current.capture !== 'recording')
    ) {
      return false;
    }

    this.clearManualTimers();
    this.manualFrames = [];
    this.replace(stopManualRecording(this.current));
    await this.media.stopCapture().catch(() => null);
    this.safeNotify('Voice recording cancelled.', 'info');
    return true;
  }

  async toggleMute(): Promise<void> {
    if (this.current.lifecycle !== 'active') return;
    const shouldResumeCapture =
      this.current.capture === 'muted' ||
      (this.current.mode === 'vad' && this.current.capture === 'off');
    const next = toggleMuteState(this.current);
    this.replace(next);

    if (!shouldResumeCapture) {
      this.vadStartSeq += 1;
      this.clearManualTimers();
      this.clearCoalesceTimer(true);
      this.manualFrames = [];
      this.abortSpeechInternal();
      const prevQueue = this.vadQueue;
      this.vadQueue = null;
      this.segmenter?.reset();
      if (prevQueue) {
        await prevQueue.discardAndClose();
      }
      await this.media.stopCapture().catch(() => null);
      return;
    }

    if (this.current.mode === 'vad') {
      await this.startVadPipeline();
    }
  }

  async switchMode(nextMode?: InputMode): Promise<void> {
    const target: InputMode = nextMode ?? (this.current.mode === 'manual' ? 'vad' : 'manual');
    if (this.current.lifecycle !== 'active') {
      this.replace(switchInputMode(this.current, target));
      return;
    }
    if (this.current.mode === target) return;

    this.clearManualTimers();
    this.clearCoalesceTimer(true);
    this.manualFrames = [];
    this.abortSpeechInternal();
    await this.teardownVadPipeline();
    await this.media.stopCapture().catch(() => null);

    this.replace(switchInputMode(this.current, target));
    if (target === 'vad') {
      await this.startVadPipeline();
    }
  }

  /**
   * Called on Pi `input` event when `event.source === 'interactive'`.
   * Recognizes editor-confirmed voice transcripts (confirm mode / busyDelivery=editor) so replies
   * are still spoken, while enforcing INV-1 & INV-2 for unrelated manual typing.
   */
  onInteractiveInput(text?: string): boolean {
    if (this.current.lifecycle !== 'active') return false;
    if (text !== undefined && this.pendingConfirm && matchesPendingConfirm(text, this.pendingConfirm, this.now())) {
      this.pendingConfirm = null;
      // INV-2: Submitting a confirmed voice turn interrupts any stale in-flight playback
      this.abortSpeechInternal();
      this.replace(bumpSpeechEpoch(noteVoiceDispatch(this.current, text.trim())));
      return true;
    }
    this.pendingConfirm = null;
    this.onNonVoiceInput();
    return false;
  }

  /**
   * Called on Pi `input` event when `event.source !== 'extension'` (non-voice typing or RPC).
   * Enforces INV-1 & INV-2.
   */
  onNonVoiceInput(): void {
    if (this.current.lifecycle !== 'active') return;
    this.pendingConfirm = null;
    this.abortSpeechInternal();
    this.replace(noteNonVoiceInput(this.current));
  }

  onAgentStart(): void {
    this.replace(setAgentState(this.current, 'running'));
  }

  /**
   * Called on Pi `agent_settled` with the accumulated assistant messages of the settled cycle.
   */
  async onAgentSettled(
    messages: readonly unknown[],
    aborted: boolean,
  ): Promise<void> {
    this.replace(setAgentState(this.current, 'idle'));

    if (aborted || this.current.lifecycle !== 'active') return;

    const genSnapshot = this.current.inputGeneration;
    const epochSnapshot = this.current.speechEpoch;
    if (!canSpeakForSnapshot(this.current, genSnapshot, epochSnapshot)) return;

    const extracted = extractFinalAssistantMessage(messages);
    if (extracted.kind === 'failed') {
      this.replace(setLastError(this.current, `turn ${extracted.stopReason}`));
      return;
    }
    if (extracted.kind === 'skip') return;

    const task = this.runSpeechPipeline(
      extracted.text,
      extracted.truncated,
      genSnapshot,
      epochSnapshot,
    );
    this.activeSpeechPromise = task;
    try {
      await task;
    } finally {
      if (this.activeSpeechPromise === task) this.activeSpeechPromise = null;
      this.resolveIdleWaitersIfIdle();
    }
  }

  async waitForIdleForTest(): Promise<void> {
    while (this.activeAsrCount > 0 || this.pendingAsrQueue.length > 0 || this.activeSpeechPromise) {
      if (this.activeSpeechPromise) {
        await this.activeSpeechPromise.catch(() => {});
      } else {
        await new Promise<void>((resolve) => {
          this.idleWaiters.push(resolve);
        });
      }
    }
  }

  private resolveIdleWaitersIfIdle(): void {
    if (this.activeAsrCount > 0 || this.pendingAsrQueue.length > 0 || this.activeSpeechPromise) {
      return;
    }
    if (this.idleWaiters.length === 0) return;
    const waiters = this.idleWaiters;
    this.idleWaiters = [];
    for (const resolve of waiters) resolve();
  }

  private async runSpeechPipeline(
    rawText: string,
    truncated: boolean,
    genSnapshot: number,
    epochSnapshot: number,
  ): Promise<void> {
    // Ensure any previous in-flight speech is aborted before starting a new pipeline
    this.abortSpeechInternal();
    const controller = new AbortController();
    this.speechAbort = controller;

    try {
      const preparedText = this.settings.privacy.redactSecretsBeforeSummary
        ? redactSecrets(rawText)
        : rawText;

      // Fast-path short plain prose directly to TTS
      const bypass = canBypassSummary(preparedText, {
        bypassMaxChars: this.settings.summarizer.bypassMaxChars,
        truncated,
      });

      let spokenText: string;
      if (bypass.bypass && bypass.spokenText) {
        spokenText = bypass.spokenText;
      } else {
        this.replace(setSpeechState(this.current, 'summarizing'));
        const summaryInput = truncateForSummary(preparedText);
        try {
          const summarized = await this.summarizer.summarize({
            text: summaryInput,
            styleInstructions: this.settings.voiceInstructions,
            maxTokens: this.settings.summarizer.maxTokens,
            truncatedNotice: truncated,
            signal: controller.signal,
          });
          spokenText =
            summarized.trim() ||
            fallbackCleanMarkdown(preparedText, this.settings.summarizer.fallbackMaxChars);
        } catch {
          if (controller.signal.aborted || !canSpeakForSnapshot(this.current, genSnapshot, epochSnapshot)) {
            return;
          }
          spokenText = fallbackCleanMarkdown(
            preparedText,
            this.settings.summarizer.fallbackMaxChars,
          );
        }
      }

      if (controller.signal.aborted || !canSpeakForSnapshot(this.current, genSnapshot, epochSnapshot)) {
        return;
      }

      this.replace(setSpeechState(this.current, 'synthesizing', spokenText));
      const audioStream = await this.tts.synthesize({
        text: spokenText,
        voice: this.settings.tts.voice,
        format: this.settings.tts.format,
        speed: this.settings.tts.speed,
        signal: controller.signal,
      });

      if (controller.signal.aborted || !canSpeakForSnapshot(this.current, genSnapshot, epochSnapshot)) {
        if (!controller.signal.aborted) {
          controller.abort();
        }
        try {
          const iter = audioStream.chunks[Symbol.asyncIterator]();
          if (typeof iter.return === 'function') {
            void iter.return().catch(() => {});
          }
        } catch {
          /* ignore */
        }
        return;
      }

      this.replace(setSpeechState(this.current, 'playing', spokenText));
      await this.media.playStream(audioStream, controller.signal);

      if (
        !controller.signal.aborted &&
        this.speechAbort === controller &&
        this.current.speechEpoch === epochSnapshot &&
        this.current.lifecycle === 'active'
      ) {
        const cooldownUntil = this.now() + this.settings.vad.echoCooldownMs;
        this.replace(setEchoCooldown(setSpeechState(this.current, 'idle'), cooldownUntil));
      }
    } catch (err) {
      if (controller.signal.aborted || this.current.speechEpoch !== epochSnapshot) {
        return;
      }
      const message =
        err instanceof ProviderError
          ? err.message
          : sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      this.replace(setLastError(setSpeechState(this.current, 'idle'), 'tts failed'));
      this.safeNotify(`Voice playback skipped: ${message}`, 'warning');
    } finally {
      if (this.speechAbort === controller) {
        this.speechAbort = null;
      }
    }
  }

  private abortSpeechInternal(): void {
    if (this.speechAbort) {
      this.speechAbort.abort();
      this.speechAbort = null;
    }
    this.media.clearPlayback();
  }

  private async startVadPipeline(): Promise<void> {
    const seq = ++this.vadStartSeq;
    let localQueue: SerialVadQueue | null = null;
    let localSegmenter: UtteranceSegmenter | null = null;

    try {
      // Close any previous queue before re-creating the VAD pipeline (L-3)
      const prevQueue = this.vadQueue;
      this.vadQueue = null;
      this.segmenter?.reset();
      this.segmenter = null;
      if (prevQueue) {
        await prevQueue.discardAndClose();
        if (seq !== this.vadStartSeq) return;
      }

      if (!this.vadEngine) {
        if (!this.vadEngineInitPromise) {
          const created = this.createVadEngineFn(this.settings.vad.threshold);
          this.vadPendingEngine = created;
          const p = created.init().then(
            async () => {
              const stillPending = this.vadPendingEngine === created;
              if (stillPending) this.vadPendingEngine = null;
              if (
                stillPending &&
                this.current.lifecycle === 'active' &&
                this.current.mode === 'vad' &&
                !this.vadEngine
              ) {
                this.vadEngine = created;
              } else if (this.vadEngine !== created) {
                await created.dispose().catch(() => {});
              }
              return created;
            },
            async (err) => {
              if (this.vadPendingEngine === created) this.vadPendingEngine = null;
              await created.dispose().catch(() => {});
              throw err;
            },
          );
          const wrapped = p.finally(() => {
            if (this.vadEngineInitPromise === wrapped) {
              this.vadEngineInitPromise = null;
            }
          });
          this.vadEngineInitPromise = wrapped;
        }
        await this.vadEngineInitPromise;
        if (seq !== this.vadStartSeq) return;
      }

      if (
        !this.vadEngine ||
        this.current.lifecycle !== 'active' ||
        this.current.mode !== 'vad' ||
        this.current.capture !== 'starting'
      ) {
        if (this.current.lifecycle !== 'active' || this.current.mode !== 'vad') {
          await this.teardownVadPipeline();
        }
        return;
      }

      localSegmenter = new UtteranceSegmenter({
        duplex: this.settings.vad.duplex,
        threshold: this.settings.vad.threshold,
        silenceDurationMs: this.settings.vad.silenceDurationMs,
        prefixPaddingMs: this.settings.vad.prefixPaddingMs,
        minSpeechMs: this.settings.vad.minSpeechMs,
        bargeInMinSpeechMs: this.settings.vad.bargeInMinSpeechMs,
        echoCooldownMs: this.settings.vad.echoCooldownMs,
        maxUtteranceMs: this.settings.vad.maxUtteranceMs,
        minRmsThreshold: this.settings.asr.minRmsThreshold,
      });
      this.segmenter = localSegmenter;
      this.consecutiveVadErrors = 0;

      let overloadWarned = false;
      let lastErrorNotifiedAtMs = -Infinity;
      localQueue = new SerialVadQueue({
        onFrame: async (frame) => {
          await this.handleVadFrame(frame);
        },
        onOverload: () => {
          if (!overloadWarned) {
            overloadWarned = true;
            this.safeNotify('VAD frame queue overloaded; dropping oldest frames to keep latency low.', 'warning');
          }
        },
        onError: (err) => {
          if (seq !== this.vadStartSeq || this.vadQueue !== localQueue) return;
          this.consecutiveVadErrors += 1;
          const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
          const nowMs = this.now();
          if (this.consecutiveVadErrors >= MAX_CONSECUTIVE_VAD_ERRORS) {
            this.vadStartSeq += 1;
            this.replace(failCapture(this.current, 'vad error'));
            this.safeNotify(`VAD stopped after repeated errors: ${msg}. Use /voice mute to retry.`, 'error');
            void this.media.stopCapture().catch(() => null);
            void this.teardownVadPipeline();
            return;
          }
          if (nowMs - lastErrorNotifiedAtMs >= VAD_ERROR_NOTIFY_COOLDOWN_MS) {
            lastErrorNotifiedAtMs = nowMs;
            this.replace(setLastError(this.current, 'vad error'));
            this.safeNotify(`VAD error: ${msg}`, 'warning');
          }
        },
      });
      this.vadQueue = localQueue;

      await this.media.startCapture();
      if (seq !== this.vadStartSeq) {
        // Stop orphaned late-resolving capture unless a newer VAD start/listening state owns capture now.
        const stillWantsVadCapture =
          this.current.lifecycle === 'active' &&
          this.current.mode === 'vad' &&
          (this.current.capture === 'starting' || this.current.capture === 'listening');
        if (!stillWantsVadCapture) {
          await this.media.stopCapture().catch(() => null);
        }
        if (this.vadQueue === localQueue) {
          this.vadQueue = null;
          await localQueue.discardAndClose();
        }
        return;
      }
      if (
        this.current.lifecycle !== 'active' ||
        this.current.mode !== 'vad' ||
        this.current.capture !== 'starting'
      ) {
        await this.media.stopCapture().catch(() => null);
        if (this.vadQueue === localQueue) {
          this.vadQueue = null;
          await localQueue.discardAndClose();
        }
        if (this.segmenter === localSegmenter) {
          localSegmenter.reset();
          this.segmenter = null;
        }
        if (this.current.lifecycle !== 'active' || this.current.mode !== 'vad') {
          await this.teardownVadPipeline();
        }
        return;
      }
      this.replace(markCaptureReady(this.current, this.now()));
    } catch (err) {
      if (seq !== this.vadStartSeq) return;
      const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      this.replace(failCapture(this.current, msg));
      this.safeNotify(`Failed to start VAD listening: ${msg}`, 'error');
      await this.media.stopCapture().catch(() => null);
      if (this.vadQueue === localQueue && localQueue) {
        this.vadQueue = null;
        await localQueue.discardAndClose();
      }
      if (this.segmenter === localSegmenter && localSegmenter) {
        localSegmenter.reset();
        this.segmenter = null;
      }
    }
  }

  private async teardownVadPipeline(): Promise<void> {
    this.vadStartSeq += 1;
    const queue = this.vadQueue;
    this.vadQueue = null;
    if (queue) {
      await queue.discardAndClose();
    }
    this.segmenter?.reset();
    this.segmenter = null;
    const pendingEngine = this.vadPendingEngine;
    this.vadPendingEngine = null;
    this.vadEngineInitPromise = null;
    const engine = this.vadEngine;
    this.vadEngine = null;
    if (pendingEngine && pendingEngine !== engine) {
      await pendingEngine.dispose().catch(() => {});
    }
    if (engine) {
      await engine.dispose().catch(() => {});
    }
  }

  private async handleVadFrame(frame: Uint8Array): Promise<void> {
    if (
      !this.vadEngine ||
      !this.segmenter ||
      this.current.lifecycle !== 'active' ||
      this.current.mode !== 'vad' ||
      this.current.capture !== 'listening'
    ) {
      return;
    }

    const isPlaying = this.current.speech === 'playing';
    const nowMs = this.now();

    // INV-6: Fast-skip inference during half-duplex shielding & echo cooldown
    if (
      this.settings.vad.duplex === 'half' &&
      (isPlaying || nowMs < this.current.echoCooldownUntilMs)
    ) {
      const { resetVad } = this.segmenter.processFrame(frame, 0, {
        isPlaying,
        echoCooldownUntilMs: this.current.echoCooldownUntilMs,
        nowMs,
      });
      if (resetVad) this.vadEngine.reset();
      this.maybeArmCoalesce();
      return;
    }

    const probability = await this.vadEngine.scoreFrame(frame);
    this.consecutiveVadErrors = 0;
    if (
      !this.vadEngine ||
      !this.segmenter ||
      this.current.lifecycle !== 'active' ||
      this.current.mode !== 'vad' ||
      this.current.capture !== 'listening'
    ) {
      return;
    }

    const { events, resetVad } = this.segmenter.processFrame(frame, probability, {
      isPlaying,
      echoCooldownUntilMs: this.current.echoCooldownUntilMs,
      nowMs,
    });
    if (resetVad) this.vadEngine.reset();

    for (const ev of events) {
      if (ev.type === 'speech_started') {
        // User resumed speaking within coalesce window -> pause timer so utterances merge
        this.clearCoalesceTimer(false);
      } else if (ev.type === 'barge_in_confirmed') {
        this.abortSpeechInternal();
        this.replace(bumpSpeechEpoch(this.current));
      } else if (ev.type === 'utterance') {
        const rms = computePcm16Rms(ev.pcm16);
        if (rms < this.settings.asr.minRmsThreshold) continue;
        this.enqueueAsrJob(ev.pcm16, ev.durationMs, rms, 'vad');
      }
    }

    // Re-arm coalesce timer if a short blip or low-RMS utterance ended without enqueueing ASR
    this.maybeArmCoalesce();
  }

  private enqueueAsrJob(
    pcm16: Uint8Array,
    durationMs: number,
    rms: number,
    mode: InputMode,
  ): void {
    const seq = ++this.nextUtteranceSeq;
    const generation = this.asrGeneration;
    this.pendingAsrQueue.push({ seq, generation, pcm16, durationMs, rms, mode });
    this.replace(beginAsr(this.current));
    this.pumpAsrQueue();
  }

  private pumpAsrQueue(): void {
    while (this.activeAsrCount < MAX_ASR_CONCURRENCY && this.pendingAsrQueue.length > 0) {
      const job = this.pendingAsrQueue.shift();
      if (!job) break;
      this.activeAsrCount += 1;
      void this.executeAsrJob(job);
    }
  }

  private async executeAsrJob(job: PendingAsrJob): Promise<void> {
    const abort = new AbortController();
    this.asrAbortControllers.add(abort);

    try {
      const wav = encodeWav(job.pcm16, CAPTURE_SAMPLE_RATE, 1);
      const asrReq = {
        wav,
        durationMs: job.durationMs,
        language: this.settings.asr.language,
        signal: abort.signal,
      };
      let result: Awaited<ReturnType<AsrProvider['transcribe']>>;
      try {
        result = await this.asr.transcribe(asrReq);
      } catch (firstErr) {
        const retryable5xx =
          firstErr instanceof ProviderError &&
          firstErr.status !== undefined &&
          firstErr.status >= 500 &&
          firstErr.status < 600;
        if (
          !retryable5xx ||
          abort.signal.aborted ||
          job.generation !== this.asrGeneration ||
          this.current.lifecycle !== 'active'
        ) {
          throw firstErr;
        }
        const waited = await abortableDelay(ASR_5XX_RETRY_DELAY_MS, abort.signal);
        if (!waited || job.generation !== this.asrGeneration || this.current.lifecycle !== 'active') {
          throw firstErr;
        }
        result = await this.asr.transcribe(asrReq);
      }

      if (job.generation !== this.asrGeneration) {
        return;
      }

      if (abort.signal.aborted || this.current.lifecycle !== 'active') {
        this.completedAsr.set(job.seq, null);
        return;
      }

      const checked = filterAsrHallucination({
        text: result.text,
        ...(result.noSpeechProb !== undefined ? { noSpeechProb: result.noSpeechProb } : {}),
        durationMs: job.durationMs,
        rms: job.rms,
        hallucinationFilter: this.settings.asr.hallucinationFilter,
      });

      if (!checked.accepted && job.mode === 'manual') {
        this.safeNotify(
          `No speakable transcript (${checked.reason ?? 'empty'}).`,
          'info',
        );
      }

      this.completedAsr.set(
        job.seq,
        checked.accepted ? { text: checked.text, durationMs: job.durationMs, mode: job.mode } : null,
      );
    } catch (err) {
      if (job.generation === this.asrGeneration) {
        this.completedAsr.set(job.seq, null);
        if (!abort.signal.aborted && this.current.lifecycle === 'active') {
          const msg =
            err instanceof ProviderError
              ? err.message
              : sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
          this.replace(setLastError(this.current, 'asr failed'));
          this.safeNotify(`Voice transcription failed: ${msg}`, 'warning');
        }
      }
    } finally {
      this.asrAbortControllers.delete(abort);
      this.activeAsrCount = Math.max(0, this.activeAsrCount - 1);
      if (job.generation === this.asrGeneration) {
        if (this.current.lifecycle === 'active') {
          this.replace(finishAsr(this.current));
        } else {
          this.current = finishAsr(this.current);
        }
        try {
          this.drainOrderedAsr();
        } catch {
          /* isolate host errors so queue pumping continues */
        }
      }
      this.pumpAsrQueue();
      this.resolveIdleWaitersIfIdle();
    }
  }

  private drainOrderedAsr(): void {
    while (this.completedAsr.has(this.nextEmitSeq)) {
      const entry = this.completedAsr.get(this.nextEmitSeq);
      this.completedAsr.delete(this.nextEmitSeq);
      this.nextEmitSeq += 1;

      if (!entry || !entry.text || this.current.lifecycle !== 'active') continue;

      if (entry.mode === 'vad' && this.settings.vad.coalesceWindowMs > 0) {
        if (this.coalesceTexts.length === 0) {
          this.coalesceFirstAddedAtMs = this.now();
        }
        this.coalesceTexts.push(entry.text);
        this.coalesceDurationMs += entry.durationMs;

        if (this.coalesceDurationMs >= this.settings.vad.maxUtteranceMs) {
          this.flushCoalescedVad();
        } else {
          this.maybeArmCoalesce();
        }
      } else {
        this.dispatchTranscript(entry.text, entry.mode, entry.durationMs);
      }
    }

    // Even if the last drained ASR entry was empty/filtered/failed, re-arm coalesce for buffered text.
    this.maybeArmCoalesce();
  }

  private maybeArmCoalesce(): void {
    if (this.coalesceTexts.length === 0 || this.current.lifecycle !== 'active') return;
    if (this.settings.vad.coalesceWindowMs <= 0) {
      this.flushCoalescedVad();
      return;
    }
    if (this.segmenter?.isSpeaking || this.current.asrInFlight > 0) return;

    const maxWaitMs = this.settings.vad.coalesceWindowMs * 4;
    if (
      this.coalesceFirstAddedAtMs !== null &&
      this.now() - this.coalesceFirstAddedAtMs >= maxWaitMs
    ) {
      this.flushCoalescedVad();
      return;
    }

    if (!this.coalesceTimer) {
      this.armCoalesceTimer();
    }
  }

  private armCoalesceTimer(): void {
    this.clearCoalesceTimer(false);
    this.coalesceTimer = setTimeout(() => {
      this.coalesceTimer = null;
      if (this.coalesceTexts.length === 0 || this.current.lifecycle !== 'active') {
        return;
      }
      if (this.segmenter?.isSpeaking || this.current.asrInFlight > 0) {
        // Still speaking or transcribing next chunk; re-arm as a safety net so text is never stranded
        this.armCoalesceTimer();
        return;
      }
      try {
        this.flushCoalescedVad();
      } catch {
        /* isolate host dispatch errors inside timer callback */
      }
    }, this.settings.vad.coalesceWindowMs);
  }

  private flushCoalescedVad(): void {
    this.clearCoalesceTimer(false);
    if (this.coalesceTexts.length === 0) return;
    const merged = this.coalesceTexts.join(' ').trim();
    const durationMs = this.coalesceDurationMs;
    this.coalesceTexts = [];
    this.coalesceDurationMs = 0;
    this.coalesceFirstAddedAtMs = null;
    if (merged && this.current.lifecycle === 'active') {
      this.dispatchTranscript(merged, 'vad', durationMs);
    }
  }

  private clearCoalesceTimer(dropPending: boolean): void {
    if (this.coalesceTimer) {
      clearTimeout(this.coalesceTimer);
      this.coalesceTimer = null;
    }
    if (dropPending) {
      this.coalesceTexts = [];
      this.coalesceDurationMs = 0;
      this.coalesceFirstAddedAtMs = null;
    }
  }

  private dispatchTranscript(text: string, mode: InputMode, durationMs: number): void {
    const modeDispatch = mode === 'manual' ? this.settings.dispatchMode.manual : this.settings.dispatchMode.vad;
    let hostBusy = this.current.agent === 'running';
    if (this.host.isBusy) {
      try {
        hostBusy = this.host.isBusy();
      } catch {
        hostBusy = this.current.agent === 'running';
      }
    }
    const busyEditor = hostBusy && this.settings.busyDelivery === 'editor';

    if (modeDispatch === 'confirm' || busyEditor) {
      let editorText = this.pendingConfirm ? `${this.pendingConfirm.editorText}\n${text}` : text;
      try {
        const returned = this.host.fillEditor(text);
        if (typeof returned === 'string' && returned.trim().length > 0) {
          editorText = returned;
        }
      } catch {
        /* isolate host errors */
      }
      const prevTranscripts = this.pendingConfirm?.transcripts ?? [];
      this.pendingConfirm = {
        transcripts: [...prevTranscripts, text].slice(-MAX_PENDING_CONFIRM_TRANSCRIPTS),
        editorText,
        updatedAtMs: this.now(),
      };
      return;
    }

    // INV-1: Bind inputGeneration only on actual voice dispatch to Pi
    this.pendingConfirm = null;
    this.replace(noteVoiceDispatch(this.current, text));
    try {
      this.host.sendVoiceMessage(text, {
        busyDelivery: this.settings.busyDelivery,
        mode,
        durationMs,
      });
    } catch {
      /* isolate host errors */
    }
  }

  private attachMediaListeners(): void {
    this.detachMediaListeners();
    this.unsubCapture = this.media.onCaptureFrame((frame) => {
      if (this.current.lifecycle !== 'active') return;
      if (this.current.mode === 'manual') {
        if (this.current.capture === 'starting' || this.current.capture === 'recording') {
          this.manualFrames.push(Buffer.from(frame));
        }
        return;
      }
      if (this.current.mode === 'vad' && this.current.capture === 'listening') {
        this.vadQueue?.enqueue(frame);
      }
    });
    this.unsubMediaError = this.media.onError((message) => {
      if (this.current.lifecycle !== 'active') return;
      this.clearManualTimers();
      this.manualFrames = [];
      if (this.current.mode === 'vad') {
        this.vadStartSeq += 1;
        const prevQueue = this.vadQueue;
        this.vadQueue = null;
        this.segmenter?.reset();
        if (prevQueue) {
          void prevQueue.discardAndClose();
        }
      }
      if (
        this.current.capture === 'starting' ||
        this.current.capture === 'recording' ||
        this.current.capture === 'listening'
      ) {
        this.replace(failCapture(this.current, 'audio error'));
      } else {
        this.replace(setLastError(this.current, 'audio error'));
      }
      this.safeNotify(message, 'error');
    });
  }

  private detachMediaListeners(): void {
    this.unsubCapture?.();
    this.unsubMediaError?.();
    this.unsubCapture = null;
    this.unsubMediaError = null;
  }

  private armManualMaxTimers(): void {
    this.clearManualTimers();
    const maxMs = this.settings.manual.maxRecordingMs;
    this.manualMaxTimer = setTimeout(() => {
      this.safeNotify('Max recording duration reached; stopping and transcribing.', 'info');
      void this.stopManualAndTranscribe();
    }, maxMs);
    this.manualCountdownTimer = setInterval(() => {
      if (this.current.capture !== 'recording' || this.current.recordingStartedAtMs === null) {
        return;
      }
      const remainingMs = maxMs - (this.now() - this.current.recordingStartedAtMs);
      if (remainingMs <= 10_000) {
        this.safeStateChange(this.current);
      }
    }, 1_000);
  }

  private clearManualTimers(): void {
    if (this.manualMaxTimer) {
      clearTimeout(this.manualMaxTimer);
      this.manualMaxTimer = null;
    }
    if (this.manualCountdownTimer) {
      clearInterval(this.manualCountdownTimer);
      this.manualCountdownTimer = null;
    }
  }

  private abortAllAsr(): void {
    this.asrGeneration += 1;
    this.pendingAsrQueue.length = 0;
    for (const ctrl of this.asrAbortControllers) {
      ctrl.abort();
    }
    this.asrAbortControllers.clear();
    this.completedAsr.clear();
    this.nextEmitSeq = this.nextUtteranceSeq + 1;
  }

  private replace(next: VoiceState): void {
    const wasInactive = this.current.lifecycle === 'inactive';
    this.current = next;
    // Never push stale updates to a host after stop() has already transitioned to inactive
    if (wasInactive && next.lifecycle === 'inactive') return;
    this.safeStateChange(next);
  }

  private safeStateChange(state: VoiceState): void {
    try {
      this.host.onStateChange(state);
    } catch {
      /* isolate host UI errors */
    }
  }

  private safeNotify(message: string, level: 'info' | 'warning' | 'error'): void {
    if (this.current.lifecycle === 'inactive') return;
    try {
      this.host.notify(message, level);
    } catch {
      /* isolate host UI errors */
    }
  }

  private safeBeep(): void {
    try {
      this.host.beep?.();
    } catch {
      /* isolate host beep errors */
    }
  }
}
