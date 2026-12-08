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
  fillEditor(text: string): void;
  onStateChange(state: VoiceState): void;
  notify(message: string, level: 'info' | 'warning' | 'error'): void;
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

  // VAD runtime (lazy)
  private vadEngine: VadEngine | null = null;
  private vadQueue: SerialVadQueue | null = null;
  private segmenter: UtteranceSegmenter | null = null;

  // Ordered ASR queue (INV-5)
  private nextUtteranceSeq = 0;
  private nextEmitSeq = 1;
  private activeAsrCount = 0;
  private readonly pendingAsrQueue: PendingAsrJob[] = [];
  private readonly completedAsr = new Map<number, CompletedAsrEntry | null>();
  private readonly asrAbortControllers = new Set<AbortController>();

  // VAD coalescing window
  private coalesceTexts: string[] = [];
  private coalesceDurationMs = 0;
  private coalesceTimer: ReturnType<typeof setTimeout> | null = null;

  // Active speech pipeline cancellation (INV-2)
  private speechAbort: AbortController | null = null;
  private activeSpeechPromise: Promise<void> | null = null;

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
    if (this.current.lifecycle === 'active') return;
    const mode = modeOverride ?? this.settings.inputMode;

    this.attachMediaListeners();
    this.replace(activateSession(this.current, mode));

    if (mode === 'vad') {
      await this.startVadPipeline();
    }
  }

  async stop(): Promise<void> {
    if (this.current.lifecycle === 'inactive') return;
    this.replace(beginStopping(this.current));

    this.clearManualTimers();
    this.clearCoalesceTimer(true);
    this.abortSpeechInternal();
    this.abortAllAsr();
    this.manualFrames = [];

    await this.teardownVadPipeline();
    await this.media.stopCapture().catch(() => null);
    this.detachMediaListeners();

    this.replace(resetInactive(this.current));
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
        this.host.beep?.();
      }
      this.armManualMaxTimers();
    } catch (err) {
      const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      this.replace(setLastError(stopManualRecording(this.current), msg));
      this.host.notify(`Microphone start failed: ${msg}`, 'error');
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
      this.host.notify(
        `Recording too short (${String(durationMs)}ms < ${String(this.settings.manual.minRecordingMs)}ms); discarded.`,
        'info',
      );
      return;
    }

    const rms = computePcm16Rms(pcm16);
    if (rms < this.settings.asr.minRmsThreshold) {
      this.host.notify(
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
    this.host.notify('Voice recording cancelled.', 'info');
    return true;
  }

  async toggleMute(): Promise<void> {
    if (this.current.lifecycle !== 'active') return;
    const wasMuted = this.current.capture === 'muted';
    const next = toggleMuteState(this.current);
    this.replace(next);

    if (!wasMuted) {
      this.clearManualTimers();
      this.clearCoalesceTimer(true);
      this.manualFrames = [];
      this.abortSpeechInternal();
      this.vadQueue?.clear();
      this.segmenter?.reset();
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
   * Called on Pi `input` event when `event.source !== 'extension'`.
   * Enforces INV-1 & INV-2.
   */
  onNonVoiceInput(): void {
    if (this.current.lifecycle !== 'active') return;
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
    }
  }

  async waitForIdleForTest(): Promise<void> {
    while (this.activeAsrCount > 0 || this.pendingAsrQueue.length > 0 || this.activeSpeechPromise) {
      if (this.activeSpeechPromise) {
        await this.activeSpeechPromise.catch(() => {});
      } else {
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
    }
  }

  private async runSpeechPipeline(
    rawText: string,
    truncated: boolean,
    genSnapshot: number,
    epochSnapshot: number,
  ): Promise<void> {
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
        return;
      }

      this.replace(setSpeechState(this.current, 'playing', spokenText));
      await this.media.playStream(audioStream, controller.signal);

      if (this.current.speechEpoch === epochSnapshot && this.current.lifecycle === 'active') {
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
      this.host.notify(`Voice playback skipped: ${message}`, 'warning');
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
    try {
      if (!this.vadEngine) {
        this.vadEngine = this.createVadEngineFn(this.settings.vad.threshold);
        await this.vadEngine.init();
      }
      this.segmenter = new UtteranceSegmenter({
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

      let overloadWarned = false;
      this.vadQueue = new SerialVadQueue({
        onFrame: async (frame) => {
          await this.handleVadFrame(frame);
        },
        onOverload: () => {
          if (!overloadWarned) {
            overloadWarned = true;
            this.host.notify('VAD frame queue overloaded; dropping oldest frames to keep latency low.', 'warning');
          }
        },
        onError: (err) => {
          const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
          this.replace(setLastError(this.current, 'vad error'));
          this.host.notify(`VAD error: ${msg}`, 'warning');
        },
      });

      await this.media.startCapture();
      if (this.current.lifecycle === 'active' && this.current.mode === 'vad' && this.current.capture === 'starting') {
        this.replace(markCaptureReady(this.current, this.now()));
      }
    } catch (err) {
      const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      this.replace(setLastError(this.current, msg));
      this.host.notify(`Failed to start VAD listening: ${msg}`, 'error');
      await this.teardownVadPipeline();
    }
  }

  private async teardownVadPipeline(): Promise<void> {
    const queue = this.vadQueue;
    this.vadQueue = null;
    if (queue) {
      await queue.flushAndClose();
    }
    this.segmenter?.reset();
    this.segmenter = null;
    const engine = this.vadEngine;
    this.vadEngine = null;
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
      return;
    }

    const probability = await this.vadEngine.scoreFrame(frame);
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
  }

  private enqueueAsrJob(
    pcm16: Uint8Array,
    durationMs: number,
    rms: number,
    mode: InputMode,
  ): void {
    const seq = ++this.nextUtteranceSeq;
    this.pendingAsrQueue.push({ seq, pcm16, durationMs, rms, mode });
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
      const result = await this.asr.transcribe({
        wav,
        durationMs: job.durationMs,
        language: this.settings.asr.language,
        signal: abort.signal,
      });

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
        this.host.notify(
          `No speakable transcript (${checked.reason ?? 'empty'}).`,
          'info',
        );
      }

      this.completedAsr.set(
        job.seq,
        checked.accepted ? { text: checked.text, durationMs: job.durationMs, mode: job.mode } : null,
      );
    } catch (err) {
      this.completedAsr.set(job.seq, null);
      if (!abort.signal.aborted && this.current.lifecycle === 'active') {
        const msg =
          err instanceof ProviderError
            ? err.message
            : sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
        this.replace(setLastError(this.current, 'asr failed'));
        this.host.notify(`Voice transcription failed: ${msg}`, 'warning');
      }
    } finally {
      this.asrAbortControllers.delete(abort);
      this.activeAsrCount -= 1;
      this.replace(finishAsr(this.current));
      this.drainOrderedAsr();
      this.pumpAsrQueue();
    }
  }

  private drainOrderedAsr(): void {
    while (this.completedAsr.has(this.nextEmitSeq)) {
      const entry = this.completedAsr.get(this.nextEmitSeq);
      this.completedAsr.delete(this.nextEmitSeq);
      this.nextEmitSeq += 1;

      if (!entry || !entry.text || this.current.lifecycle !== 'active') continue;

      if (entry.mode === 'vad' && this.settings.vad.coalesceWindowMs > 0) {
        this.coalesceTexts.push(entry.text);
        this.coalesceDurationMs += entry.durationMs;

        if (this.coalesceDurationMs >= this.settings.vad.maxUtteranceMs) {
          this.flushCoalescedVad();
        } else if (!this.segmenter?.isSpeaking) {
          this.armCoalesceTimer();
        }
      } else {
        this.dispatchTranscript(entry.text, entry.mode, entry.durationMs);
      }
    }
  }

  private armCoalesceTimer(): void {
    this.clearCoalesceTimer(false);
    this.coalesceTimer = setTimeout(() => {
      this.coalesceTimer = null;
      if (this.segmenter?.isSpeaking || this.current.asrInFlight > 0) {
        // Still speaking or transcribing next chunk; wait for it to finish
        return;
      }
      this.flushCoalescedVad();
    }, this.settings.vad.coalesceWindowMs);
  }

  private flushCoalescedVad(): void {
    this.clearCoalesceTimer(false);
    if (this.coalesceTexts.length === 0) return;
    const merged = this.coalesceTexts.join(' ').trim();
    const durationMs = this.coalesceDurationMs;
    this.coalesceTexts = [];
    this.coalesceDurationMs = 0;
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
    }
  }

  private dispatchTranscript(text: string, mode: InputMode, durationMs: number): void {
    const modeDispatch = mode === 'manual' ? this.settings.dispatchMode.manual : this.settings.dispatchMode.vad;
    const busyEditor = this.current.agent === 'running' && this.settings.busyDelivery === 'editor';

    if (modeDispatch === 'confirm' || busyEditor) {
      this.host.fillEditor(text);
      return;
    }

    // INV-1: Bind inputGeneration only on actual voice dispatch to Pi
    this.replace(noteVoiceDispatch(this.current, text));
    this.host.sendVoiceMessage(text, {
      busyDelivery: this.settings.busyDelivery,
      mode,
      durationMs,
    });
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
      this.replace(setLastError(this.current, 'audio error'));
      this.host.notify(message, 'error');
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
      this.host.notify('Max recording duration reached; stopping and transcribing.', 'info');
      void this.stopManualAndTranscribe();
    }, maxMs);
    this.manualCountdownTimer = setInterval(() => {
      if (this.current.capture !== 'recording' || this.current.recordingStartedAtMs === null) {
        return;
      }
      const remainingMs = maxMs - (this.now() - this.current.recordingStartedAtMs);
      if (remainingMs <= 10_000) {
        this.host.onStateChange(this.current);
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
    this.pendingAsrQueue.length = 0;
    for (const ctrl of this.asrAbortControllers) {
      ctrl.abort();
    }
    this.asrAbortControllers.clear();
    this.completedAsr.clear();
  }

  private replace(next: VoiceState): void {
    this.current = next;
    this.host.onStateChange(next);
  }
}
