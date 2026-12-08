import type { DuplexMode, InputMode } from '../config/settings.ts';

export type LifecycleState = 'inactive' | 'active' | 'stopping';
export type CaptureState = 'off' | 'starting' | 'recording' | 'listening' | 'muted';
export type SpeechState = 'idle' | 'summarizing' | 'synthesizing' | 'playing';
export type AgentRunState = 'idle' | 'running';

export interface VoiceState {
  readonly lifecycle: LifecycleState;
  readonly mode: InputMode;
  readonly capture: CaptureState;
  readonly asrInFlight: number;
  readonly speech: SpeechState;
  readonly agent: AgentRunState;

  // Dual concurrency control tokens
  readonly inputGeneration: number;
  readonly speechEpoch: number;
  readonly latestInputWasVoice: boolean;
  readonly speakerSuppressed: boolean;
  readonly echoCooldownUntilMs: number;

  // Observability / UI diagnostics
  readonly recordingStartedAtMs: number | null;
  readonly lastTranscript: string;
  readonly lastSpokenSummary: string;
  readonly lastError: string | null;
}

export function initialVoiceState(mode: InputMode = 'manual'): VoiceState {
  return {
    lifecycle: 'inactive',
    mode,
    capture: 'off',
    asrInFlight: 0,
    speech: 'idle',
    agent: 'idle',
    inputGeneration: 0,
    speechEpoch: 0,
    latestInputWasVoice: false,
    speakerSuppressed: false,
    echoCooldownUntilMs: 0,
    recordingStartedAtMs: null,
    lastTranscript: '',
    lastSpokenSummary: '',
    lastError: null,
  };
}

export function activateSession(state: VoiceState, mode: InputMode): VoiceState {
  return {
    ...state,
    lifecycle: 'active',
    mode,
    capture: mode === 'vad' ? 'starting' : 'off',
    asrInFlight: 0,
    speech: 'idle',
    recordingStartedAtMs: null,
    lastError: null,
  };
}

export function beginStopping(state: VoiceState): VoiceState {
  if (state.lifecycle === 'inactive' || state.lifecycle === 'stopping') return state;
  return {
    ...state,
    lifecycle: 'stopping',
    capture: 'off',
    speech: 'idle',
    speechEpoch: state.speechEpoch + 1,
    recordingStartedAtMs: null,
  };
}

export function resetInactive(state: VoiceState): VoiceState {
  return {
    ...initialVoiceState(state.mode),
    inputGeneration: state.inputGeneration,
    speechEpoch: state.speechEpoch + 1,
  };
}

/**
 * INV-2 & INV-5: Starting manual capture immediately increments speechEpoch (barge-in)
 * and prevents concurrent capture spawns.
 */
export function beginManualRecording(state: VoiceState): VoiceState | null {
  if (state.lifecycle !== 'active' || state.mode !== 'manual') return null;
  if (state.capture === 'starting' || state.capture === 'recording' || state.capture === 'muted') return null;
  return {
    ...state,
    capture: 'starting',
    speech: 'idle',
    speechEpoch: state.speechEpoch + 1,
    recordingStartedAtMs: null,
    lastError: null,
  };
}

export function markCaptureReady(state: VoiceState, nowMs: number): VoiceState {
  if (state.lifecycle !== 'active' || state.capture !== 'starting') return state;
  if (state.mode === 'manual') {
    return {
      ...state,
      capture: 'recording',
      recordingStartedAtMs: nowMs,
    };
  }
  return {
    ...state,
    capture: 'listening',
    recordingStartedAtMs: null,
  };
}

export function stopManualRecording(state: VoiceState): VoiceState {
  if (state.mode !== 'manual') return state;
  return {
    ...state,
    capture: 'off',
    recordingStartedAtMs: null,
  };
}

/**
 * Transitions capture back to 'off' after a capture start failure or unexpected capture exit,
 * so the status badge surfaces `lastError` instead of sticking on '… mic' / '● rec' / '🎙 vad'.
 */
export function failCapture(state: VoiceState, error: string): VoiceState {
  if (state.lifecycle !== 'active') return state;
  return {
    ...state,
    capture: 'off',
    recordingStartedAtMs: null,
    lastError: error,
  };
}

export function toggleMuteState(state: VoiceState): VoiceState {
  if (state.lifecycle !== 'active') return state;
  if (state.capture === 'muted' || (state.mode === 'vad' && state.capture === 'off')) {
    return {
      ...state,
      capture: state.mode === 'vad' ? 'starting' : 'off',
      lastError: null,
    };
  }
  // INV-2: Muting also silences active speech immediately.
  return {
    ...state,
    capture: 'muted',
    speech: 'idle',
    speechEpoch: state.speechEpoch + 1,
    recordingStartedAtMs: null,
  };
}

export function switchInputMode(state: VoiceState, nextMode: InputMode): VoiceState {
  if (state.lifecycle !== 'active') {
    return { ...state, mode: nextMode };
  }
  return {
    ...state,
    mode: nextMode,
    capture: nextMode === 'vad' ? 'starting' : 'off',
    speech: 'idle',
    speechEpoch: state.speechEpoch + 1,
    recordingStartedAtMs: null,
    lastError: null,
  };
}

/**
 * INV-1: Called ONLY when a voice transcript is actually dispatched to Pi via sendUserMessage.
 */
export function noteVoiceDispatch(state: VoiceState, transcript: string): VoiceState {
  return {
    ...state,
    inputGeneration: state.inputGeneration + 1,
    latestInputWasVoice: true,
    speakerSuppressed: false,
    lastTranscript: transcript,
    lastError: null,
  };
}

/**
 * INV-1 & INV-2: Non-extension input (interactive typing or RPC) suppresses speaker and bumps both tokens.
 */
export function noteNonVoiceInput(state: VoiceState): VoiceState {
  if (state.lifecycle !== 'active') return state;
  return {
    ...state,
    inputGeneration: state.inputGeneration + 1,
    speechEpoch: state.speechEpoch + 1,
    latestInputWasVoice: false,
    speakerSuppressed: true,
    speech: 'idle',
  };
}

/**
 * INV-2: Barge-in or external abort cancels in-flight summary/TTS/playback without changing inputGeneration.
 */
export function bumpSpeechEpoch(state: VoiceState): VoiceState {
  return {
    ...state,
    speechEpoch: state.speechEpoch + 1,
    speech: 'idle',
  };
}

export function beginAsr(state: VoiceState): VoiceState {
  return { ...state, asrInFlight: state.asrInFlight + 1 };
}

export function finishAsr(state: VoiceState): VoiceState {
  return { ...state, asrInFlight: Math.max(0, state.asrInFlight - 1) };
}

export function setSpeechState(
  state: VoiceState,
  speech: SpeechState,
  summary?: string,
): VoiceState {
  return {
    ...state,
    speech,
    lastSpokenSummary: summary !== undefined ? summary : state.lastSpokenSummary,
  };
}

export function setEchoCooldown(state: VoiceState, untilMs: number): VoiceState {
  return { ...state, echoCooldownUntilMs: untilMs };
}

export function setAgentState(state: VoiceState, agent: AgentRunState): VoiceState {
  return { ...state, agent };
}

export function setLastError(state: VoiceState, error: string | null): VoiceState {
  return { ...state, lastError: error };
}

/**
 * Enforces INV-1, INV-2, INV-3, and INV-4 across every async boundary of the speaking pipeline.
 */
export function canSpeakForSnapshot(
  state: VoiceState,
  genSnapshot: number,
  epochSnapshot: number,
): boolean {
  if (state.lifecycle !== 'active') return false;
  if (state.capture === 'starting' || state.capture === 'recording') return false;
  if (!state.latestInputWasVoice || state.speakerSuppressed) return false;
  if (state.inputGeneration !== genSnapshot) return false;
  if (state.speechEpoch !== epochSnapshot) return false;
  return true;
}

export interface StatusBadgeOptions {
  readonly shortcutLabel: string;
  readonly duplex: DuplexMode;
  readonly maxRecordingMs: number;
  readonly nowMs: number;
}

/**
 * Derives the compact status bar badge from orthogonal VoiceState following Section 5.3 priority.
 */
export function deriveStatusBadge(
  state: VoiceState,
  options: StatusBadgeOptions,
): string | undefined {
  if (state.lifecycle === 'inactive') return undefined;
  if (state.lifecycle === 'stopping') return '… stopping';
  if (state.capture === 'starting') return '… mic';
  if (state.capture === 'recording') {
    if (state.recordingStartedAtMs !== null) {
      const remainingMs = options.maxRecordingMs - (options.nowMs - state.recordingStartedAtMs);
      if (remainingMs <= 10_000 && remainingMs > 0) {
        return `● rec (${String(Math.ceil(remainingMs / 1000))}s)`;
      }
    }
    return '● rec';
  }
  if (state.capture === 'muted') return '🔇 muted';

  const segments: string[] = [];

  if (state.asrInFlight > 0) {
    segments.push(state.asrInFlight > 1 ? `… asr(${String(state.asrInFlight)})` : '… asr');
  }

  if (state.speech === 'summarizing') {
    segments.push('… sum');
  } else if (state.speech === 'synthesizing') {
    segments.push('… tts');
  } else if (state.speech === 'playing') {
    segments.push('🔊 speaking');
  }

  if (segments.length < 2) {
    if (state.capture === 'listening') {
      segments.push(options.duplex === 'full' ? '🎙 vad·full' : '🎙 vad');
    } else if (state.mode === 'manual' && segments.length === 0) {
      segments.push(`🎙 ready (${options.shortcutLabel})`);
    }
  }

  if (segments.length < 2 && state.speakerSuppressed) {
    segments.push('⌨ typing');
  }

  if (segments.length < 2 && state.lastError) {
    const shortError = state.lastError.length > 24
      ? `${state.lastError.slice(0, 23)}…`
      : state.lastError;
    segments.push(`⚠ ${shortError}`);
  }

  return segments.slice(0, 2).join(' · ');
}
