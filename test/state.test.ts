import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  activateSession,
  beginAsr,
  beginManualRecording,
  bumpSpeechEpoch,
  canSpeakForSnapshot,
  deriveStatusBadge,
  finishAsr,
  initialVoiceState,
  markCaptureReady,
  noteNonVoiceInput,
  noteVoiceDispatch,
  setSpeechState,
  stopManualRecording,
  toggleMuteState,
} from '../src/core/state.ts';

describe('VoiceState orthogonal state machine & invariants', () => {
  it('enforces INV-1 & INV-2 on voice dispatch vs non-voice input', () => {
    let s = activateSession(initialVoiceState('manual'), 'manual');
    s = noteVoiceDispatch(s, 'check git status');
    assert.equal(s.inputGeneration, 1);
    assert.equal(s.latestInputWasVoice, true);
    assert.equal(s.speakerSuppressed, false);
    assert.equal(canSpeakForSnapshot(s, 1, s.speechEpoch), true);

    const prevEpoch = s.speechEpoch;
    s = noteNonVoiceInput(s);
    assert.equal(s.inputGeneration, 2);
    assert.equal(s.speechEpoch, prevEpoch + 1);
    assert.equal(s.latestInputWasVoice, false);
    assert.equal(s.speakerSuppressed, true);
    assert.equal(canSpeakForSnapshot(s, 1, prevEpoch), false);
    assert.equal(canSpeakForSnapshot(s, 2, s.speechEpoch), false);
  });

  it('enforces INV-2 & INV-3: manual recording bumps speechEpoch and forbids playback while recording', () => {
    let s = activateSession(initialVoiceState('manual'), 'manual');
    s = noteVoiceDispatch(s, 'run tests');
    const gen = s.inputGeneration;
    const epochBefore = s.speechEpoch;
    assert.equal(canSpeakForSnapshot(s, gen, epochBefore), true);

    const started = beginManualRecording(s);
    assert.ok(started);
    assert.equal(started.capture, 'starting');
    assert.equal(started.speechEpoch, epochBefore + 1);
    assert.equal(canSpeakForSnapshot(started, gen, epochBefore), false);
    assert.equal(canSpeakForSnapshot(started, gen, started.speechEpoch), false);

    // Prevent concurrent capture starts (INV-5)
    assert.equal(beginManualRecording(started), null);

    const recording = markCaptureReady(started, 10_000);
    assert.equal(recording.capture, 'recording');
    assert.equal(canSpeakForSnapshot(recording, gen, recording.speechEpoch), false);

    const stopped = stopManualRecording(recording);
    assert.equal(stopped.capture, 'off');
    assert.equal(canSpeakForSnapshot(stopped, gen, stopped.speechEpoch), true);
  });

  it('invalidates in-flight speech on barge-in bumpSpeechEpoch without mutating inputGeneration', () => {
    let s = activateSession(initialVoiceState('vad'), 'vad');
    s = markCaptureReady(s, 1000);
    s = noteVoiceDispatch(s, 'hello');
    const gen = s.inputGeneration;
    const epoch = s.speechEpoch;
    s = setSpeechState(s, 'playing', 'Hi there');
    assert.equal(canSpeakForSnapshot(s, gen, epoch), true);

    s = bumpSpeechEpoch(s);
    assert.equal(s.inputGeneration, gen);
    assert.equal(s.speechEpoch, epoch + 1);
    assert.equal(s.speech, 'idle');
    assert.equal(canSpeakForSnapshot(s, gen, epoch), false);
  });

  it('derives status badges by priority including recording countdown and concurrent slots', () => {
    const baseOpts = {
      shortcutLabel: 'Ctrl+Alt+V',
      duplex: 'half' as const,
      maxRecordingMs: 120_000,
      nowMs: 100_000,
    };

    assert.equal(deriveStatusBadge(initialVoiceState('manual'), baseOpts), undefined);

    let s = activateSession(initialVoiceState('manual'), 'manual');
    assert.equal(deriveStatusBadge(s, baseOpts), '🎙 ready (Ctrl+Alt+V)');

    s = beginManualRecording(s)!;
    assert.equal(deriveStatusBadge(s, baseOpts), '… mic');

    s = markCaptureReady(s, 100_000);
    assert.equal(deriveStatusBadge(s, { ...baseOpts, nowMs: 110_000 }), '● rec');
    assert.equal(deriveStatusBadge(s, { ...baseOpts, nowMs: 211_500 }), '● rec (9s)');

    s = toggleMuteState(s);
    assert.equal(deriveStatusBadge(s, baseOpts), '🔇 muted');

    let vad = activateSession(initialVoiceState('vad'), 'vad');
    vad = markCaptureReady(vad, 1000);
    vad = beginAsr(beginAsr(vad));
    vad = setSpeechState(vad, 'playing');
    assert.equal(
      deriveStatusBadge(vad, { ...baseOpts, duplex: 'full' }),
      '… asr(2) · 🔊 speaking',
    );
    vad = finishAsr(finishAsr(vad));
    vad = setSpeechState(vad, 'idle');
    assert.equal(deriveStatusBadge(vad, { ...baseOpts, duplex: 'full' }), '🎙 vad·full');
  });
});
