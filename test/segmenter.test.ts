import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CAPTURE_FRAME_BYTES } from '../src/audio/chunker.ts';
import {
  FRAME_DURATION_MS,
  UtteranceSegmenter,
  computeHysteresisThresholds,
} from '../src/audio/segmenter.ts';

function makeLoudFrame(value = 8000): Uint8Array {
  const buf = new Uint8Array(CAPTURE_FRAME_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < CAPTURE_FRAME_BYTES / 2; i += 1) {
    view.setInt16(i * 2, value, true);
  }
  return buf;
}

function makeSilentFrame(): Uint8Array {
  return new Uint8Array(CAPTURE_FRAME_BYTES);
}

describe('UtteranceSegmenter (hysteresis, prefix, half/full duplex, max duration)', () => {
  it('enforces valid hysteresis invariant 0.05 <= neg <= pos - 0.05 < pos', () => {
    for (const t of [0.2, 0.3, 0.5, 0.7, 0.95]) {
      const { positive, negative } = computeHysteresisThresholds(t);
      assert.ok(negative >= 0.05);
      assert.ok(negative <= positive - 0.05 + 1e-9);
      assert.ok(negative < positive);
    }
  });

  it('retains prefix padding, filters short blips, and emits utterances after silenceDurationMs', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'half',
      threshold: 0.5,
      silenceDurationMs: 160, // 5 frames
      prefixPaddingMs: 96, // 3 frames
      minSpeechMs: 128, // 4 frames
      bargeInMinSpeechMs: 280,
      echoCooldownMs: 400,
      maxUtteranceMs: 60_000,
      minRmsThreshold: 0.004,
    });

    const ctx = { isPlaying: false, echoCooldownUntilMs: 0, nowMs: 1000 };

    // 3 prefix frames
    for (let i = 0; i < 3; i += 1) {
      seg.processFrame(makeSilentFrame(), 0.1, ctx);
    }
    // Short 2-frame blip (< minSpeechMs 4 frames) -> should NOT emit utterance
    seg.processFrame(makeLoudFrame(), 0.9, ctx);
    seg.processFrame(makeLoudFrame(), 0.9, ctx);
    for (let i = 0; i < 6; i += 1) {
      const res = seg.processFrame(makeSilentFrame(), 0.1, ctx);
      assert.equal(res.events.some((e) => e.type === 'utterance'), false);
    }

    // Now valid 5-frame speech + 5-frame silence -> emits utterance containing prefix + speech + silence
    for (let i = 0; i < 3; i += 1) seg.processFrame(makeSilentFrame(), 0.05, ctx);
    const startRes = seg.processFrame(makeLoudFrame(), 0.85, ctx);
    assert.deepEqual(startRes.events, [{ type: 'speech_started' }]);
    for (let i = 0; i < 4; i += 1) seg.processFrame(makeLoudFrame(), 0.4, ctx); // above neg (0.35)

    let utteranceFrames = 0;
    for (let i = 0; i < 5; i += 1) {
      const res = seg.processFrame(makeSilentFrame(), 0.1, ctx);
      const u = res.events.find((e) => e.type === 'utterance');
      if (u && u.type === 'utterance') {
        utteranceFrames = u.pcm16.byteLength / CAPTURE_FRAME_BYTES;
        assert.equal(u.truncatedByMaxDuration, false);
      }
    }
    // 3 prefix + 5 speech + 5 trailing silence = 13 frames
    assert.equal(utteranceFrames, 13);
  });

  it('enforces INV-6 half-duplex suppression during playback and echoCooldownMs', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'half',
      threshold: 0.5,
      silenceDurationMs: 160,
      prefixPaddingMs: 96,
      minSpeechMs: 64,
      bargeInMinSpeechMs: 280,
      echoCooldownMs: 400,
      maxUtteranceMs: 60_000,
      minRmsThreshold: 0.004,
    });

    const duringPlay = seg.processFrame(makeLoudFrame(), 0.99, {
      isPlaying: true,
      echoCooldownUntilMs: 0,
      nowMs: 1000,
    });
    assert.equal(duringPlay.events.length, 0);
    assert.equal(duringPlay.resetVad, true);

    const duringCooldown = seg.processFrame(makeLoudFrame(), 0.99, {
      isPlaying: false,
      echoCooldownUntilMs: 1400,
      nowMs: 1200,
    });
    assert.equal(duringCooldown.events.length, 0);

    const afterCooldown = seg.processFrame(makeLoudFrame(), 0.99, {
      isPlaying: false,
      echoCooldownUntilMs: 1400,
      nowMs: 1401,
    });
    assert.deepEqual(afterCooldown.events, [{ type: 'speech_started' }]);
  });

  it('requires sustained speech >= bargeInMinSpeechMs in full-duplex and preserves leading frames', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'full',
      threshold: 0.5,
      silenceDurationMs: 160,
      prefixPaddingMs: 64, // 2 frames
      minSpeechMs: 64,
      bargeInMinSpeechMs: 96, // 3 frames
      echoCooldownMs: 400,
      maxUtteranceMs: 60_000,
      minRmsThreshold: 0.004,
    });

    const playCtx = { isPlaying: true, echoCooldownUntilMs: 0, nowMs: 1000 };
    // 2 prefix frames before user speaks
    seg.processFrame(makeSilentFrame(), 0.05, playCtx);
    seg.processFrame(makeSilentFrame(), 0.05, playCtx);

    // 1st and 2nd voiced frames must NOT trigger barge-in yet
    assert.equal(seg.processFrame(makeLoudFrame(), 0.9, playCtx).events.length, 0);
    assert.equal(seg.processFrame(makeLoudFrame(), 0.9, playCtx).events.length, 0);

    // 3rd consecutive strong frame confirms barge-in!
    const third = seg.processFrame(makeLoudFrame(), 0.9, playCtx);
    assert.deepEqual(third.events, [{ type: 'barge_in_confirmed' }, { type: 'speech_started' }]);

    // After playback stops, end with silence and verify prefix + all 3 barge-in frames were kept
    const idleCtx = { isPlaying: false, echoCooldownUntilMs: 0, nowMs: 1200 };
    let emittedFrames = 0;
    for (let i = 0; i < 5; i += 1) {
      const r = seg.processFrame(makeSilentFrame(), 0.05, idleCtx);
      const u = r.events.find((e) => e.type === 'utterance');
      if (u && u.type === 'utterance') {
        emittedFrames = u.pcm16.byteLength / CAPTURE_FRAME_BYTES;
      }
    }
    // 2 prefix + 3 barge-in frames + 5 silence = 10 frames
    assert.equal(emittedFrames, 10);
  });

  it('hard-splits long monologues at maxUtteranceMs with truncatedByMaxDuration = true', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'half',
      threshold: 0.5,
      silenceDurationMs: 1200,
      prefixPaddingMs: 0,
      minSpeechMs: 64,
      bargeInMinSpeechMs: 280,
      echoCooldownMs: 400,
      maxUtteranceMs: FRAME_DURATION_MS * 6,
      minRmsThreshold: 0.004,
    });
    const ctx = { isPlaying: false, echoCooldownUntilMs: 0, nowMs: 1000 };
    let truncated = false;
    for (let i = 0; i < 6; i += 1) {
      const res = seg.processFrame(makeLoudFrame(), 0.9, ctx);
      const u = res.events.find((e) => e.type === 'utterance');
      if (u && u.type === 'utterance') truncated = u.truncatedByMaxDuration;
    }
    assert.equal(truncated, true);
  });
});
