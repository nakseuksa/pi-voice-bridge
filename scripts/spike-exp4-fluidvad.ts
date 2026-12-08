/**
 * EXP-4: Verify @fluidinference/fluidvad (Silero VAD v6 WASM) on local Node runtime:
 *  - Cold-start WASM init latency
 *  - Per-frame (512 samples = 32ms @ 16kHz) inference latency (avg / p95 / max)
 *  - Exact API behavior: `push()`, `lastProbability`, `isSpeaking`, `reset()`, `free()`
 *  - Behavior on silence, click impulse, and synthetic voiced-like harmonic signal
 *
 * Usage:
 *   npm run spike:exp4
 */
import { performance } from 'node:perf_hooks';
import { createVad, FluidVad } from '@fluidinference/fluidvad';

function makeHarmonicSpeechLikeFrame(
  frameIndex: number,
  sampleRate = 16_000,
  frameSize = 512,
): Float32Array {
  const out = new Float32Array(frameSize);
  const start = frameIndex * frameSize;
  for (let i = 0; i < frameSize; i += 1) {
    const t = (start + i) / sampleRate;
    // Fundamental 140Hz + speech formant harmonics modulated at ~4Hz syllable rate
    const env = 0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * t);
    const signal =
      0.4 * Math.sin(2 * Math.PI * 140 * t) +
      0.25 * Math.sin(2 * Math.PI * 420 * t) +
      0.15 * Math.sin(2 * Math.PI * 1100 * t) +
      0.1 * Math.sin(2 * Math.PI * 2400 * t);
    out[i] = signal * env * 0.6;
  }
  return out;
}

function makeClickImpulseFrame(frameSize = 512): Float32Array {
  const out = new Float32Array(frameSize);
  for (let i = 100; i < 120; i += 1) {
    out[i] = i % 2 === 0 ? 0.8 : -0.8;
  }
  return out;
}

async function main(): Promise<void> {
  console.log('=== EXP-4: @fluidinference/fluidvad benchmark & API probe ===');

  const initStart = performance.now();
  const vad = await createVad({
    threshold: 0.5,
    negativeThreshold: 0.35,
    minSpeechDuration: 0.25,
    minSilenceDuration: 0.7,
    maxSpeechDuration: 60,
    speechPadding: 0.1,
  });
  const initMs = performance.now() - initStart;
  const frameSize = FluidVad.frameSize();

  const frameTimes: number[] = [];
  const probabilities: { readonly phase: string; readonly prob: number; readonly speaking: boolean; readonly events: number }[] = [];

  const silence = new Float32Array(frameSize);

  const feed = (phase: string, frame: Float32Array) => {
    const t0 = performance.now();
    const events = vad.push(frame);
    const dt = performance.now() - t0;
    frameTimes.push(dt);
    const count = events.length;
    for (const ev of events) ev.free();
    probabilities.push({
      phase,
      prob: Number(vad.lastProbability.toFixed(4)),
      speaking: vad.isSpeaking,
      events: count,
    });
  };

  // 1) 15 frames silence (~480ms)
  for (let i = 0; i < 15; i += 1) feed('silence-pre', silence);
  // 2) 1 frame keyboard click impulse (32ms)
  feed('click', makeClickImpulseFrame(frameSize));
  for (let i = 0; i < 5; i += 1) feed('silence-mid', silence);
  // 3) 40 frames voiced-like harmonic signal (~1.28s)
  for (let i = 0; i < 40; i += 1) feed('harmonic', makeHarmonicSpeechLikeFrame(i, 16_000, frameSize));
  // 4) 30 frames trailing silence (~960ms)
  for (let i = 0; i < 30; i += 1) feed('silence-post', silence);

  // Verify reset() works cleanly
  vad.reset();
  const speakingAfterReset = vad.isSpeaking;
  vad.free();

  const sorted = [...frameTimes].sort((a, b) => a - b);
  const avg = frameTimes.reduce((acc, x) => acc + x, 0) / frameTimes.length;
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0;
  const max = sorted[sorted.length - 1] ?? 0;

  const summary = {
    nodeVersion: process.version,
    frameSize,
    coldStartMs: Number(initMs.toFixed(2)),
    framesProcessed: frameTimes.length,
    frameLatencyMs: {
      avg: Number(avg.toFixed(3)),
      p95: Number(p95.toFixed(3)),
      max: Number(max.toFixed(3)),
    },
    maxProbByPhase: {
      silencePre: Math.max(...probabilities.filter((p) => p.phase === 'silence-pre').map((p) => p.prob)),
      click: Math.max(...probabilities.filter((p) => p.phase === 'click').map((p) => p.prob)),
      harmonic: Math.max(...probabilities.filter((p) => p.phase === 'harmonic').map((p) => p.prob)),
      silencePostLast5: Math.max(
        ...probabilities
          .filter((p) => p.phase === 'silence-post')
          .slice(-5)
          .map((p) => p.prob),
      ),
    },
    totalBoundaryEvents: probabilities.reduce((acc, p) => acc + p.events, 0),
    speakingAfterReset,
    exposesLastProbability: true,
    pass: initMs < 300 && p95 < 5,
  };

  console.log(JSON.stringify(summary, null, 2));
  if (!summary.pass) process.exitCode = 1;
}

await main();
