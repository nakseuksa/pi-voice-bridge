/**
 * EXP-2: Verify local `ffplay` streaming playback with:
 *  1) 44-byte streaming WAV header (0xFFFFFFFF) + chunked 24kHz PCM16 sine wave
 *  2) 44-byte streaming WAV header (0xFFFFFFFF) + chunked 16kHz PCM16 sine wave
 *  3) Chunked MP3 stream generated on-the-fly by `ffmpeg`
 *
 * Usage:
 *   npm run spike:exp2
 *   SPIKE_AUDIBLE=1 npm run spike:exp2   # audible 440Hz tone (default uses low amplitude 0.05)
 */
import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { createStreamingWavHeader } from '../src/core/wav.ts';
import { generateSinePcm16 } from './spike-helpers.ts';

interface StreamTestResult {
  readonly name: string;
  readonly exitCode: number | null;
  readonly signal: NodeJS.Signals | null;
  readonly totalBytesWritten: number;
  readonly writeDurationMs: number;
  readonly exitAfterEofMs: number;
  readonly stderr: string;
  readonly ok: boolean;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function writeChunkWithBackpressure(
  stream: NodeJS.WritableStream,
  chunk: Uint8Array,
): Promise<void> {
  if (!stream.write(chunk)) {
    await new Promise<void>((resolve, reject) => {
      const onDrain = () => {
        cleanup();
        resolve();
      };
      const onError = (err: Error) => {
        cleanup();
        reject(err);
      };
      const onClose = () => {
        cleanup();
        resolve();
      };
      const cleanup = () => {
        stream.off('drain', onDrain);
        stream.off('error', onError);
        stream.off('close', onClose);
      };
      stream.once('drain', onDrain);
      stream.once('error', onError);
      stream.once('close', onClose);
    });
  }
}

async function runFfplayStreamTest(
  name: string,
  chunks: readonly Uint8Array[],
  chunkIntervalMs: number,
  extraArgs: readonly string[] = [],
): Promise<StreamTestResult> {
  const args = ['-nodisp', '-autoexit', '-loglevel', 'error', ...extraArgs, '-i', 'pipe:0'];
  const child = spawn('ffplay', args, { stdio: ['pipe', 'ignore', 'pipe'] });
  let stderr = '';
  child.stderr.on('data', (d: Buffer) => {
    stderr += d.toString('utf8');
  });

  let exitCode: number | null = null;
  let exitSignal: NodeJS.Signals | null = null;
  const closed = new Promise<void>((resolve) => {
    child.once('close', (code, signal) => {
      exitCode = code;
      exitSignal = signal;
      resolve();
    });
  });

  child.stdin.on('error', () => {
    // Ignore EPIPE if ffplay exits early; captured via stderr + exitCode.
  });

  const startMs = performance.now();
  let totalBytesWritten = 0;

  for (const chunk of chunks) {
    if (child.exitCode !== null) break;
    await writeChunkWithBackpressure(child.stdin, chunk);
    totalBytesWritten += chunk.byteLength;
    if (chunkIntervalMs > 0) await sleep(chunkIntervalMs);
  }

  const eofStartMs = performance.now();
  child.stdin.end();

  const timeout = setTimeout(() => {
    child.kill('SIGKILL');
  }, 5000);
  await closed;
  clearTimeout(timeout);

  const endMs = performance.now();
  const exitAfterEofMs = Math.round(endMs - eofStartMs);
  const writeDurationMs = Math.round(eofStartMs - startMs);

  const trimmedStderr = stderr.trim();
  const hasFatalStderr = /audio open failed|Failed to open|Invalid data found/i.test(trimmedStderr);

  return {
    name,
    exitCode,
    signal: exitSignal,
    totalBytesWritten,
    writeDurationMs,
    exitAfterEofMs,
    stderr: trimmedStderr,
    ok: exitCode === 0 && !hasFatalStderr && exitAfterEofMs < 2000,
  };
}

async function generateMp3Chunks(amplitude: number): Promise<Uint8Array[]> {
  const pcm = generateSinePcm16({
    sampleRate: 24_000,
    durationMs: 1200,
    frequencyHz: 523.25,
    amplitude,
  });

  const ff = spawn(
    'ffmpeg',
    [
      '-hide_banner',
      '-loglevel',
      'error',
      '-f',
      's16le',
      '-ar',
      '24000',
      '-ch_layout',
      'mono',
      '-i',
      'pipe:0',
      '-f',
      'mp3',
      'pipe:1',
    ],
    { stdio: ['pipe', 'pipe', 'pipe'] },
  );

  const out: Buffer[] = [];
  let err = '';
  ff.stdout.on('data', (chunk: Buffer) => out.push(chunk));
  ff.stderr.on('data', (chunk: Buffer) => {
    err += chunk.toString('utf8');
  });

  ff.stdin.end(pcm);
  const code = await new Promise<number | null>((resolve) => {
    ff.once('close', (c) => resolve(c));
  });

  if (code !== 0) {
    throw new Error(`ffmpeg mp3 encode failed (${String(code)}): ${err}`);
  }

  const full = Buffer.concat(out);
  const chunks: Uint8Array[] = [];
  const step = Math.max(512, Math.ceil(full.byteLength / 12));
  for (let offset = 0; offset < full.byteLength; offset += step) {
    chunks.push(full.subarray(offset, offset + step));
  }
  return chunks;
}

async function main(): Promise<void> {
  const amplitude = process.env.SPIKE_AUDIBLE === '1' ? 0.2 : 0.02;
  console.log('=== EXP-2: ffplay streaming playback probe ===');

  const results: StreamTestResult[] = [];

  for (const sampleRate of [24_000, 16_000]) {
    const header = createStreamingWavHeader(sampleRate, 1);
    const pcmChunks: Uint8Array[] = [header];
    for (let i = 0; i < 12; i += 1) {
      pcmChunks.push(
        generateSinePcm16({
          sampleRate,
          durationMs: 100,
          frequencyHz: 440,
          amplitude,
        }),
      );
    }
    results.push(
      await runFfplayStreamTest(`streaming-wav-44B (${sampleRate}Hz)`, pcmChunks, 60),
    );
  }

  const mp3Chunks = await generateMp3Chunks(amplitude);
  results.push(await runFfplayStreamTest('streaming-mp3 (24kHz)', mp3Chunks, 60));

  for (const r of results) {
    console.log(JSON.stringify(r));
  }

  const allOk = results.every((r) => r.ok);
  console.log(`\nEXP-2 summary: ${allOk ? 'PASS' : 'FAIL'}`);
  if (!allOk) process.exitCode = 1;
}

await main();
