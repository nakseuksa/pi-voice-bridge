import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it } from 'node:test';
import { CAPTURE_FRAME_BYTES, FrameChunker } from '../src/audio/chunker.ts';
import { createFfmpegMedia } from '../src/audio/media.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const FAKE_BINS_DIR = HERE.endsWith(join('dist', 'test'))
  ? join(HERE, '..', '..', 'test', 'fake-bins')
  : join(HERE, 'fake-bins');
const FAKE_FFMPEG = join(FAKE_BINS_DIR, 'fake-ffmpeg.mjs');
const FAKE_FFPLAY = join(FAKE_BINS_DIR, 'fake-ffplay.mjs');

describe('FrameChunker alignment & tail flush', () => {
  it('aligns arbitrary odd-sized chunks into 1024-byte frames and drops trailing odd byte on flush', () => {
    const chunker = new FrameChunker(CAPTURE_FRAME_BYTES);
    const frames: Uint8Array[] = [];
    chunker.push(new Uint8Array(500).fill(1), (f) => frames.push(f));
    assert.equal(frames.length, 0);
    chunker.push(new Uint8Array(601).fill(2), (f) => frames.push(f)); // total 1101 -> 1 frame (1024) + 77 left
    assert.equal(frames.length, 1);
    assert.equal(frames[0]!.byteLength, 1024);

    const tail = chunker.flush();
    assert.ok(tail);
    assert.equal(tail.byteLength, 76); // 77 - 1 odd byte dropped
  });
});

describe('createFfmpegMedia subprocess lifecycle', () => {
  it('resolves startCapture on first PCM frame, emits 1024B frames, and flushes even tail on graceful SIGINT stop', async () => {
    const media = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
    });
    const frames: Uint8Array[] = [];
    media.onCaptureFrame((f) => frames.push(f));

    await media.startCapture();
    await new Promise((resolve) => setTimeout(resolve, 60));
    const tail = await media.stopCapture();

    assert.ok(frames.length >= 1);
    assert.ok(frames.every((f) => f.byteLength === CAPTURE_FRAME_BYTES));
    assert.ok(tail !== null && tail.byteLength > 0);
    assert.equal(tail.byteLength % 2, 0);
    // M-2: Verify tail includes the 0x42 bytes flushed by fake-ffmpeg AFTER SIGINT
    const marker = Buffer.alloc(64, 0x42);
    assert.ok(
      Buffer.from(tail).includes(marker),
      `Expected SIGINT-flushed 0x42 marker in stopCapture tail (${String(tail.byteLength)} bytes)`,
    );
    await media.close();
  });

  it('supports multiple consecutive startCapture -> stopCapture turns on the same media instance', async () => {
    const media = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
    });
    const errors: string[] = [];
    media.onError((msg) => errors.push(msg));

    for (let turn = 1; turn <= 3; turn += 1) {
      const turnFrames: Uint8Array[] = [];
      const unsub = media.onCaptureFrame((f) => turnFrames.push(f));
      await media.startCapture();
      await new Promise((resolve) => setTimeout(resolve, 60));
      const tail = await media.stopCapture();
      unsub();

      assert.ok(turnFrames.length >= 1, `Turn ${String(turn)} captured zero frames`);
      assert.ok(tail !== null && tail.byteLength > 0, `Turn ${String(turn)} returned empty tail`);
      assert.ok(
        Buffer.from(tail).includes(Buffer.alloc(64, 0x42)),
        `Turn ${String(turn)} tail missing SIGINT-flushed bytes`,
      );
    }

    assert.deepEqual(errors, []);
    await media.close();
  });

  it('prepends 44-byte streaming WAV header when playing PCM streams', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-media-'));
    const dumpPath = join(dir, 'played.bin');
    try {
      const media = createFfmpegMedia({
        captureCommand: [process.execPath, FAKE_FFMPEG],
        playbackCommand: [process.execPath, FAKE_FFPLAY],
        env: { ...process.env, FAKE_FFPLAY_MODE: 'dump', FAKE_FFPLAY_DUMP_PATH: dumpPath },
      });

      await media.playStream({
        format: 'pcm',
        sampleRate: 24_000,
        channels: 1,
        chunks: (async function* () {
          yield new Uint8Array([1, 2, 3, 4]);
          yield new Uint8Array([5, 6, 7, 8]);
        })(),
      });

      const written = await readFile(dumpPath);
      assert.equal(written.byteLength, 44 + 8);
      assert.equal(written.subarray(0, 4).toString('ascii'), 'RIFF');
      const view = new DataView(written.buffer, written.byteOffset, written.byteLength);
      assert.equal(view.getUint32(4, true), 0xffffffff);
      assert.equal(view.getUint32(24, true), 24_000);
      assert.deepEqual([...written.subarray(44)], [1, 2, 3, 4, 5, 6, 7, 8]);
      await media.close();
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('detects ffplay audio open failure even when exitCode is 0', async () => {
    const media = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFPLAY_MODE: 'audio-open-failed' },
    });

    await assert.rejects(
      () =>
        media.playStream({
          format: 'mp3',
          chunks: (async function* () {
            yield new Uint8Array([0x49, 0x44, 0x33]);
          })(),
        }),
      /audio open failed/i,
    );
    await media.close();
  });

  it('interrupts active playback immediately via clearPlayback()', async () => {
    const media = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFPLAY_MODE: 'slow' },
    });

    const started = Date.now();
    const playPromise = media.playStream({
      format: 'mp3',
      chunks: (async function* () {
        yield new Uint8Array([1, 2, 3, 4]);
      })(),
    });
    await new Promise((resolve) => setTimeout(resolve, 50));
    media.clearPlayback();
    await playPromise;
    assert.ok(Date.now() - started < 1500);
    await media.close();
  });
});
