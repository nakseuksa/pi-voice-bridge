#!/usr/bin/env node
/**
 * Fake ffmpeg stub for deterministic media.ts subprocess tests.
 * Modes controlled by env FAKE_FFMPEG_MODE:
 *  - "devices": prints pulse + alsa devices when `-devices` is passed
 *  - "fail-pulse": exits with code 1 immediately if `-f pulse` is requested
 *  - default: writes odd-sized PCM16 chunks continuously and flushes tail on SIGINT
 */
const args = process.argv.slice(2);

if (args.includes('-devices')) {
  process.stdout.write('Devices:\n D. = Demuxing supported\n D  alsa            ALSA audio output\n D  pulse           Pulse audio input\n');
  process.exit(0);
}

const mode = process.env.FAKE_FFMPEG_MODE ?? 'stream';
if (mode === 'fail-pulse' && args.includes('pulse')) {
  process.stderr.write('pulse: Connection refused\n');
  process.exit(1);
}

if (mode === 'hang-no-frames') {
  setInterval(() => {}, 1000);
} else if (mode === 'slow-start') {
  let interval = null;
  const startTimer = setTimeout(() => {
    process.stdout.write(Buffer.alloc(1024, 0x11));
    interval = setInterval(() => {
      process.stdout.write(Buffer.alloc(1024, 0x11));
    }, 25);
  }, 150);
  const shutdown = () => {
    clearTimeout(startTimer);
    if (interval) clearInterval(interval);
    process.stdout.end(() => process.exit(0));
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
} else if (mode === 'exit-zero-after-frames' || mode === 'signal-after-frames') {
  process.stdout.write(Buffer.alloc(1024, 0x22));
  setTimeout(() => {
    if (mode === 'signal-after-frames') {
      process.kill(process.pid, 'SIGTERM');
    } else {
      process.stdout.end(() => process.exit(0));
    }
  }, 60);
} else {
  // Emit odd-sized chunks (333 bytes each) to test FrameChunker alignment & flush.
  let seq = 0;
  const emitChunk = () => {
    const chunk = Buffer.alloc(333);
    for (let i = 0; i < chunk.length; i += 1) {
      chunk[i] = (seq + i) & 0xff;
    }
    seq += 1;
    process.stdout.write(chunk);
  };

  // Immediate first chunk so startCapture() resolves quickly
  emitChunk();
  emitChunk();
  emitChunk();
  emitChunk();

  const interval = setInterval(emitChunk, 20);

  const shutdown = () => {
    clearInterval(interval);
    // Write a 101-byte tail (100 even bytes + 1 trailing odd byte) then end cleanly
    process.stdout.write(Buffer.alloc(101, 0x42));
    process.stdout.end(() => {
      process.exit(0);
    });
  };

  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}
