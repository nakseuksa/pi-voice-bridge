#!/usr/bin/env node
/**
 * Fake ffplay stub for deterministic media.ts playback tests.
 * Env FAKE_FFPLAY_MODE:
 *  - "audio-open-failed": prints "audio open failed" to stderr and exits 0 (reproduces real ffplay quirk!)
 *  - "slow": reads stdin slowly so clearPlayback() kill can be tested
 *  - "dump": writes received stdin bytes to FAKE_FFPLAY_DUMP_PATH then exits 0
 */
import { writeFileSync } from 'node:fs';

const mode = process.env.FAKE_FFPLAY_MODE ?? 'dump';
const dumpPath = process.env.FAKE_FFPLAY_DUMP_PATH;

if (mode === 'audio-open-failed') {
  process.stderr.write('No more combinations to try, audio open failed\n');
  process.exit(0);
}

const chunks = [];
process.stdin.on('data', (chunk) => {
  chunks.push(chunk);
});

process.stdin.on('end', () => {
  const full = Buffer.concat(chunks);
  if (dumpPath) {
    writeFileSync(dumpPath, full);
  }
  if (mode === 'slow') {
    setTimeout(() => process.exit(0), 5000);
    return;
  }
  process.exit(0);
});

process.on('SIGTERM', () => {
  process.exit(0);
});
