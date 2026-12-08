import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { encodeWav } from '../src/core/wav.ts';

/**
 * Generates a mono signed 16-bit PCM sine wave (or silence when amplitude === 0).
 */
export function generateSinePcm16(options: {
  readonly sampleRate: number;
  readonly durationMs: number;
  readonly frequencyHz?: number;
  readonly amplitude?: number;
}): Uint8Array {
  const { sampleRate, durationMs, frequencyHz = 440, amplitude = 0.2 } = options;
  const totalSamples = Math.round((sampleRate * durationMs) / 1000);
  const buffer = new Uint8Array(totalSamples * 2);
  const view = new DataView(buffer.buffer);

  for (let i = 0; i < totalSamples; i += 1) {
    const sample =
      amplitude === 0
        ? 0
        : Math.sin((2 * Math.PI * frequencyHz * i) / sampleRate) * amplitude;
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(i * 2, Math.round(clamped * 32_767), true);
  }

  return buffer;
}

/**
 * Generates a short 16 kHz mono WAV buffer for cloud ASR connectivity probes.
 * Pass `SPIKE_WAV_PATH` env var in cloud probes to test with real spoken Chinese/English audio.
 */
export function generateTestWav(durationMs = 1500): Uint8Array {
  const pcm = generateSinePcm16({
    sampleRate: 16_000,
    durationMs,
    frequencyHz: 440,
    amplitude: 0.15,
  });
  return encodeWav(pcm, 16_000, 1);
}

/**
 * Redacts potential secret tokens from any text or JSON string before saving fixtures.
 */
export function sanitizeForFixture(input: string): string {
  return input
    .replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [REDACTED]')
    .replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, '[REDACTED_KEY]')
    .replace(/\bAKIA[0-9A-Z]{16}\b/g, '[REDACTED_AKIA]');
}

export async function writeFixtureJson(
  filePath: string,
  payload: unknown,
): Promise<void> {
  await mkdir(dirname(filePath), { recursive: true });
  const serialized = sanitizeForFixture(JSON.stringify(payload, null, 2));
  await writeFile(filePath, `${serialized}\n`, 'utf8');
}
