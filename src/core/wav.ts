const WAV_HEADER_BYTES = 44;
const STREAMING_UNKNOWN_SIZE = 0xffffffff;
const BITS_PER_SAMPLE = 16;

function writeWavHeader(
  sampleRate: number,
  channels: number,
  riffChunkSize: number,
  dataChunkSize: number,
): Uint8Array {
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`Invalid sampleRate: ${String(sampleRate)}`);
  }
  if (!Number.isInteger(channels) || channels <= 0) {
    throw new RangeError(`Invalid channels: ${String(channels)}`);
  }

  const header = new Uint8Array(WAV_HEADER_BYTES);
  const view = new DataView(header.buffer);
  const blockAlign = channels * (BITS_PER_SAMPLE / 8);
  const byteRate = sampleRate * blockAlign;

  // "RIFF"
  header[0] = 0x52;
  header[1] = 0x49;
  header[2] = 0x46;
  header[3] = 0x46;
  view.setUint32(4, riffChunkSize, true);

  // "WAVE"
  header[8] = 0x57;
  header[9] = 0x41;
  header[10] = 0x56;
  header[11] = 0x45;

  // "fmt "
  header[12] = 0x66;
  header[13] = 0x6d;
  header[14] = 0x74;
  header[15] = 0x20;
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, BITS_PER_SAMPLE, true);

  // "data"
  header[36] = 0x64;
  header[37] = 0x61;
  header[38] = 0x74;
  header[39] = 0x61;
  view.setUint32(40, dataChunkSize, true);

  return header;
}

/**
 * Encodes raw signed 16-bit little-endian PCM bytes into a complete WAV buffer.
 */
export function encodeWav(
  pcm16: Uint8Array,
  sampleRate = 16_000,
  channels = 1,
): Uint8Array {
  const dataSize = pcm16.byteLength;
  const header = writeWavHeader(sampleRate, channels, 36 + dataSize, dataSize);
  const output = new Uint8Array(WAV_HEADER_BYTES + dataSize);
  output.set(header, 0);
  output.set(pcm16, WAV_HEADER_BYTES);
  return output;
}

/**
 * Creates a 44-byte streaming WAV header with unknown (0xFFFFFFFF) RIFF/data sizes
 * for piping unbounded raw PCM16 streams into `ffplay -i pipe:0`.
 */
export function createStreamingWavHeader(
  sampleRate = 24_000,
  channels = 1,
): Uint8Array {
  return writeWavHeader(
    sampleRate,
    channels,
    STREAMING_UNKNOWN_SIZE,
    STREAMING_UNKNOWN_SIZE,
  );
}
