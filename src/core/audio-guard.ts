export interface AsrQualityInput {
  readonly text: string;
  readonly noSpeechProb?: number;
  readonly durationMs: number;
  readonly rms: number;
  readonly hallucinationFilter: boolean;
}

export interface AsrQualityDecision {
  readonly accepted: boolean;
  readonly text: string;
  readonly reason?: string;
}

export const NO_SPEECH_PROB_LIMIT = 0.85;

const EXACT_HALLUCINATIONS = new Set([
  '谢谢观看',
  '感谢观看',
  '感谢收看',
  '谢谢收看',
  '请不吝点赞订阅转发打赏支持明镜与点点栏目',
  'thank you for watching',
  'thanks for watching',
  'thank you for listening',
  'thanks for listening',
  'please subscribe',
  'subtitles by the amara.org community',
  'mbc 뉴스',
  '시청해 주셔서 감사합니다',
  'ご視聴ありがとうございました',
]);

const PREFIX_HALLUCINATIONS: readonly RegExp[] = [
  /^字幕由.{0,30}(提供|制作)/,
  /^由.{0,20}字幕组/,
  /^subtitles by\b/i,
  /^captioned by\b/i,
  /^transcribed by\b/i,
];

const SHORT_POLITE_HALLUCINATIONS = new Set([
  'thank you',
  'thanks',
  '谢谢',
  '谢谢你',
  'bye',
  'oh',
  'you',
]);

/**
 * Computes normalized [0, 1] RMS energy over signed 16-bit little-endian PCM bytes.
 */
export function computePcm16Rms(pcm16: Uint8Array): number {
  const sampleCount = Math.floor(pcm16.byteLength / 2);
  if (sampleCount === 0) return 0;

  const view = new DataView(pcm16.buffer, pcm16.byteOffset, sampleCount * 2);
  let sumSquares = 0;
  for (let i = 0; i < sampleCount; i += 1) {
    const sample = view.getInt16(i * 2, true) / 32_768;
    sumSquares += sample * sample;
  }
  return Math.sqrt(sumSquares / sampleCount);
}

export function shouldDropLowEnergy(pcm16: Uint8Array, minRmsThreshold: number): boolean {
  if (minRmsThreshold <= 0) return false;
  return computePcm16Rms(pcm16) < minRmsThreshold;
}

function normalizePhrase(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[。，、！？!?,.;:~～…"'"'（）()【】[\]]+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function filterAsrHallucination(input: AsrQualityInput): AsrQualityDecision {
  const trimmed = input.text.trim();
  if (!trimmed) {
    return { accepted: false, text: '', reason: 'empty' };
  }

  if (input.noSpeechProb !== undefined && input.noSpeechProb > NO_SPEECH_PROB_LIMIT) {
    return { accepted: false, text: '', reason: 'high_no_speech_prob' };
  }

  if (!input.hallucinationFilter) {
    return { accepted: true, text: trimmed };
  }

  const normalized = normalizePhrase(trimmed);
  if (!normalized) {
    return { accepted: false, text: '', reason: 'punctuation_only' };
  }

  if (EXACT_HALLUCINATIONS.has(normalized)) {
    return { accepted: false, text: '', reason: 'known_watermark' };
  }

  if (PREFIX_HALLUCINATIONS.some((re) => re.test(trimmed))) {
    return { accepted: false, text: '', reason: 'subtitle_prefix' };
  }

  if (
    SHORT_POLITE_HALLUCINATIONS.has(normalized) &&
    (input.durationMs < 1200 || input.rms < 0.015)
  ) {
    return { accepted: false, text: '', reason: 'short_low_energy_hallucination' };
  }

  return { accepted: true, text: trimmed };
}
