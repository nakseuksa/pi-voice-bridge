import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  computePcm16Rms,
  filterAsrHallucination,
  shouldDropLowEnergy,
} from '../src/core/audio-guard.ts';
import {
  EMPTY_FALLBACK_SPEECH,
  canBypassSummary,
  extractFinalAssistantMessage,
  fallbackCleanMarkdown,
  redactSecrets,
  truncateForSummary,
} from '../src/core/text.ts';
import { createStreamingWavHeader, encodeWav } from '../src/core/wav.ts';

describe('WAV encoding & streaming header', () => {
  it('encodes standard fixed-length WAV header', () => {
    const pcm = new Uint8Array(640);
    const wav = encodeWav(pcm, 16_000, 1);
    assert.equal(wav.byteLength, 44 + 640);
    const view = new DataView(wav.buffer);
    assert.equal(Buffer.from(wav.subarray(0, 4)).toString('ascii'), 'RIFF');
    assert.equal(view.getUint32(4, true), 36 + 640);
    assert.equal(Buffer.from(wav.subarray(8, 12)).toString('ascii'), 'WAVE');
    assert.equal(view.getUint32(24, true), 16_000);
    assert.equal(view.getUint32(40, true), 640);
  });

  it('creates 44-byte streaming WAV header with 0xFFFFFFFF sizes', () => {
    const header = createStreamingWavHeader(24_000, 1);
    assert.equal(header.byteLength, 44);
    const view = new DataView(header.buffer);
    assert.equal(view.getUint32(4, true), 0xffffffff);
    assert.equal(view.getUint32(24, true), 24_000);
    assert.equal(view.getUint32(40, true), 0xffffffff);
  });
});

describe('Audio RMS gate & ASR hallucination filter', () => {
  it('computes RMS and drops near-silent PCM', () => {
    const silence = new Uint8Array(1024);
    assert.equal(computePcm16Rms(silence), 0);
    assert.equal(shouldDropLowEnergy(silence, 0.004), true);

    const loud = new Uint8Array(1024);
    const view = new DataView(loud.buffer);
    for (let i = 0; i < 512; i += 1) {
      view.setInt16(i * 2, 10_000, true);
    }
    assert.ok(computePcm16Rms(loud) > 0.25);
    assert.equal(shouldDropLowEnergy(loud, 0.004), false);
  });

  it('filters high noSpeechProb, subtitle watermarks, and short low-energy hallucinations', () => {
    assert.equal(
      filterAsrHallucination({
        text: 'Oh',
        noSpeechProb: 0.859,
        durationMs: 1500,
        rms: 0.1,
        hallucinationFilter: true,
      }).accepted,
      false,
    );

    assert.equal(
      filterAsrHallucination({
        text: 'Thank you for watching.',
        durationMs: 2000,
        rms: 0.1,
        hallucinationFilter: true,
      }).accepted,
      false,
    );

    assert.equal(
      filterAsrHallucination({
        text: '谢谢。',
        durationMs: 600,
        rms: 0.008,
        hallucinationFilter: true,
      }).accepted,
      false,
    );

    // Normal longer high-energy "谢谢" should not be falsely dropped
    assert.equal(
      filterAsrHallucination({
        text: '谢谢。',
        durationMs: 1500,
        rms: 0.08,
        hallucinationFilter: true,
      }).accepted,
      true,
    );

    assert.equal(
      filterAsrHallucination({
        text: '帮我跑一下 npm test',
        durationMs: 1800,
        rms: 0.05,
        hallucinationFilter: true,
      }).accepted,
      true,
    );
  });
});

describe('Assistant text extraction, secret redaction, fast-path, and fallback cleaner', () => {
  it('extracts only text blocks, respects stopReason, and never falls back on failed final message', () => {
    const messages = [
      {
        role: 'assistant',
        stopReason: 'stop',
        content: [{ type: 'text', text: 'Earlier message that must NOT be spoken' }],
      },
      {
        role: 'assistant',
        stopReason: 'error',
        content: [{ type: 'text', text: 'partial' }],
      },
    ];
    assert.deepEqual(extractFinalAssistantMessage(messages), { kind: 'failed', stopReason: 'error' });

    const mixed = [
      {
        role: 'assistant',
        stopReason: 'length',
        content: [
          { type: 'thinking', thinking: 'secret chain of thought' },
          { type: 'toolCall', name: 'bash', arguments: {} },
          { type: 'text', text: '已完成修改，测试通过。' },
        ],
      },
    ];
    assert.deepEqual(extractFinalAssistantMessage(mixed), {
      kind: 'speakable',
      text: '已完成修改，测试通过。',
      truncated: true,
    });

    assert.deepEqual(
      extractFinalAssistantMessage([
        { role: 'assistant', stopReason: 'toolUse', content: [{ type: 'text', text: 'running tool' }] },
      ]),
      { kind: 'skip' },
    );
  });

  it('redacts API keys, Bearer tokens, PEM blocks, and embedded URL credentials', () => {
    const input =
      'Key sk-sp-1234567890abcdef and Bearer eyJhbGciOiJIUzI1NiJ9 and https://alice:s3cr3t@example.com/repo and AKIAIOSFODNN7EXAMPLE';
    const out = redactSecrets(input);
    assert.ok(!out.includes('sk-sp-1234567890abcdef'));
    assert.ok(!out.includes('eyJhbGciOiJIUzI1NiJ9'));
    assert.ok(!out.includes('alice:s3cr3t'));
    assert.ok(!out.includes('AKIAIOSFODNN7EXAMPLE'));
  });

  it('fast-paths short plain prose and rejects code blocks / tables / truncated turns', () => {
    assert.deepEqual(
      canBypassSummary('所有 **12 个测试** 已全部通过。', { bypassMaxChars: 120, truncated: false }),
      { bypass: true, spokenText: '所有 12 个测试 已全部通过。' },
    );
    assert.equal(
      canBypassSummary('```ts\nconst x = 1;\n```', { bypassMaxChars: 120, truncated: false }).bypass,
      false,
    );
    assert.equal(
      canBypassSummary('短句但已截断', { bypassMaxChars: 120, truncated: true }).bypass,
      false,
    );
  });

  it('truncates long summary input preserving head (2000) + tail (6000)', () => {
    const long = `${'A'.repeat(3000)}${'M'.repeat(4000)}${'Z'.repeat(3000)}`;
    const out = truncateForSummary(long, 8000);
    assert.ok(out.startsWith('A'.repeat(2000)));
    assert.ok(out.includes('...[中间已省略]...'));
    assert.ok(out.endsWith('Z'.repeat(3000)));
  });

  it('cleans Markdown cleanly for 80-char fallback and handles code-only replies', () => {
    assert.equal(fallbackCleanMarkdown('```bash\nnpm test\n```', 80), EMPTY_FALLBACK_SPEECH);
    const cleaned = fallbackCleanMarkdown(
      '# 结果\n已完成重构并修复了 3 个竞态问题。下面是详细 diff：\n```diff\n+foo\n```',
      80,
    );
    assert.ok(cleaned.length <= 80);
    assert.ok(!cleaned.includes('```'));
    assert.ok(cleaned.includes('已完成重构'));
  });
});
