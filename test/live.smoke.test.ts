import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { PROVIDER_PRESETS } from '../src/config/settings.ts';
import { encodeWav } from '../src/core/wav.ts';
import {
  createOpenRouterAsrProvider,
  createOpenRouterSummarizerProvider,
  createOpenRouterTtsProvider,
} from '../src/providers/openrouter.ts';

const LIVE = process.env.PI_VOICE_LIVE_TEST === '1';

describe('Live cloud API smoke tests (opt-in via PI_VOICE_LIVE_TEST=1)', { skip: !LIVE }, () => {
  it('verifies OpenRouter summarizer and TTS streaming when OPENROUTER_API_KEY is exported', async () => {
    const apiKey = process.env.OPENROUTER_API_KEY?.trim();
    if (!apiKey) return;

    const cfg = {
      apiKey,
      baseUrl: process.env.OPENROUTER_BASE_URL?.trim() || 'https://openrouter.ai/api/v1',
      asrModel: PROVIDER_PRESETS.openrouter.asrModel,
      asrTimeoutMs: 20_000,
      summarizerModel: PROVIDER_PRESETS.openrouter.summarizerModel,
      summarizerTimeoutMs: 10_000,
      summarizerMaxTokens: 120,
      disableReasoning: true,
      dataCollection: 'deny' as const,
      zdr: false,
      ttsModel: PROVIDER_PRESETS.openrouter.ttsModel,
      ttsTimeoutMs: 20_000,
    };

    const sum = createOpenRouterSummarizerProvider(cfg);
    const summary = await sum.summarize({ text: '已完成全部单元测试，共 25 个用例全部通过。' });
    assert.ok(summary.length > 0);

    const tts = createOpenRouterTtsProvider(cfg);
    const stream = await tts.synthesize({
      text: summary,
      voice: PROVIDER_PRESETS.openrouter.ttsVoice,
      format: 'pcm',
    });
    let totalBytes = 0;
    for await (const chunk of stream.chunks) totalBytes += chunk.byteLength;
    assert.ok(totalBytes > 1000);
    assert.equal(stream.sampleRate, 24_000);

    const asr = createOpenRouterAsrProvider(cfg);
    const silentWav = encodeWav(new Uint8Array(16_000 * 2), 16_000, 1);
    const res = await asr.transcribe({ wav: silentWav, durationMs: 1000, language: 'auto' });
    assert.equal(typeof res.text, 'string');
  });
});
