import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { DEFAULT_SETTINGS, PROVIDER_PRESETS } from '../src/config/settings.ts';
import {
  MAX_DASHSCOPE_ASR_BODY_BYTES,
  createDashScopeAsrProvider,
  createDashScopeSummarizerProvider,
  createDashScopeTtsProvider,
  normalizeDashScopeBaseUrls,
} from '../src/providers/dashscope.ts';
import {
  createOpenRouterAsrProvider,
  createOpenRouterSummarizerProvider,
  createOpenRouterTtsProvider,
} from '../src/providers/openrouter.ts';
import { checkLocalAsrHealth, createLocalHttpAsrProvider } from '../src/providers/local-http.ts';
import { createNoneSummarizerProvider, createPiSummarizerProvider } from '../src/providers/pi-summarizer.ts';
import { buildProviders } from '../src/providers/registry.ts';
import { ProviderError, sanitizeErrorMessage, secureDownloadAudioStream } from '../src/providers/types.ts';

describe('DashScope & Qwen Token Plan providers', () => {
  it('normalizes Token Plan URLs with or without /compatible-mode/v1 suffix', () => {
    assert.deepEqual(
      normalizeDashScopeBaseUrls('https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1'),
      {
        rootUrl: 'https://token-plan.maas.qianwenaiapi.com',
        chatBaseUrl: 'https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1',
      },
    );
  });

  it('rejects sk-sp- key on dashscope provider and warns non-sk-sp key on qwen-token-plan', () => {
    assert.throws(
      () =>
        buildProviders({
          settings: DEFAULT_SETTINGS,
          env: { DASHSCOPE_API_KEY: 'sk-sp-wrong-provider-key' },
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'auth',
    );

    const tpSettings = {
      ...DEFAULT_SETTINGS,
      asr: { ...DEFAULT_SETTINGS.asr, provider: 'qwen-token-plan' as const },
      summarizer: { ...DEFAULT_SETTINGS.summarizer, provider: 'qwen-token-plan' as const },
      tts: { ...DEFAULT_SETTINGS.tts, provider: 'qwen-token-plan' as const },
    };
    const bundle = buildProviders({
      settings: tpSettings,
      env: { QWEN_TOKEN_PLAN_API_KEY: 'sk-regular-key' },
    });
    assert.ok(bundle.warnings.some((w) => w.includes('sk-sp-')));
  });

  it('rejects unsupported cosyvoice-* / qwen3-tts-* models upfront', () => {
    const badSettings = {
      ...DEFAULT_SETTINGS,
      tts: { ...DEFAULT_SETTINGS.tts, model: 'cosyvoice-v3-flash' },
    };
    assert.throws(
      () =>
        buildProviders({
          settings: badSettings,
          env: { DASHSCOPE_API_KEY: 'sk-standard-valid-key' },
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'protocol_unsupported',
    );
  });

  it('enforces 9.5 MB ASR payload limit locally', async () => {
    const asr = createDashScopeAsrProvider({
      id: 'dashscope',
      apiKey: 'sk-test-key',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: true,
      ttsTimeoutMs: 5000,
    });
    const hugeWav = new Uint8Array(Math.ceil((MAX_DASHSCOPE_ASR_BODY_BYTES * 3) / 4) + 1024);
    await assert.rejects(
      () => asr.transcribe({ wav: hugeWav, durationMs: 180_000 }),
      (err: unknown) => err instanceof ProviderError && err.code === 'payload_too_large',
    );
  });

  it('classifies Token Plan 429 Throttling.AllocationQuota cleanly and disables thinking on summarizer', async () => {
    const capturedBodies: Record<string, unknown>[] = [];
    const sum = createDashScopeSummarizerProvider({
      id: 'qwen-token-plan',
      apiKey: 'sk-sp-secret-key',
      baseUrl: 'https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen3.5-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: false,
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        capturedBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(
          JSON.stringify({
            code: 'Throttling.AllocationQuota',
            message: 'Your token-plan 1-month quota has been exhausted.',
          }),
          { status: 429, headers: { 'Content-Type': 'application/json', 'Retry-After': '12' } },
        );
      },
    });

    await assert.rejects(
      () => sum.summarize({ text: 'hello' }),
      (err: unknown) =>
        err instanceof ProviderError && err.code === 'rate_limited' && err.retryAfterMs === 12_000,
    );
    assert.equal(capturedBodies[0]?.enable_thinking, false);
  });

  it('streams DashScope SSE base64 audio chunks and enforces SSRF guard on URL downloads', async () => {
    const tts = createDashScopeTtsProvider({
      id: 'dashscope',
      apiKey: 'sk-test-secret',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: true,
      ttsTimeoutMs: 5000,
      fetchImpl: async () => {
        const chunk1 = Buffer.from([1, 2, 3]).toString('base64');
        const chunk2 = Buffer.from([4, 5, 6]).toString('base64');
        const sse = `data: ${JSON.stringify({ output: { audio: { data: chunk1 } } })}\n\ndata: ${JSON.stringify({ output: { audio: { data: chunk2 } } })}\n\n`;
        return new Response(sse, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      },
    });

    const stream = await tts.synthesize({ text: '你好', voice: 'longanlingxin', format: 'mp3' });
    const received: Buffer[] = [];
    for await (const chunk of stream.chunks) received.push(Buffer.from(chunk));
    assert.deepEqual([...Buffer.concat(received)], [1, 2, 3, 4, 5, 6]);

    // SSRF guard: rejects HTTP and private IPs, and sends NO Authorization header on valid public HTTPS
    await assert.rejects(
      () =>
        secureDownloadAudioStream('http://example.com/a.mp3', {
          provider: 'dashscope',
          format: 'mp3',
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'ssrf_blocked',
    );

    await assert.rejects(
      () =>
        secureDownloadAudioStream('https://internal.local/a.mp3', {
          provider: 'dashscope',
          format: 'mp3',
          lookupImpl: async () => [{ address: '127.0.0.1', family: 4 }],
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'ssrf_blocked',
    );

    let sawHeaders: RequestInit['headers'];
    const downloaded = await secureDownloadAudioStream('https://cdn.example.com/audio.mp3', {
      provider: 'dashscope',
      format: 'mp3',
      lookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      fetchImpl: async (_url, init) => {
        sawHeaders = init?.headers;
        return new Response(new Uint8Array([9, 8, 7]), { status: 200 });
      },
    });
    assert.equal(sawHeaders, undefined);
    const out: Buffer[] = [];
    for await (const c of downloaded.chunks) out.push(Buffer.from(c));
    assert.deepEqual([...Buffer.concat(out)], [9, 8, 7]);
  });

  it('falls back to preset voice on qwen-token-plan when voice is null/empty, but omits it on dashscope', async () => {
    const capturedBodies: Record<string, unknown>[] = [];
    const makeTts = (id: 'dashscope' | 'qwen-token-plan') =>
      createDashScopeTtsProvider({
        id,
        apiKey: id === 'dashscope' ? 'sk-test-key' : 'sk-sp-test-key',
        baseUrl:
          id === 'dashscope'
            ? 'https://dashscope.aliyuncs.com'
            : 'https://token-plan.maas.qianwenaiapi.com',
        asrModel: 'qwen-audio-3.0-asr-flash',
        asrTimeoutMs: 5000,
        summarizerModel: 'qwen-flash',
        summarizerTimeoutMs: 5000,
        summarizerMaxTokens: 220,
        ttsModel: 'qwen-audio-3.0-tts-plus',
        ttsStreaming: false,
        ttsTimeoutMs: 5000,
        fetchImpl: async (_url, init) => {
          capturedBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
          return new Response(new Uint8Array([1, 2, 3]), {
            status: 200,
            headers: { 'Content-Type': 'audio/mpeg' },
          });
        },
      });

    const tokenPlan = makeTts('qwen-token-plan');
    for (const voice of [null, '', '   '] as const) {
      const stream = await tokenPlan.synthesize({ text: '测试', voice, format: 'mp3' });
      for await (const _chunk of stream.chunks) { /* drain */ }
      const input = capturedBodies.at(-1)?.input as Record<string, unknown>;
      assert.equal(input.voice, PROVIDER_PRESETS['qwen-token-plan'].ttsVoice);
      assert.equal(input.voice, 'longanlingxin');
    }

    // Voice property absent entirely also triggers the fallback.
    const absent = await tokenPlan.synthesize({ text: '测试', format: 'mp3' });
    for await (const _chunk of absent.chunks) { /* drain */ }
    assert.equal((capturedBodies.at(-1)?.input as Record<string, unknown>).voice, 'longanlingxin');

    // Explicit voice still wins over the preset fallback.
    const explicit = await tokenPlan.synthesize({ text: '测试', voice: 'longanhuan_v3.1', format: 'mp3' });
    for await (const _chunk of explicit.chunks) { /* drain */ }
    assert.equal((capturedBodies.at(-1)?.input as Record<string, unknown>).voice, 'longanhuan_v3.1');

    // Plain dashscope keeps the omit-when-unset behavior.
    const dashscope = makeTts('dashscope');
    const omitted = await dashscope.synthesize({ text: '测试', voice: null, format: 'mp3' });
    for await (const _chunk of omitted.chunks) { /* drain */ }
    assert.equal('voice' in (capturedBodies.at(-1)?.input as Record<string, unknown>), false);
  });
});

describe('OpenRouter providers (grounded in EXP-1)', () => {
  it('downgrades verbose_json to json on 400 and maps ASR_RESPONSE_HAVE_NO_WORDS to empty text', async () => {
    const formatsSeen: string[] = [];
    const asr = createOpenRouterAsrProvider({
      apiKey: 'sk-or-test-secret',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: 'custom/whisper-like-no-verbose',
      asrTimeoutMs: 5000,
      summarizerModel: PROVIDER_PRESETS.openrouter.summarizerModel,
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: PROVIDER_PRESETS.openrouter.ttsModel,
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        const form = init?.body as FormData;
        const fmt = String(form.get('response_format'));
        formatsSeen.push(fmt);
        if (fmt === 'verbose_json') {
          return new Response(
            JSON.stringify({
              error: { message: 'The selected model does not support response_format "verbose_json". Use "json" instead.' },
            }),
            { status: 400 },
          );
        }
        return new Response(JSON.stringify({ error: { message: 'HTTP 400: ASR_RESPONSE_HAVE_NO_WORDS' } }), {
          status: 400,
        });
      },
    });

    const result = await asr.transcribe({ wav: new Uint8Array(64), durationMs: 1000, language: 'auto' });
    assert.deepEqual(formatsSeen, ['verbose_json', 'json']);
    assert.equal(result.text, '');
  });

  it('omits null voice on OpenRouter TTS and parses Content-Type PCM rate & channels', async () => {
    let sentBody: Record<string, unknown> = {};
    const tts = createOpenRouterTtsProvider({
      apiKey: 'sk-or-test-secret',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: PROVIDER_PRESETS.openrouter.asrModel,
      asrTimeoutMs: 5000,
      summarizerModel: PROVIDER_PRESETS.openrouter.summarizerModel,
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        sentBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 200,
          headers: { 'Content-Type': 'audio/pcm;rate=24000;channels=1' },
        });
      },
    });

    const stream = await tts.synthesize({ text: '测试', voice: null, format: 'pcm' });
    assert.equal('voice' in sentBody, false);
    assert.equal(stream.format, 'pcm');
    assert.equal(stream.sampleRate, 24_000);
    assert.equal(stream.channels, 1);
  });

  it('retries OpenRouter summarizer without reasoning on 400 and preserves data_collection', async () => {
    const payloads: Record<string, unknown>[] = [];
    const sum = createOpenRouterSummarizerProvider({
      apiKey: 'sk-or-test-secret',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: PROVIDER_PRESETS.openrouter.asrModel,
      asrTimeoutMs: 5000,
      summarizerModel: 'google/gemini-2.5-flash-lite',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 220,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: true,
      ttsModel: PROVIDER_PRESETS.openrouter.ttsModel,
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        payloads.push(body);
        if ('reasoning' in body) {
          return new Response(JSON.stringify({ error: { message: 'Unsupported reasoning parameter' } }), {
            status: 400,
          });
        }
        return new Response(
          JSON.stringify({ choices: [{ message: { content: '测试全部通过。' } }] }),
          { status: 200 },
        );
      },
    });

    const out = await sum.summarize({ text: '12 tests passed' });
    assert.equal(out, '测试全部通过。');
    assert.equal(payloads.length, 2);
    assert.deepEqual(payloads[0]?.provider, { data_collection: 'deny', zdr: true });
    assert.equal('reasoning' in payloads[1]!, false);
  });

  it('sanitizes secrets from error messages and supports pi/none summarizers', async () => {
    const cleaned = sanitizeErrorMessage('Failed Authorization: Bearer sk-or-1234567890abcdef');
    assert.ok(!cleaned.includes('sk-or-1234567890abcdef'));

    const none = createNoneSummarizerProvider(80);
    assert.equal(await none.summarize({ text: '```ts\nconst a = 1;\n```' }), '结果已输出到终端，请查看。');

    const piSum = createPiSummarizerProvider({
      complete: async ({ userText }) => `摘要: ${userText.slice(0, 10)}`,
      timeoutMs: 5000,
      maxTokens: 120,
    });
    assert.equal(await piSum.summarize({ text: 'Build succeeded cleanly' }), '摘要: Build succ');
  });

  it('supports local-http OpenAI-compatible ASR without cloud API keys and checks /health', async () => {
    let seenUrl = '';
    let seenModel = '';
    const asr = createLocalHttpAsrProvider({
      baseUrl: 'http://127.0.0.1:8787/v1',
      model: 'sense-voice-small',
      timeoutMs: 5000,
      fetchImpl: async (url, init) => {
        seenUrl = String(url);
        const form = init?.body as FormData;
        seenModel = String(form.get('model'));
        return new Response(JSON.stringify({ text: '本地转写速度超快' }), { status: 200 });
      },
    });
    const res = await asr.transcribe({ wav: new Uint8Array(64), durationMs: 800, language: 'auto' });
    assert.equal(seenUrl, 'http://127.0.0.1:8787/v1/audio/transcriptions');
    assert.equal(seenModel, 'sense-voice-small');
    assert.equal(res.text, '本地转写速度超快');

    const health = await checkLocalAsrHealth({
      baseUrl: 'http://127.0.0.1:8787/v1',
      fetchImpl: async () =>
        new Response(JSON.stringify({ ok: true, engine: 'sherpa-onnx', model: 'sense-voice-small' }), {
          status: 200,
        }),
    });
    assert.deepEqual(health, {
      ok: true,
      url: 'http://127.0.0.1:8787/v1',
      engine: 'sherpa-onnx',
      model: 'sense-voice-small',
    });

    // Registry allows local-http ASR + none summarizer + openrouter TTS without DASHSCOPE_API_KEY
    const mixed = buildProviders({
      settings: {
        ...DEFAULT_SETTINGS,
        asr: { ...DEFAULT_SETTINGS.asr, provider: 'local-http', model: 'sense-voice-small' },
        summarizer: { ...DEFAULT_SETTINGS.summarizer, provider: 'none' },
        tts: { ...DEFAULT_SETTINGS.tts, provider: 'openrouter', model: PROVIDER_PRESETS.openrouter.ttsModel },
      },
      env: { OPENROUTER_API_KEY: 'sk-or-valid-key' },
    });
    assert.equal(mixed.asr.id, 'local-http');
    assert.equal(mixed.tts.id, 'openrouter');
  });
});
