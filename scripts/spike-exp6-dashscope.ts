/**
 * EXP-6: DashScope & Qwen Token Plan live protocol probe.
 *
 * Tests whichever keys are exported in the shell:
 *   export DASHSCOPE_API_KEY="sk-..."
 *   export QWEN_TOKEN_PLAN_API_KEY="sk-sp-..."
 * Optional overrides:
 *   export DASHSCOPE_BASE_URL="https://dashscope.aliyuncs.com"
 *   export QWEN_TOKEN_PLAN_BASE_URL="https://token-plan.cn-beijing.maas.aliyuncs.com"
 *   export SPIKE_WAV_PATH="/path/to/2s-speech.wav"
 *
 * Usage:
 *   npm run spike:exp6
 */
import { readFile } from 'node:fs/promises';
import { generateTestWav, writeFixtureJson } from './spike-helpers.ts';

interface TargetEnv {
  readonly id: 'dashscope' | 'qwen-token-plan';
  readonly apiKey: string;
  readonly rootUrl: string;
  readonly chatBaseUrl: string;
}

function normalizeBaseUrls(raw: string): { readonly rootUrl: string; readonly chatBaseUrl: string } {
  const trimmed = raw.replace(/\/+$/, '');
  if (trimmed.endsWith('/compatible-mode/v1')) {
    return {
      rootUrl: trimmed.slice(0, -'/compatible-mode/v1'.length),
      chatBaseUrl: trimmed,
    };
  }
  if (trimmed.endsWith('/v1')) {
    return {
      rootUrl: trimmed.slice(0, -'/v1'.length),
      chatBaseUrl: trimmed,
    };
  }
  return {
    rootUrl: trimmed,
    chatBaseUrl: `${trimmed}/compatible-mode/v1`,
  };
}

const targets: TargetEnv[] = [];
if (process.env.DASHSCOPE_API_KEY?.trim()) {
  const urls = normalizeBaseUrls(
    process.env.DASHSCOPE_BASE_URL?.trim() || 'https://dashscope.aliyuncs.com',
  );
  targets.push({
    id: 'dashscope',
    apiKey: process.env.DASHSCOPE_API_KEY.trim(),
    ...urls,
  });
}
if (process.env.QWEN_TOKEN_PLAN_API_KEY?.trim()) {
  const urls = normalizeBaseUrls(
    process.env.QWEN_TOKEN_PLAN_BASE_URL?.trim() || 'https://token-plan.maas.qianwenaiapi.com',
  );
  targets.push({
    id: 'qwen-token-plan',
    apiKey: process.env.QWEN_TOKEN_PLAN_API_KEY.trim(),
    ...urls,
  });
}

if (targets.length === 0) {
  console.error('Export at least one of DASHSCOPE_API_KEY or QWEN_TOKEN_PLAN_API_KEY.');
  process.exit(1);
}

async function loadWav(): Promise<Uint8Array> {
  if (process.env.SPIKE_WAV_PATH) {
    return new Uint8Array(await readFile(process.env.SPIKE_WAV_PATH));
  }
  return generateTestWav(1500);
}

async function readPreview(res: Response): Promise<unknown> {
  const ct = res.headers.get('content-type') ?? '';
  if (ct.includes('audio/') || ct.includes('octet-stream')) {
    const buf = new Uint8Array(await res.arrayBuffer());
    return { binaryBytes: buf.byteLength, firstBytesHex: Buffer.from(buf.subarray(0, 16)).toString('hex') };
  }
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return text.slice(0, 1200);
  }
}

async function safeFetchProbe(
  url: string,
  init: RequestInit,
  timeoutMs = 20_000,
): Promise<Record<string, unknown>> {
  try {
    const res = await fetch(url, { ...init, signal: AbortSignal.timeout(timeoutMs) });
    return {
      url,
      status: res.status,
      contentType: res.headers.get('content-type'),
      body: await readPreview(res),
    };
  } catch (err) {
    return {
      url,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

async function probeTarget(target: TargetEnv, wav: Uint8Array): Promise<Record<string, unknown>> {
  const dataUrl = `data:audio/wav;base64,${Buffer.from(wav).toString('base64')}`;
  const out: Record<string, unknown> = {
    id: target.id,
    rootUrl: target.rootUrl,
    chatBaseUrl: target.chatBaseUrl,
  };

  // 1a. ASR payload shape A & B on native DashScope endpoint
  for (const [label, content] of [
    ['asr_audio_field', [{ audio: dataUrl }]],
    ['asr_input_audio_field', [{ type: 'input_audio', input_audio: { data: dataUrl } }]],
  ] as const) {
    out[label] = await safeFetchProbe(
      `${target.rootUrl}/api/v1/services/aigc/multimodal-generation/generation`,
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${target.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: process.env.SPIKE_QWEN_ASR_MODEL?.trim() || 'qwen-audio-3.0-asr-flash',
          input: {
            messages: [{ role: 'user', content }],
          },
        }),
      },
    );
  }

  // 2. TTS SpeechSynthesizer (non-SSE & SSE, testing candidate voices)
  const ttsModel = process.env.SPIKE_QWEN_TTS_MODEL?.trim() || 'qwen-audio-3.0-tts-plus';
  for (const voice of ['longanlingxin', 'longanhuan_v3.1', 'longanhuan_v3.6'] as const) {
    out[`tts_plain_${voice}`] = {
      model: ttsModel,
      ...(await safeFetchProbe(`${target.rootUrl}/api/v1/services/audio/tts/SpeechSynthesizer`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${target.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: ttsModel,
          input: {
            text: '测试语音合成连通性。',
            voice,
            format: 'mp3',
          },
        }),
      })),
    };
  }

  // 2b. TTS with X-DashScope-SSE: enable
  out.tts_sse = {
    model: ttsModel,
    ...(await safeFetchProbe(`${target.rootUrl}/api/v1/services/audio/tts/SpeechSynthesizer`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${target.apiKey}`,
        'Content-Type': 'application/json',
        'X-DashScope-SSE': 'enable',
      },
      body: JSON.stringify({
        model: ttsModel,
        input: {
          text: '测试流式语音合成。',
          voice: 'longanlingxin',
          format: 'mp3',
        },
      }),
    })),
  };

  // 3. Summarizer chat/completions with enable_thinking: false
  const sumModel = process.env.SPIKE_QWEN_SUM_MODEL?.trim() || 'qwen-flash';
  out.summarizer = {
    model: sumModel,
    ...(await safeFetchProbe(
      `${target.chatBaseUrl}/chat/completions`,
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${target.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: sumModel,
          max_tokens: 120,
          enable_thinking: false,
          messages: [
            { role: 'system', content: '用1句简洁中文口语总结以下内容。' },
            { role: 'user', content: '已完成 12 个单元测试，全部通过，耗时 0.8 秒。' },
          ],
        }),
      },
      15_000,
    )),
  };

  return out;
}

async function main(): Promise<void> {
  const wav = await loadWav();
  const report: Record<string, unknown> = {
    probe: 'EXP-6',
    testedAt: new Date().toISOString(),
    results: [],
  };

  const results: Record<string, unknown>[] = [];
  for (const target of targets) {
    results.push(await probeTarget(target, wav));
  }
  report.results = results;

  await writeFixtureJson('test/fixtures/exp6-dashscope.json', report);
  console.log(JSON.stringify(report, null, 2));
  console.log('\nSaved sanitized output to test/fixtures/exp6-dashscope.json');
}

await main();
