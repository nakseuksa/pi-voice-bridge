/**
 * EXP-1: OpenRouter live audio + summarizer protocol probe.
 *
 * Requires:
 *   export OPENROUTER_API_KEY="sk-or-..."
 * Optional:
 *   export OPENROUTER_BASE_URL="https://openrouter.ai/api/v1"
 *   export SPIKE_WAV_PATH="/path/to/2s-speech.wav"
 *   export SPIKE_ASR_MODEL="openai/whisper-1"
 *   export SPIKE_TTS_MODEL="openai/tts-1"
 *   export SPIKE_SUM_MODEL="google/gemini-2.5-flash-lite"
 *
 * Usage:
 *   npm run spike:exp1
 */
import { readFile } from 'node:fs/promises';
import { generateTestWav, writeFixtureJson } from './spike-helpers.ts';

const apiKey = process.env.OPENROUTER_API_KEY?.trim();
if (!apiKey) {
  console.error('Missing OPENROUTER_API_KEY in environment.');
  process.exit(1);
}

const baseUrl = (process.env.OPENROUTER_BASE_URL?.trim() || 'https://openrouter.ai/api/v1').replace(/\/+$/, '');
const asrModel = process.env.SPIKE_ASR_MODEL?.trim() || 'openai/whisper-1';
const ttsModel = process.env.SPIKE_TTS_MODEL?.trim() || 'qwen/qwen-audio-3.1-tts-flash';
const ttsVoice = process.env.SPIKE_TTS_VOICE?.trim() || '';
const sumModel = process.env.SPIKE_SUM_MODEL?.trim() || 'google/gemini-2.5-flash-lite';

async function loadWav(): Promise<Uint8Array> {
  if (process.env.SPIKE_WAV_PATH) {
    return new Uint8Array(await readFile(process.env.SPIKE_WAV_PATH));
  }
  return generateTestWav(1500);
}

async function safeJson(res: Response): Promise<unknown> {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return text.slice(0, 600);
  }
}

async function main(): Promise<void> {
  const wav = await loadWav();
  const report: Record<string, unknown> = {
    probe: 'EXP-1',
    baseUrl,
    testedAt: new Date().toISOString(),
  };

  // 1. Model discovery catalogs
  let detectedVoice = ttsVoice;
  for (const [key, path] of [
    ['transcriptionModels', '/audio/transcriptions/models'],
    ['speechModels', '/audio/speech/models'],
  ] as const) {
    const res = await fetch(`${baseUrl}${path}`, {
      headers: { Authorization: `Bearer ${apiKey}` },
      signal: AbortSignal.timeout(15_000),
    });
    const body = await safeJson(res);
    const items =
      typeof body === 'object' && body !== null && 'data' in body && Array.isArray((body as { data: unknown }).data)
        ? (body as { data: Record<string, unknown>[] }).data
        : null;
    if (key === 'speechModels' && items) {
      const matched = items.find((m) => m.id === ttsModel);
      report.selectedSpeechModelMeta = matched ?? null;
      if (!detectedVoice && matched) {
        const outMods = Array.isArray(matched.output_modalities)
          ? (matched.output_modalities as Record<string, unknown>[])
          : [];
        const speechMod = outMods.find((m) => m.type === 'speech');
        const params = speechMod?.supported_parameters as Record<string, unknown> | undefined;
        const voiceParam = params?.voice as { values?: unknown[] } | undefined;
        if (Array.isArray(voiceParam?.values) && typeof voiceParam.values[0] === 'string') {
          detectedVoice = voiceParam.values[0];
        }
      }
    }
    report[key] = {
      status: res.status,
      sample: items ? items.map((m) => m.id).slice(0, 25) : body,
    };
  }

  // 2a. ASR via multipart/form-data (+ verbose_json test)
  {
    const form = new FormData();
    form.append('model', asrModel);
    form.append('response_format', 'verbose_json');
    form.append('file', new Blob([wav], { type: 'audio/wav' }), 'probe.wav');

    const res = await fetch(`${baseUrl}/audio/transcriptions`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${apiKey}` },
      body: form,
      signal: AbortSignal.timeout(20_000),
    });
    report.asrMultipartVerbose = {
      model: asrModel,
      status: res.status,
      contentType: res.headers.get('content-type'),
      body: await safeJson(res),
    };
  }

  // 2b. ASR via JSON input_audio (+ provider.data_collection check)
  {
    const res = await fetch(`${baseUrl}/audio/transcriptions`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: asrModel,
        input_audio: {
          data: Buffer.from(wav).toString('base64'),
          format: 'wav',
        },
        provider: { data_collection: 'deny' },
      }),
      signal: AbortSignal.timeout(20_000),
    });
    report.asrJsonWithPrivacy = {
      model: asrModel,
      status: res.status,
      contentType: res.headers.get('content-type'),
      body: await safeJson(res),
    };
  }

  // 3. TTS streaming headers for mp3 & pcm
  for (const format of ['mp3', 'pcm'] as const) {
    const ttsPayload: Record<string, unknown> = {
      model: ttsModel,
      input: '测试语音合成连通性。',
      response_format: format,
    };
    if (detectedVoice) ttsPayload.voice = detectedVoice;
    const res = await fetch(`${baseUrl}/audio/speech`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(ttsPayload),
      signal: AbortSignal.timeout(20_000),
    });
    const contentType = res.headers.get('content-type');
    if (res.ok) {
      const bytes = new Uint8Array(await res.arrayBuffer());
      report[`tts_${format}`] = {
        model: ttsModel,
        voice: detectedVoice || null,
        status: res.status,
        contentType,
        byteLength: bytes.byteLength,
        firstBytesHex: Buffer.from(bytes.subarray(0, 16)).toString('hex'),
      };
    } else {
      report[`tts_${format}`] = {
        model: ttsModel,
        voice: detectedVoice || null,
        status: res.status,
        contentType,
        body: await safeJson(res),
      };
    }
  }

  // 4. Summarizer with reasoning: { effort: 'none' } and privacy routing
  {
    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: sumModel,
        max_tokens: 120,
        reasoning: { effort: 'none' },
        provider: { data_collection: 'deny' },
        messages: [
          { role: 'system', content: '用1句简洁中文口语总结以下内容。' },
          { role: 'user', content: '已完成 12 个单元测试，全部通过，耗时 0.8 秒。' },
        ],
      }),
      signal: AbortSignal.timeout(15_000),
    });
    report.summarizer = {
      model: sumModel,
      status: res.status,
      body: await safeJson(res),
    };
  }

  await writeFixtureJson('test/fixtures/exp1-openrouter.json', report);
  console.log(JSON.stringify(report, null, 2));
  console.log('\nSaved sanitized output to test/fixtures/exp1-openrouter.json');
}

await main();
