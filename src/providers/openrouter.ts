import { createHash } from 'node:crypto';
import { buildSummarySystemPrompt } from '../config/prompts.ts';
import type { OpenRouterDataCollection } from '../config/settings.ts';
import {
  ProviderError,
  classifyHttpError,
  combineSignals,
  fetchWithHeaderTimeout,
  responseToAsyncChunks,
  wrapFetchError,
  type AsrProvider,
  type AsrRequest,
  type AsrResult,
  type FetchLike,
  type SummarizeRequest,
  type SummarizerProvider,
  type TtsProvider,
  type TtsRequest,
} from './types.ts';

export interface OpenRouterClientConfig {
  readonly apiKey: string;
  readonly baseUrl: string;
  readonly asrModel: string;
  readonly asrTimeoutMs: number;
  readonly summarizerModel: string;
  readonly summarizerTimeoutMs: number;
  readonly summarizerMaxTokens: number;
  readonly disableReasoning: boolean;
  readonly dataCollection: OpenRouterDataCollection;
  readonly zdr: boolean;
  readonly ttsModel: string;
  readonly ttsTimeoutMs: number;
  readonly fetchImpl?: FetchLike;
}

export interface OpenRouterSpeechModelInfo {
  readonly id: string;
  readonly name?: string;
  readonly voices: readonly string[];
  readonly formats: readonly string[];
}

export interface OpenRouterAudioCatalog {
  readonly transcriptionModels: readonly string[];
  readonly speechModels: readonly OpenRouterSpeechModelInfo[];
}

const DEFAULT_PCM_RATE_BY_MODEL_PREFIX: readonly [string, number][] = [
  ['qwen/', 24_000],
  ['openai/', 24_000],
  ['google/', 24_000],
  ['elevenlabs/', 24_000],
  ['fish-audio/', 24_000],
  ['bytedance-seed/', 24_000],
];

function parsePcmHeaderParams(
  contentType: string | null,
  model: string,
): { readonly sampleRate: number; readonly channels: number } {
  let sampleRate: number | undefined;
  let channels = 1;
  if (contentType) {
    const rateMatch = contentType.match(/rate=(\d+)/i);
    if (rateMatch?.[1]) sampleRate = Number(rateMatch[1]);
    const chMatch = contentType.match(/channels=(\d+)/i);
    if (chMatch?.[1]) channels = Number(chMatch[1]);
  }
  if (!sampleRate || !Number.isFinite(sampleRate)) {
    const lower = model.toLowerCase();
    const matched = DEFAULT_PCM_RATE_BY_MODEL_PREFIX.find(([prefix]) => lower.startsWith(prefix));
    sampleRate = matched ? matched[1] : 24_000;
  }
  return { sampleRate, channels };
}

function modelLikelySupportsVerboseJson(model: string): boolean {
  return /whisper/i.test(model);
}

function parseOpenRouterAsrJson(payload: unknown, durationMs: number): AsrResult {
  if (typeof payload !== 'object' || payload === null) {
    return { text: '', durationMs };
  }
  const obj = payload as Record<string, unknown>;
  const text = typeof obj.text === 'string' ? obj.text.trim() : '';
  const language = typeof obj.language === 'string' ? obj.language : undefined;

  let noSpeechProb: number | undefined;
  if (Array.isArray(obj.segments) && obj.segments.length > 0) {
    const probs = obj.segments
      .map((seg) => (typeof seg === 'object' && seg !== null ? (seg as { no_speech_prob?: unknown }).no_speech_prob : undefined))
      .filter((p): p is number => typeof p === 'number' && Number.isFinite(p));
    if (probs.length > 0) {
      noSpeechProb = probs.reduce((acc, p) => acc + p, 0) / probs.length;
    }
  }

  return {
    text,
    durationMs,
    ...(language !== undefined ? { language } : {}),
    ...(noSpeechProb !== undefined ? { noSpeechProb } : {}),
  };
}

export function createOpenRouterAsrProvider(config: OpenRouterClientConfig): AsrProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const baseUrl = config.baseUrl.replace(/\/+$/, '');

  async function sendMultipart(
    request: AsrRequest,
    responseFormat: 'verbose_json' | 'json',
    signal: AbortSignal,
  ): Promise<{ readonly res: Response; readonly bodyText: string }> {
    const form = new FormData();
    form.append('model', config.asrModel);
    form.append('response_format', responseFormat);
    if (request.language && request.language !== 'auto') {
      form.append('language', request.language);
    }
    const wavBytes = new Uint8Array(request.wav.byteLength);
    wavBytes.set(request.wav);
    form.append('file', new Blob([wavBytes], { type: 'audio/wav' }), 'utterance.wav');

    let res: Response;
    let bodyText: string;
    try {
      res = await fetchImpl(`${baseUrl}/audio/transcriptions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${config.apiKey}`,
        },
        body: form,
        signal,
      });
      bodyText = await res.text();
    } catch (err) {
      throw wrapFetchError('openrouter', err, request.signal);
    }

    return { res, bodyText };
  }

  return {
    id: 'openrouter',
    async transcribe(request: AsrRequest): Promise<AsrResult> {
      // Share a single timeout budget across the initial attempt and any 400 fallback retry
      const signal = combineSignals(request.signal, config.asrTimeoutMs);
      const initialFormat = modelLikelySupportsVerboseJson(config.asrModel) ? 'verbose_json' : 'json';
      let attempt = await sendMultipart(request, initialFormat, signal);

      // EXP-1 finding: non-Whisper models reject verbose_json with HTTP 400 -> retry with json
      if (
        !attempt.res.ok &&
        attempt.res.status === 400 &&
        initialFormat === 'verbose_json' &&
        /verbose_json/i.test(attempt.bodyText)
      ) {
        attempt = await sendMultipart(request, 'json', signal);
      }

      if (!attempt.res.ok) {
        // EXP-1 finding: Qwen ASR on OpenRouter returns HTTP 400 ASR_RESPONSE_HAVE_NO_WORDS for non-speech audio
        if (attempt.res.status === 400 && attempt.bodyText.includes('ASR_RESPONSE_HAVE_NO_WORDS')) {
          return { text: '', durationMs: request.durationMs };
        }
        throw classifyHttpError(
          'openrouter',
          attempt.res.status,
          attempt.bodyText,
          attempt.res.headers.get('retry-after'),
        );
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(attempt.bodyText);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: 'openrouter',
          message: 'OpenRouter ASR returned invalid JSON.',
        });
      }

      return parseOpenRouterAsrJson(parsed, request.durationMs);
    },
  };
}

export function createOpenRouterSummarizerProvider(
  config: OpenRouterClientConfig,
): SummarizerProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const baseUrl = config.baseUrl.replace(/\/+$/, '');

  async function callChat(
    request: SummarizeRequest,
    includeReasoningField: boolean,
    signal: AbortSignal,
  ): Promise<{ readonly res: Response; readonly bodyText: string }> {
    const systemPrompt = buildSummarySystemPrompt({
      ...(request.styleInstructions !== undefined ? { styleInstructions: request.styleInstructions } : {}),
      ...(request.maxSentences !== undefined ? { maxSentences: request.maxSentences } : {}),
      ...(request.truncatedNotice !== undefined ? { truncatedNotice: request.truncatedNotice } : {}),
    });

    // Note: OpenRouter provider.data_collection / zdr routing is applied on /chat/completions (summarizer only).
    const providerRouting: Record<string, unknown> = {
      data_collection: config.dataCollection,
    };
    if (config.zdr) providerRouting.zdr = true;

    const payload: Record<string, unknown> = {
      model: config.summarizerModel,
      max_tokens: request.maxTokens ?? config.summarizerMaxTokens,
      provider: providerRouting,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: request.text },
      ],
    };
    if (includeReasoningField) {
      payload.reasoning = { effort: 'none' };
    }

    let res: Response;
    let bodyText: string;
    try {
      res = await fetchImpl(`${baseUrl}/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${config.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
        signal,
      });
      bodyText = await res.text();
    } catch (err) {
      throw wrapFetchError('openrouter', err, request.signal);
    }

    return { res, bodyText };
  }

  return {
    id: 'openrouter',
    async summarize(request: SummarizeRequest): Promise<string> {
      // Share a single timeout budget across the initial attempt and any 400 fallback retry
      const signal = combineSignals(request.signal, config.summarizerTimeoutMs);
      let attempt = await callChat(request, config.disableReasoning, signal);

      // Retry once without reasoning parameter if upstream rejects it with 400
      if (
        !attempt.res.ok &&
        attempt.res.status === 400 &&
        config.disableReasoning &&
        /reasoning/i.test(attempt.bodyText)
      ) {
        attempt = await callChat(request, false, signal);
      }

      if (!attempt.res.ok) {
        throw classifyHttpError(
          'openrouter',
          attempt.res.status,
          attempt.bodyText,
          attempt.res.headers.get('retry-after'),
        );
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(attempt.bodyText);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: 'openrouter',
          message: 'OpenRouter summarizer returned invalid JSON.',
        });
      }

      const choices = (parsed as { choices?: { message?: { content?: unknown } }[] }).choices;
      const content = choices?.[0]?.message?.content;
      return typeof content === 'string' ? content.trim() : '';
    },
  };
}

export function createOpenRouterTtsProvider(config: OpenRouterClientConfig): TtsProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const baseUrl = config.baseUrl.replace(/\/+$/, '');

  return {
    id: 'openrouter',
    async synthesize(request: TtsRequest) {
      const payload: Record<string, unknown> = {
        model: config.ttsModel,
        input: request.text,
        response_format: request.format,
      };
      // Strictly omit `voice` when null/undefined/empty (never send literal "default")
      if (request.voice && request.voice.trim().length > 0) {
        payload.voice = request.voice.trim();
      }
      if (request.speed !== undefined) {
        payload.speed = request.speed;
      }

      let res: Response;
      try {
        res = await fetchWithHeaderTimeout(
          fetchImpl,
          `${baseUrl}/audio/speech`,
          {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${config.apiKey}`,
              'Content-Type': 'application/json',
            },
            body: JSON.stringify(payload),
          },
          request.signal,
          config.ttsTimeoutMs,
        );
      } catch (err) {
        throw wrapFetchError('openrouter', err, request.signal);
      }

      if (!res.ok) {
        const bodyText = await res.text().catch(() => '');
        throw classifyHttpError('openrouter', res.status, bodyText, res.headers.get('retry-after'));
      }

      const chunkOpts = {
        idleTimeoutMs: config.ttsTimeoutMs,
        provider: 'openrouter' as const,
        ...(request.signal ? { signal: request.signal } : {}),
      };

      if (request.format === 'pcm') {
        const { sampleRate, channels } = parsePcmHeaderParams(
          res.headers.get('content-type'),
          config.ttsModel,
        );
        return {
          format: 'pcm' as const,
          sampleRate,
          channels,
          chunks: responseToAsyncChunks(res, chunkOpts),
        };
      }

      return {
        format: request.format,
        chunks: responseToAsyncChunks(res, chunkOpts),
      };
    },
  };
}

const catalogCache = new Map<string, { readonly expiresAt: number; readonly catalog: OpenRouterAudioCatalog }>();

/**
 * On-demand cached model catalog lookup used by `/voice settings` and `/voice doctor`.
 * Never called during extension startup.
 */
export async function fetchOpenRouterAudioCatalog(options: {
  readonly apiKey: string;
  readonly baseUrl: string;
  readonly fetchImpl?: FetchLike;
  readonly forceRefresh?: boolean;
  readonly signal?: AbortSignal;
}): Promise<OpenRouterAudioCatalog> {
  const baseUrl = options.baseUrl.replace(/\/+$/, '');
  const keyFingerprint = createHash('sha256').update(options.apiKey).digest('hex').slice(0, 16);
  const cacheKey = `${baseUrl}::${keyFingerprint}`;
  const now = Date.now();
  const cached = catalogCache.get(cacheKey);
  if (!options.forceRefresh && cached && cached.expiresAt > now) {
    return cached.catalog;
  }

  const fetchImpl = options.fetchImpl ?? fetch;
  const signal = combineSignals(options.signal, 15_000);
  const headers = { Authorization: `Bearer ${options.apiKey}` };

  let asrRes: Response;
  let ttsRes: Response;
  try {
    [asrRes, ttsRes] = await Promise.all([
      fetchImpl(`${baseUrl}/audio/transcriptions/models`, { headers, signal }),
      fetchImpl(`${baseUrl}/audio/speech/models`, { headers, signal }),
    ]);
  } catch (err) {
    throw wrapFetchError('openrouter', err, options.signal);
  }

  if (!asrRes.ok) {
    const body = await asrRes.text().catch(() => '');
    void ttsRes.body?.cancel().catch(() => {});
    throw classifyHttpError('openrouter', asrRes.status, body, asrRes.headers.get('retry-after'));
  }
  if (!ttsRes.ok) {
    const body = await ttsRes.text().catch(() => '');
    void asrRes.body?.cancel().catch(() => {});
    throw classifyHttpError('openrouter', ttsRes.status, body, ttsRes.headers.get('retry-after'));
  }

  let asrJson: { data?: { id?: string }[] };
  let ttsJson: { data?: Record<string, unknown>[] };
  try {
    [asrJson, ttsJson] = (await Promise.all([asrRes.json(), ttsRes.json()])) as [
      { data?: { id?: string }[] },
      { data?: Record<string, unknown>[] },
    ];
  } catch {
    throw new ProviderError({
      code: 'invalid_response',
      provider: 'openrouter',
      message: 'OpenRouter model catalog returned invalid JSON.',
    });
  }

  const transcriptionModels = (asrJson.data ?? [])
    .map((m) => m.id)
    .filter((id): id is string => typeof id === 'string');

  const speechModels: OpenRouterSpeechModelInfo[] = (ttsJson.data ?? [])
    .filter((m): m is Record<string, unknown> & { id: string } => typeof m.id === 'string')
    .map((m) => {
      const outMods = Array.isArray(m.output_modalities)
        ? (m.output_modalities as Record<string, unknown>[])
        : [];
      const speechMod = outMods.find((mod) => mod.type === 'speech');
      const params = speechMod?.supported_parameters as Record<string, unknown> | undefined;
      const voiceParam = params?.voice as { values?: unknown[] } | undefined;
      const formatParam = params?.response_format as { values?: unknown[] } | undefined;
      const voices = Array.isArray(voiceParam?.values)
        ? voiceParam.values.filter((v): v is string => typeof v === 'string')
        : [];
      const formats = Array.isArray(formatParam?.values)
        ? formatParam.values.filter((f): f is string => typeof f === 'string')
        : [];
      return {
        id: m.id,
        ...(typeof m.name === 'string' ? { name: m.name } : {}),
        voices,
        formats,
      };
    });

  const catalog: OpenRouterAudioCatalog = { transcriptionModels, speechModels };
  catalogCache.set(cacheKey, { expiresAt: now + 5 * 60_000, catalog });
  return catalog;
}
