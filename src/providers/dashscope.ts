import { buildSummarySystemPrompt } from '../config/prompts.ts';
import type { AudioFormat } from '../config/settings.ts';
import {
  ProviderError,
  classifyHttpError,
  combineSignals,
  fetchWithHeaderTimeout,
  readWithIdleTimeout,
  responseToAsyncChunks,
  secureDownloadAudioStream,
  wrapFetchError,
  type AsrProvider,
  type AsrRequest,
  type AsrResult,
  type DnsLookupLike,
  type FetchLike,
  type SummarizeRequest,
  type SummarizerProvider,
  type TtsProvider,
  type TtsRequest,
} from './types.ts';

export type DashScopeProviderId = 'dashscope' | 'qwen-token-plan';

export const MAX_DASHSCOPE_ASR_BODY_BYTES = Math.floor(9.5 * 1024 * 1024);

export interface DashScopeClientConfig {
  readonly id: DashScopeProviderId;
  readonly apiKey: string;
  readonly baseUrl: string;
  readonly chatBaseUrl?: string | null;
  readonly asrModel: string;
  readonly asrTimeoutMs: number;
  readonly summarizerModel: string;
  readonly summarizerTimeoutMs: number;
  readonly summarizerMaxTokens: number;
  readonly disableReasoning?: boolean;
  readonly ttsModel: string;
  readonly ttsStreaming: boolean;
  readonly ttsTimeoutMs: number;
  readonly fetchImpl?: FetchLike;
  readonly lookupImpl?: DnsLookupLike;
}

export function normalizeDashScopeBaseUrls(
  rawBaseUrl: string,
  rawChatBaseUrl?: string | null,
): { readonly rootUrl: string; readonly chatBaseUrl: string } {
  const trimmed = rawBaseUrl.trim().replace(/\/+$/, '');
  let rootUrl = trimmed;
  let derivedChat = `${trimmed}/compatible-mode/v1`;

  if (trimmed.endsWith('/compatible-mode/v1')) {
    rootUrl = trimmed.slice(0, -'/compatible-mode/v1'.length);
    derivedChat = trimmed;
  } else if (trimmed.endsWith('/v1')) {
    rootUrl = trimmed.slice(0, -'/v1'.length);
    derivedChat = trimmed;
  }

  const chatBaseUrl =
    rawChatBaseUrl && rawChatBaseUrl.trim().length > 0
      ? rawChatBaseUrl.trim().replace(/\/+$/, '')
      : derivedChat;

  return { rootUrl, chatBaseUrl };
}

export function validateDashScopeKeyPrefix(
  id: DashScopeProviderId,
  apiKey: string,
): { readonly error?: string; readonly warning?: string } {
  const trimmed = apiKey.trim();
  if (id === 'dashscope' && trimmed.startsWith('sk-sp-')) {
    return {
      error:
        'DASHSCOPE_API_KEY starts with "sk-sp-" (Token Plan key). Switch provider to "qwen-token-plan" and export QWEN_TOKEN_PLAN_API_KEY instead.',
    };
  }
  if (id === 'qwen-token-plan' && !trimmed.startsWith('sk-sp-')) {
    return {
      warning:
        'QWEN_TOKEN_PLAN_API_KEY does not start with "sk-sp-". Token Plan endpoints typically require a Token Plan key (sk-sp-...) and may return 401 with standard DashScope keys.',
    };
  }
  return {};
}

export function assertSupportedDashScopeTtsModel(
  id: DashScopeProviderId,
  model: string,
): void {
  const lower = model.trim().toLowerCase();
  if (lower.startsWith('cosyvoice-') || lower.startsWith('qwen3-tts-')) {
    throw new ProviderError({
      code: 'protocol_unsupported',
      provider: id,
      message: `Model "${model}" uses a different DashScope protocol (WebSocket/multimodal-generation). v1 DashScope TTS supports SpeechSynthesizer HTTP models such as "qwen-audio-3.0-tts-plus" or "qwen-audio-3.0-tts-flash".`,
    });
  }
}

function extractDashScopeAsrText(payload: unknown): string {
  if (typeof payload !== 'object' || payload === null) return '';
  const root = payload as Record<string, unknown>;
  const output = root.output as Record<string, unknown> | undefined;
  const choices = Array.isArray(output?.choices) ? output.choices : [];
  const first = choices[0] as Record<string, unknown> | undefined;
  const message = first?.message as Record<string, unknown> | undefined;
  const content = message?.content;

  if (typeof content === 'string') return content.trim();
  if (Array.isArray(content)) {
    const texts: string[] = [];
    for (const part of content) {
      if (typeof part === 'object' && part !== null && 'text' in part && typeof (part as { text: unknown }).text === 'string') {
        texts.push((part as { text: string }).text);
      }
    }
    return texts.join('').trim();
  }
  if (typeof output?.text === 'string') return output.text.trim();
  return '';
}

function extractDashScopeAudioUrl(payload: unknown): string | undefined {
  if (typeof payload !== 'object' || payload === null) return undefined;
  const root = payload as Record<string, unknown>;
  const output = root.output as Record<string, unknown> | undefined;
  const audio = output?.audio as Record<string, unknown> | undefined;
  if (typeof audio?.url === 'string' && audio.url.trim().length > 0) {
    return audio.url.trim();
  }
  return undefined;
}

function extractDashScopeAudioBase64(payload: unknown): string | undefined {
  if (typeof payload !== 'object' || payload === null) return undefined;
  const root = payload as Record<string, unknown>;
  const output = root.output as Record<string, unknown> | undefined;
  const audio = output?.audio as Record<string, unknown> | undefined;
  if (typeof audio?.data === 'string' && audio.data.length > 0) {
    return audio.data;
  }
  return undefined;
}

function extractDashScopeSseError(
  payload: unknown,
  eventName: string,
  provider: DashScopeProviderId,
): ProviderError | null {
  if (typeof payload !== 'object' || payload === null) {
    if (eventName === 'error') {
      return new ProviderError({
        code: 'invalid_response',
        provider,
        message: `${provider} TTS SSE error event received.`,
      });
    }
    return null;
  }
  const root = payload as Record<string, unknown>;
  const codeField = typeof root.code === 'string' && root.code.trim().length > 0 ? root.code.trim() : undefined;
  const msgField = typeof root.message === 'string' && root.message.trim().length > 0 ? root.message.trim() : undefined;

  if (eventName !== 'error' && !codeField) {
    return null;
  }

  const combined = [codeField, msgField].filter(Boolean).join(': ') || 'TTS SSE error';
  const lower = combined.toLowerCase();
  if (lower.includes('invalidapikey') || lower.includes('unauthorized') || lower.includes('accessdenied')) {
    return new ProviderError({
      code: 'auth',
      provider,
      message: `${provider} TTS authentication error: ${combined}`,
    });
  }
  if (lower.includes('throttling') || lower.includes('quota') || lower.includes('ratelimit')) {
    return new ProviderError({
      code: 'rate_limited',
      provider,
      message: `${provider} TTS rate limited / quota error: ${combined}`,
    });
  }
  return new ProviderError({
    code: 'invalid_response',
    provider,
    message: `${provider} TTS error: ${combined}`,
  });
}

async function* parseDashScopeSseAudioChunks(
  response: Response,
  provider: DashScopeProviderId,
  format: AudioFormat,
  signal: AbortSignal | undefined,
  idleTimeoutMs: number,
  fetchImpl: FetchLike,
  lookupImpl: DnsLookupLike | undefined,
): AsyncIterable<Uint8Array> {
  if (!response.body) {
    throw new ProviderError({
      code: 'invalid_response',
      provider,
      message: `${provider} TTS SSE response had an empty body.`,
    });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = '';
  let fallbackUrl: string | undefined;
  let yieldedAny = false;
  let finished = false;

  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener('abort', onAbort, { once: true });

  const parseLine = (line: string): Uint8Array | null => {
    const trimmed = line.trim();
    if (trimmed === '') {
      currentEvent = '';
      return null;
    }
    if (trimmed.startsWith('event:')) {
      currentEvent = trimmed.slice('event:'.length).trim().toLowerCase();
      return null;
    }
    if (!trimmed.startsWith('data:')) return null;
    const dataStr = trimmed.slice('data:'.length).trim();
    if (!dataStr || dataStr === '[DONE]') return null;

    let parsed: unknown;
    try {
      parsed = JSON.parse(dataStr);
    } catch {
      if (currentEvent === 'error') {
        throw new ProviderError({
          code: 'invalid_response',
          provider,
          message: `${provider} TTS SSE error: ${dataStr.slice(0, 300)}`,
        });
      }
      return null;
    }

    const b64 = extractDashScopeAudioBase64(parsed);
    const url = extractDashScopeAudioUrl(parsed);
    if (!b64 && !url) {
      const sseErr = extractDashScopeSseError(parsed, currentEvent, provider);
      if (sseErr) throw sseErr;
    }
    if (url) fallbackUrl = url;
    if (b64) {
      yieldedAny = true;
      return new Uint8Array(Buffer.from(b64, 'base64'));
    }
    return null;
  };

  try {
    while (true) {
      if (signal?.aborted) break;
      const { done, value } = await readWithIdleTimeout(
        reader.read(),
        idleTimeoutMs,
        () => {
          void reader.cancel().catch(() => {});
        },
        provider,
      );
      if (done) {
        finished = true;
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        const chunk = parseLine(line);
        if (chunk) yield chunk;
      }
    }

    // Flush remaining UTF-8 bytes and any final unterminated SSE line
    if (!signal?.aborted) {
      buffer += decoder.decode();
      if (buffer.length > 0) {
        for (const line of buffer.split(/\r?\n/)) {
          const chunk = parseLine(line);
          if (chunk) yield chunk;
        }
      }
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (!finished) {
      await reader.cancel().catch(() => {});
    }
    reader.releaseLock();
  }

  if (signal?.aborted) return;

  if (!yieldedAny && fallbackUrl) {
    const downloaded = await secureDownloadAudioStream(fallbackUrl, {
      provider,
      format,
      ...(signal ? { signal } : {}),
      fetchImpl,
      ...(lookupImpl ? { lookupImpl } : {}),
    });
    for await (const chunk of downloaded.chunks) {
      yieldedAny = true;
      yield chunk;
    }
  }

  if (!yieldedAny) {
    throw new ProviderError({
      code: 'invalid_response',
      provider,
      message: `${provider} TTS SSE stream ended without audio data.`,
    });
  }
}

export function createDashScopeAsrProvider(config: DashScopeClientConfig): AsrProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const { rootUrl } = normalizeDashScopeBaseUrls(config.baseUrl, config.chatBaseUrl);

  return {
    id: config.id,
    async transcribe(request: AsrRequest): Promise<AsrResult> {
      const dataUrl = `data:audio/wav;base64,${Buffer.from(request.wav).toString('base64')}`;
      const parameters: Record<string, unknown> = {};
      if (request.language && request.language !== 'auto') {
        parameters.language = request.language;
      }

      const bodyObj: Record<string, unknown> = {
        model: config.asrModel,
        input: {
          messages: [{ role: 'user', content: [{ audio: dataUrl }] }],
        },
      };
      if (Object.keys(parameters).length > 0) {
        bodyObj.parameters = parameters;
      }

      const serialized = JSON.stringify(bodyObj);
      if (Buffer.byteLength(serialized, 'utf8') > MAX_DASHSCOPE_ASR_BODY_BYTES) {
        throw new ProviderError({
          code: 'payload_too_large',
          provider: config.id,
          message: `ASR audio payload exceeds 9.5 MB inline limit (${String(Buffer.byteLength(serialized, 'utf8'))} bytes). Shorten the recording and try again.`,
        });
      }

      const signal = combineSignals(request.signal, config.asrTimeoutMs);
      let res: Response;
      try {
        res = await fetchImpl(
          `${rootUrl}/api/v1/services/aigc/multimodal-generation/generation`,
          {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${config.apiKey}`,
              'Content-Type': 'application/json',
            },
            body: serialized,
            signal,
          },
        );
      } catch (err) {
        throw wrapFetchError(config.id, err, request.signal);
      }

      const text = await res.text();
      if (!res.ok) {
        if (text.includes('ASR_RESPONSE_HAVE_NO_WORDS')) {
          return { text: '', durationMs: request.durationMs };
        }
        throw classifyHttpError(config.id, res.status, text, res.headers.get('retry-after'));
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: config.id,
          message: `${config.id} ASR returned non-JSON response.`,
        });
      }

      return {
        text: extractDashScopeAsrText(parsed),
        durationMs: request.durationMs,
      };
    },
  };
}

export function createDashScopeSummarizerProvider(config: DashScopeClientConfig): SummarizerProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const { chatBaseUrl } = normalizeDashScopeBaseUrls(config.baseUrl, config.chatBaseUrl);

  return {
    id: config.id,
    async summarize(request: SummarizeRequest): Promise<string> {
      const systemPrompt = buildSummarySystemPrompt({
        ...(request.styleInstructions !== undefined ? { styleInstructions: request.styleInstructions } : {}),
        ...(request.maxSentences !== undefined ? { maxSentences: request.maxSentences } : {}),
        ...(request.truncatedNotice !== undefined ? { truncatedNotice: request.truncatedNotice } : {}),
      });

      const summaryBody: Record<string, unknown> = {
        model: config.summarizerModel,
        max_tokens: request.maxTokens ?? config.summarizerMaxTokens,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: request.text },
        ],
      };
      if (config.disableReasoning !== false) {
        summaryBody.enable_thinking = false;
      }

      const signal = combineSignals(request.signal, config.summarizerTimeoutMs);
      let res: Response;
      try {
        res = await fetchImpl(`${chatBaseUrl}/chat/completions`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${config.apiKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(summaryBody),
          signal,
        });
      } catch (err) {
        throw wrapFetchError(config.id, err, request.signal);
      }

      const bodyText = await res.text();
      if (!res.ok) {
        throw classifyHttpError(config.id, res.status, bodyText, res.headers.get('retry-after'));
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(bodyText);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: config.id,
          message: `${config.id} summarizer returned invalid JSON.`,
        });
      }

      const choices = (parsed as { choices?: { message?: { content?: unknown } }[] }).choices;
      const content = choices?.[0]?.message?.content;
      return typeof content === 'string' ? content.trim() : '';
    },
  };
}

export function createDashScopeTtsProvider(config: DashScopeClientConfig): TtsProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const { rootUrl } = normalizeDashScopeBaseUrls(config.baseUrl, config.chatBaseUrl);

  return {
    id: config.id,
    async synthesize(request: TtsRequest) {
      assertSupportedDashScopeTtsModel(config.id, config.ttsModel);

      const inputPayload: Record<string, unknown> = {
        text: request.text,
        format: request.format,
      };
      if (request.voice && request.voice.trim().length > 0) {
        inputPayload.voice = request.voice.trim();
      }
      if (request.speed !== undefined) {
        inputPayload.speech_rate = request.speed;
      }

      const headers: Record<string, string> = {
        Authorization: `Bearer ${config.apiKey}`,
        'Content-Type': 'application/json',
      };
      if (config.ttsStreaming) {
        headers['X-DashScope-SSE'] = 'enable';
      }

      let res: Response;
      try {
        res = await fetchWithHeaderTimeout(
          fetchImpl,
          `${rootUrl}/api/v1/services/audio/tts/SpeechSynthesizer`,
          {
            method: 'POST',
            headers,
            body: JSON.stringify({
              model: config.ttsModel,
              input: inputPayload,
            }),
          },
          request.signal,
          config.ttsTimeoutMs,
        );
      } catch (err) {
        throw wrapFetchError(config.id, err, request.signal);
      }

      if (!res.ok) {
        const bodyText = await res.text().catch(() => '');
        throw classifyHttpError(config.id, res.status, bodyText, res.headers.get('retry-after'));
      }

      const contentType = (res.headers.get('content-type') ?? '').toLowerCase();

      // Case 1: Direct binary audio stream
      if (contentType.includes('audio/') || contentType.includes('application/octet-stream')) {
        return {
          format: request.format,
          ...(request.format === 'pcm' ? { sampleRate: 24_000 } : {}),
          chunks: responseToAsyncChunks(res, {
            idleTimeoutMs: config.ttsTimeoutMs,
            provider: config.id,
            ...(request.signal ? { signal: request.signal } : {}),
          }),
        };
      }

      // Case 2: SSE streaming audio chunks
      if (contentType.includes('text/event-stream')) {
        return {
          format: request.format,
          ...(request.format === 'pcm' ? { sampleRate: 24_000 } : {}),
          chunks: parseDashScopeSseAudioChunks(
            res,
            config.id,
            request.format,
            request.signal,
            config.ttsTimeoutMs,
            fetchImpl,
            config.lookupImpl,
          ),
        };
      }

      // Case 3: JSON with inline base64 audio or signed URL
      const bodyText = await res.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(bodyText);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: config.id,
          message: `${config.id} TTS returned unexpected response format.`,
        });
      }

      const b64 = extractDashScopeAudioBase64(parsed);
      if (b64) {
        const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
        return {
          format: request.format,
          ...(request.format === 'pcm' ? { sampleRate: 24_000 } : {}),
          chunks: (async function* () {
            yield bytes;
          })(),
        };
      }

      const audioUrl = extractDashScopeAudioUrl(parsed);
      if (audioUrl) {
        return secureDownloadAudioStream(audioUrl, {
          provider: config.id,
          format: request.format,
          ...(request.format === 'pcm' ? { sampleRate: 24_000 } : {}),
          ...(request.signal ? { signal: request.signal } : {}),
          fetchImpl,
          ...(config.lookupImpl ? { lookupImpl: config.lookupImpl } : {}),
        });
      }

      throw new ProviderError({
        code: 'invalid_response',
        provider: config.id,
        message: `${config.id} TTS response contained neither audio bytes nor audio URL.`,
      });
    },
  };
}
