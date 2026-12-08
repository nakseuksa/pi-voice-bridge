import {
  ProviderError,
  classifyHttpError,
  combineSignals,
  type AsrProvider,
  type AsrRequest,
  type AsrResult,
  type FetchLike,
} from './types.ts';

export interface LocalHttpAsrConfig {
  readonly baseUrl: string;
  readonly model: string;
  readonly timeoutMs: number;
  readonly apiKey?: string;
  readonly fetchImpl?: FetchLike;
}

export interface LocalAsrHealth {
  readonly ok: boolean;
  readonly url: string;
  readonly model?: string;
  readonly engine?: string;
  readonly error?: string;
}

/**
 * OpenAI-compatible local HTTP ASR provider (`POST {baseUrl}/audio/transcriptions`).
 * Works with our bundled `local-asr/server.py` (sherpa-onnx SenseVoice/Paraformer),
 * `faster-whisper-server` / `speaches`, and `whisper.cpp` `whisper-server`.
 */
export function createLocalHttpAsrProvider(config: LocalHttpAsrConfig): AsrProvider {
  const fetchImpl = config.fetchImpl ?? fetch;
  const baseUrl = config.baseUrl.replace(/\/+$/, '');

  return {
    id: 'local-http',
    async transcribe(request: AsrRequest): Promise<AsrResult> {
      const form = new FormData();
      form.append('model', config.model);
      form.append('response_format', 'json');
      if (request.language && request.language !== 'auto') {
        form.append('language', request.language);
      }
      const wavBytes = new Uint8Array(request.wav.byteLength);
      wavBytes.set(request.wav);
      form.append('file', new Blob([wavBytes], { type: 'audio/wav' }), 'utterance.wav');

      const headers: Record<string, string> = {};
      if (config.apiKey && config.apiKey.trim().length > 0) {
        headers.Authorization = `Bearer ${config.apiKey.trim()}`;
      }

      const signal = combineSignals(request.signal, config.timeoutMs);
      let res: Response;
      try {
        res = await fetchImpl(`${baseUrl}/audio/transcriptions`, {
          method: 'POST',
          headers,
          body: form,
          signal,
        });
      } catch (err) {
        const isAbort = err instanceof Error && (err.name === 'AbortError' || err.name === 'TimeoutError');
        if (isAbort && !request.signal?.aborted) {
          throw new ProviderError({
            code: 'timeout',
            provider: 'local-http',
            message: `Local ASR timed out at ${baseUrl}.`,
          });
        }
        throw new ProviderError({
          code: 'network',
          provider: 'local-http',
          message: `Cannot reach local ASR server at ${baseUrl}. Start it with "npm run local-asr" (or local-asr/run.sh). (${err instanceof Error ? err.message : String(err)})`,
        });
      }

      const bodyText = await res.text();
      if (!res.ok) {
        throw classifyHttpError('local-http', res.status, bodyText, res.headers.get('retry-after'));
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(bodyText);
      } catch {
        throw new ProviderError({
          code: 'invalid_response',
          provider: 'local-http',
          message: 'Local ASR server returned non-JSON response.',
        });
      }

      const obj = typeof parsed === 'object' && parsed !== null ? (parsed as Record<string, unknown>) : {};
      const text = typeof obj.text === 'string' ? obj.text.trim() : '';
      const language = typeof obj.language === 'string' ? obj.language : undefined;

      return {
        text,
        durationMs: request.durationMs,
        ...(language !== undefined ? { language } : {}),
      };
    },
  };
}

export async function checkLocalAsrHealth(options: {
  readonly baseUrl: string;
  readonly fetchImpl?: FetchLike;
  readonly signal?: AbortSignal;
}): Promise<LocalAsrHealth> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const baseUrl = options.baseUrl.replace(/\/+$/, '');
  const rootUrl = baseUrl.endsWith('/v1') ? baseUrl.slice(0, -3) : baseUrl;
  const healthUrl = `${rootUrl}/health`;

  try {
    const res = await fetchImpl(healthUrl, {
      method: 'GET',
      signal: combineSignals(options.signal, 3_000),
    });
    if (res.ok) {
      const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
      return {
        ok: true,
        url: baseUrl,
        ...(typeof data.model === 'string' ? { model: data.model } : {}),
        ...(typeof data.engine === 'string' ? { engine: data.engine } : {}),
      };
    }
    // Fallback to /models for servers like faster-whisper-server that don't expose /health
    const modelsRes = await fetchImpl(`${baseUrl}/models`, {
      method: 'GET',
      signal: combineSignals(options.signal, 3_000),
    });
    if (modelsRes.ok) {
      return { ok: true, url: baseUrl };
    }
    return { ok: false, url: baseUrl, error: `HTTP ${String(res.status)}` };
  } catch (err) {
    return {
      ok: false,
      url: baseUrl,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
