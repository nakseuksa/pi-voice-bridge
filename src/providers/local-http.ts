import http from 'node:http';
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

function isLoopbackHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== 'http:') return false;
    const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    return host === '127.0.0.1' || host === 'localhost' || host === '::1';
  } catch {
    return false;
  }
}

/**
 * Direct loopback HTTP transport via `node:http`.
 * Completely bypasses `HTTP_PROXY` and Pi's global `undici.EnvHttpProxyAgent`,
 * ensuring `http://127.0.0.1:...` never gets hijacked by a system/CLI proxy.
 */
async function directLoopbackHttpFetch(
  url: string,
  init: {
    readonly method: 'GET' | 'POST';
    readonly headers?: Readonly<Record<string, string>>;
    readonly body?: FormData;
    readonly signal?: AbortSignal;
  },
): Promise<Response> {
  const parsed = new URL(url);
  const headers: Record<string, string> = { ...(init.headers ?? {}) };
  let bodyBuffer: Buffer | undefined;

  if (init.body) {
    const encoded = new Response(init.body);
    const contentType = encoded.headers.get('content-type');
    if (contentType) headers['content-type'] = contentType;
    bodyBuffer = Buffer.from(await encoded.arrayBuffer());
    headers['content-length'] = String(bodyBuffer.byteLength);
  }

  return new Promise<Response>((resolve, reject) => {
    const req = http.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname.replace(/^\[|\]$/g, ''),
        port: parsed.port || 80,
        path: `${parsed.pathname}${parsed.search}`,
        method: init.method,
        headers,
        ...(init.signal ? { signal: init.signal } : {}),
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          const responseHeaders = new Headers();
          for (const [k, v] of Object.entries(res.headers)) {
            if (Array.isArray(v)) {
              for (const item of v) responseHeaders.append(k, item);
            } else if (v !== undefined) {
              responseHeaders.set(k, v);
            }
          }
          resolve(
            new Response(Buffer.concat(chunks), {
              status: res.statusCode ?? 500,
              statusText: res.statusMessage ?? '',
              headers: responseHeaders,
            }),
          );
        });
        res.on('error', reject);
      },
    );

    req.on('error', reject);
    if (bodyBuffer) {
      req.end(bodyBuffer);
    } else {
      req.end();
    }
  });
}

async function sendLocalRequest(
  url: string,
  init: {
    readonly method: 'GET' | 'POST';
    readonly headers?: Readonly<Record<string, string>>;
    readonly body?: FormData;
    readonly signal?: AbortSignal;
  },
  customFetch?: FetchLike,
): Promise<Response> {
  if (customFetch) {
    return customFetch(url, {
      method: init.method,
      ...(init.headers ? { headers: { ...init.headers } } : {}),
      ...(init.body ? { body: init.body } : {}),
      ...(init.signal ? { signal: init.signal } : {}),
    });
  }
  if (isLoopbackHttpUrl(url)) {
    return directLoopbackHttpFetch(url, init);
  }
  return fetch(url, {
    method: init.method,
    ...(init.headers ? { headers: { ...init.headers } } : {}),
    ...(init.body ? { body: init.body } : {}),
    ...(init.signal ? { signal: init.signal } : {}),
  });
}

/**
 * OpenAI-compatible local HTTP ASR provider (`POST {baseUrl}/audio/transcriptions`).
 * Works with our bundled `local-asr/server.py` (sherpa-onnx SenseVoice/Paraformer),
 * `faster-whisper-server` / `speaches`, and `whisper.cpp` `whisper-server`.
 */
export function createLocalHttpAsrProvider(config: LocalHttpAsrConfig): AsrProvider {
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
      let bodyText: string;
      try {
        res = await sendLocalRequest(
          `${baseUrl}/audio/transcriptions`,
          { method: 'POST', headers, body: form, signal },
          config.fetchImpl,
        );
        bodyText = await res.text();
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
          message: `Cannot reach local ASR server at ${baseUrl}. Start it with "npm run local-asr" (or systemctl --user start pi-local-asr). (${err instanceof Error ? err.message : String(err)})`,
        });
      }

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
  const baseUrl = options.baseUrl.replace(/\/+$/, '');
  const rootUrl = baseUrl.endsWith('/v1') ? baseUrl.slice(0, -3) : baseUrl;
  const healthUrl = `${rootUrl}/health`;

  try {
    const res = await sendLocalRequest(
      healthUrl,
      { method: 'GET', signal: combineSignals(options.signal, 3_000) },
      options.fetchImpl,
    );
    if (res.ok) {
      const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
      return {
        ok: true,
        url: baseUrl,
        ...(typeof data.model === 'string' ? { model: data.model } : {}),
        ...(typeof data.engine === 'string' ? { engine: data.engine } : {}),
      };
    }
    const modelsRes = await sendLocalRequest(
      `${baseUrl}/models`,
      { method: 'GET', signal: combineSignals(options.signal, 3_000) },
      options.fetchImpl,
    );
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
