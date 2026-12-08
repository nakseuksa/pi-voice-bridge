import { lookup } from 'node:dns/promises';
import { isIP } from 'node:net';
import type { TtsAudioStream } from '../audio/media.ts';
import type {
  AsrProviderId,
  AudioFormat,
  AudioProviderId,
  SummarizerProviderId,
} from '../config/settings.ts';

export type AnyProviderId = AsrProviderId | SummarizerProviderId;

export type ProviderErrorCode =
  | 'auth'
  | 'rate_limited'
  | 'timeout'
  | 'protocol_unsupported'
  | 'payload_too_large'
  | 'network'
  | 'ssrf_blocked'
  | 'invalid_response';

export class ProviderError extends Error {
  readonly code: ProviderErrorCode;
  readonly provider: AnyProviderId;
  readonly status?: number;
  readonly retryAfterMs?: number;

  constructor(options: {
    readonly code: ProviderErrorCode;
    readonly provider: AnyProviderId;
    readonly message: string;
    readonly status?: number;
    readonly retryAfterMs?: number;
  }) {
    super(sanitizeErrorMessage(options.message));
    this.name = 'ProviderError';
    this.code = options.code;
    this.provider = options.provider;
    if (options.status !== undefined) this.status = options.status;
    if (options.retryAfterMs !== undefined) this.retryAfterMs = options.retryAfterMs;
  }
}

export interface AsrRequest {
  readonly wav: Uint8Array;
  readonly durationMs: number;
  readonly language?: string;
  readonly signal?: AbortSignal;
}

export interface AsrResult {
  readonly text: string;
  readonly language?: string;
  readonly confidence?: number;
  readonly noSpeechProb?: number;
  readonly durationMs?: number;
}

export interface AsrProvider {
  readonly id: AsrProviderId;
  transcribe(request: AsrRequest): Promise<AsrResult>;
}

export interface SummarizeRequest {
  readonly text: string;
  readonly styleInstructions?: string;
  readonly maxSentences?: number;
  readonly maxTokens?: number;
  readonly truncatedNotice?: boolean;
  readonly signal?: AbortSignal;
}

export interface SummarizerProvider {
  readonly id: SummarizerProviderId;
  summarize(request: SummarizeRequest): Promise<string>;
}

export interface TtsRequest {
  readonly text: string;
  readonly voice?: string | null;
  readonly format: AudioFormat;
  readonly speed?: number;
  readonly signal?: AbortSignal;
}

export interface TtsProvider {
  readonly id: AudioProviderId;
  synthesize(request: TtsRequest): Promise<TtsAudioStream>;
}

export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export type DnsLookupLike = (hostname: string) => Promise<readonly { readonly address: string; readonly family: number }[]>;

export function sanitizeErrorMessage(message: string): string {
  return message
    .replace(/Authorization\s*:\s*[^\s,;]+(\s+[^\s,;]+)?/gi, 'Authorization: [REDACTED]')
    .replace(/Bearer\s+[A-Za-z0-9._~+/-]{6,}=*/gi, 'Bearer [REDACTED]')
    .replace(/\b(sk-(?:proj-|or-|sp-)?[A-Za-z0-9_-]{8,})\b/g, '[REDACTED_KEY]')
    .replace(/\bAKIA[0-9A-Z]{16}\b/g, '[REDACTED_KEY]')
    .replace(/([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)([^/\s:@]+):([^/\s@]+)@/g, '$1[REDACTED]@');
}

export function combineSignals(
  userSignal: AbortSignal | undefined,
  timeoutMs: number,
): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  return userSignal ? AbortSignal.any([userSignal, timeoutSignal]) : timeoutSignal;
}

export function parseRetryAfterMs(headerValue: string | null): number | undefined {
  if (!headerValue) return undefined;
  const trimmed = headerValue.trim();
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    return Math.round(Number(trimmed) * 1000);
  }
  const timestamp = Date.parse(trimmed);
  if (Number.isFinite(timestamp)) {
    return Math.max(0, timestamp - Date.now());
  }
  return undefined;
}

export function classifyHttpError(
  provider: AnyProviderId,
  status: number,
  bodyText: string,
  retryAfterHeader?: string | null,
): ProviderError {
  const retryAfterMs = parseRetryAfterMs(retryAfterHeader ?? null);
  const snippet = sanitizeErrorMessage(bodyText.trim().slice(0, 400));
  if (status === 401 || status === 403) {
    return new ProviderError({
      code: 'auth',
      provider,
      status,
      message: `${provider} authentication failed (${String(status)}): ${snippet || 'check API key and endpoint'}`,
    });
  }
  if (status === 429) {
    return new ProviderError({
      code: 'rate_limited',
      provider,
      status,
      ...(retryAfterMs !== undefined ? { retryAfterMs } : {}),
      message: `${provider} rate limited / quota exhausted (429): ${snippet || 'please retry later'}`,
    });
  }
  return new ProviderError({
    code: 'invalid_response',
    provider,
    status,
    message: `${provider} HTTP ${String(status)}: ${snippet || 'request failed'}`,
  });
}

export function wrapFetchError(
  provider: AnyProviderId,
  err: unknown,
  userSignal?: AbortSignal,
): ProviderError {
  if (err instanceof ProviderError) return err;
  if (err instanceof Error) {
    const isAbort = err.name === 'AbortError' || err.name === 'TimeoutError';
    if (isAbort && !userSignal?.aborted) {
      return new ProviderError({
        code: 'timeout',
        provider,
        message: `${provider} request timed out`,
      });
    }
    return new ProviderError({
      code: 'network',
      provider,
      message: `${provider} network error: ${err.message}`,
    });
  }
  return new ProviderError({
    code: 'network',
    provider,
    message: `${provider} network error: ${String(err)}`,
  });
}

export function isPrivateOrLoopbackIp(address: string): boolean {
  const normalized = address.trim().toLowerCase();
  const ipVersion = isIP(normalized);
  if (ipVersion === 4) {
    const parts = normalized.split('.').map(Number);
    const a = parts[0] ?? -1;
    const b = parts[1] ?? -1;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
    if (a >= 224) return true;
    return false;
  }
  if (ipVersion === 6) {
    if (normalized === '::' || normalized === '::1') return true;
    if (normalized.startsWith('fc') || normalized.startsWith('fd')) return true;
    if (normalized.startsWith('fe8') || normalized.startsWith('fe9') || normalized.startsWith('fea') || normalized.startsWith('feb')) {
      return true;
    }
    if (normalized.startsWith('::ffff:')) {
      const mapped = normalized.slice('::ffff:'.length);
      if (isIP(mapped) === 4) return isPrivateOrLoopbackIp(mapped);
    }
    return false;
  }
  return true;
}

export async function* responseToAsyncChunks(
  response: Response,
  maxBytes?: number,
): AsyncIterable<Uint8Array> {
  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    if (maxBytes !== undefined && buf.byteLength > maxBytes) {
      throw new Error(`Audio download exceeded ${String(maxBytes)} byte limit.`);
    }
    if (buf.byteLength > 0) yield buf;
    return;
  }

  const reader = response.body.getReader();
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (maxBytes !== undefined && total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new Error(`Audio download exceeded ${String(maxBytes)} byte limit.`);
      }
      yield value;
    }
  } finally {
    reader.releaseLock();
  }
}

export const MAX_SECONDARY_AUDIO_BYTES = 10 * 1024 * 1024; // 10 MB
export const SECONDARY_DOWNLOAD_TIMEOUT_MS = 15_000;

/**
 * SSRF-hardened audio URL downloader for TTS providers that return a signed audio URL:
 *  - Enforces https:// only
 *  - Rejects private, loopback, link-local, and unspecified IPv4/IPv6 destinations
 *  - Sends ZERO Authorization headers
 *  - Enforces 15s timeout and 10 MB streaming byte ceiling
 */
export async function secureDownloadAudioStream(
  rawUrl: string,
  options: {
    readonly provider: AudioProviderId;
    readonly format: AudioFormat;
    readonly sampleRate?: number;
    readonly signal?: AbortSignal;
    readonly fetchImpl?: FetchLike;
    readonly lookupImpl?: DnsLookupLike;
    readonly maxBytes?: number;
    readonly timeoutMs?: number;
  },
): Promise<TtsAudioStream> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new ProviderError({
      code: 'ssrf_blocked',
      provider: options.provider,
      message: 'TTS returned a malformed audio URL.',
    });
  }

  if (parsed.protocol !== 'https:') {
    throw new ProviderError({
      code: 'ssrf_blocked',
      provider: options.provider,
      message: `Refused non-HTTPS TTS audio download URL (${parsed.protocol}).`,
    });
  }

  const hostname = parsed.hostname.replace(/^\[|\]$/g, '');
  if (!hostname || hostname.toLowerCase() === 'localhost') {
    throw new ProviderError({
      code: 'ssrf_blocked',
      provider: options.provider,
      message: 'Refused loopback TTS audio download host.',
    });
  }

  if (isIP(hostname) !== 0) {
    if (isPrivateOrLoopbackIp(hostname)) {
      throw new ProviderError({
        code: 'ssrf_blocked',
        provider: options.provider,
        message: 'Refused private or loopback IP for TTS audio download.',
      });
    }
  } else {
    const dnsLookup = options.lookupImpl ?? (async (host: string) => lookup(host, { all: true }));
    let records: readonly { readonly address: string; readonly family: number }[];
    try {
      records = await dnsLookup(hostname);
    } catch (err) {
      throw new ProviderError({
        code: 'network',
        provider: options.provider,
        message: `Failed to resolve TTS audio host: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
    if (records.length === 0 || records.some((r) => isPrivateOrLoopbackIp(r.address))) {
      throw new ProviderError({
        code: 'ssrf_blocked',
        provider: options.provider,
        message: 'Refused TTS audio download host resolving to private/loopback IP.',
      });
    }
  }

  const fetchImpl = options.fetchImpl ?? fetch;
  const maxBytes = options.maxBytes ?? MAX_SECONDARY_AUDIO_BYTES;
  const timeoutMs = options.timeoutMs ?? SECONDARY_DOWNLOAD_TIMEOUT_MS;
  const signal = combineSignals(options.signal, timeoutMs);

  let response: Response;
  try {
    // Explicitly send NO Authorization header and refuse unexpected cross-scheme redirects via manual check
    response = await fetchImpl(parsed.toString(), {
      method: 'GET',
      redirect: 'error',
      signal,
    });
  } catch (err) {
    throw wrapFetchError(options.provider, err, options.signal);
  }

  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw classifyHttpError(options.provider, response.status, body, response.headers.get('retry-after'));
  }

  const contentLength = response.headers.get('content-length');
  if (contentLength && Number(contentLength) > maxBytes) {
    throw new ProviderError({
      code: 'payload_too_large',
      provider: options.provider,
      message: `TTS audio download size (${contentLength} bytes) exceeds 10 MB limit.`,
    });
  }

  return {
    format: options.format,
    ...(options.sampleRate !== undefined ? { sampleRate: options.sampleRate } : {}),
    chunks: responseToAsyncChunks(response, maxBytes),
  };
}
