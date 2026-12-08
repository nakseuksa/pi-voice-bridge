import { lookup } from 'node:dns/promises';
import https from 'node:https';
import { BlockList, isIP } from 'node:net';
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
  | 'server_error'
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

/**
 * Performs a fetch whose `headerTimeoutMs` applies ONLY until HTTP response headers arrive
 * (TTFB), while `userSignal` remains wired for the entire response body lifetime.
 */
export async function fetchWithHeaderTimeout(
  fetchImpl: FetchLike,
  input: string | URL | Request,
  init: Omit<RequestInit, 'signal'>,
  userSignal: AbortSignal | undefined,
  headerTimeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  let timedOut = false;

  const onUserAbort = () => {
    controller.abort(userSignal?.reason ?? new DOMException('Aborted', 'AbortError'));
  };
  if (userSignal?.aborted) {
    onUserAbort();
  } else {
    userSignal?.addEventListener('abort', onUserAbort, { once: true });
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException('Request header timed out', 'TimeoutError'));
  }, headerTimeoutMs);
  timer.unref?.();

  try {
    const res = await fetchImpl(input, { ...init, signal: controller.signal });
    clearTimeout(timer);
    return res;
  } catch (err) {
    clearTimeout(timer);
    userSignal?.removeEventListener('abort', onUserAbort);
    if (timedOut && !userSignal?.aborted) {
      throw new DOMException('Request header timed out', 'TimeoutError');
    }
    throw err;
  }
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
  if (status === 408 || status === 504) {
    return new ProviderError({
      code: 'timeout',
      provider,
      status,
      message: `${provider} HTTP ${String(status)} timed out: ${snippet || 'request timed out'}`,
    });
  }
  if (status === 413) {
    return new ProviderError({
      code: 'payload_too_large',
      provider,
      status,
      message: `${provider} payload too large (413): ${snippet || 'audio upload exceeds limit'}`,
    });
  }
  if (status === 429) {
    const retryHint =
      retryAfterMs !== undefined && retryAfterMs > 0
        ? ` (retry after ~${String(Math.max(1, Math.ceil(retryAfterMs / 1000)))}s)`
        : '';
    return new ProviderError({
      code: 'rate_limited',
      provider,
      status,
      ...(retryAfterMs !== undefined ? { retryAfterMs } : {}),
      message: `${provider} rate limited / quota exhausted (429)${retryHint}: ${snippet || 'please retry later'}`,
    });
  }
  if (status >= 500 && status < 600) {
    return new ProviderError({
      code: 'server_error',
      provider,
      status,
      message: `${provider} server error (${String(status)}): ${snippet || 'upstream service error'}`,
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

const PRIVATE_IP_BLOCKLIST = (() => {
  const bl = new BlockList();
  // IPv4 non-public ranges (also automatically matched for IPv4-mapped IPv6 ::ffff:0:0/96)
  bl.addSubnet('0.0.0.0', 8, 'ipv4');
  bl.addSubnet('10.0.0.0', 8, 'ipv4');
  bl.addSubnet('100.64.0.0', 10, 'ipv4');
  bl.addSubnet('127.0.0.0', 8, 'ipv4');
  bl.addSubnet('169.254.0.0', 16, 'ipv4');
  bl.addSubnet('172.16.0.0', 12, 'ipv4');
  bl.addSubnet('192.0.0.0', 24, 'ipv4');
  bl.addSubnet('192.0.2.0', 24, 'ipv4');
  bl.addSubnet('192.168.0.0', 16, 'ipv4');
  bl.addSubnet('198.18.0.0', 15, 'ipv4');
  bl.addSubnet('198.51.100.0', 24, 'ipv4');
  bl.addSubnet('203.0.113.0', 24, 'ipv4');
  bl.addSubnet('224.0.0.0', 4, 'ipv4');
  bl.addSubnet('240.0.0.0', 4, 'ipv4');

  // IPv6 non-public / transition / special-use ranges
  bl.addSubnet('::', 96, 'ipv6'); // ::, ::1, and IPv4-compatible ::a.b.c.d
  bl.addSubnet('::ffff:0:0:0', 96, 'ipv6'); // IPv4-translated (RFC 2765)
  bl.addSubnet('64:ff9b::', 96, 'ipv6'); // NAT64 well-known prefix
  bl.addSubnet('64:ff9b:1::', 48, 'ipv6'); // NAT64 local-use prefix
  bl.addSubnet('100::', 64, 'ipv6'); // Discard-only
  bl.addSubnet('2001::', 32, 'ipv6'); // Teredo
  bl.addSubnet('2001:db8::', 32, 'ipv6'); // Documentation
  bl.addSubnet('2002::', 16, 'ipv6'); // 6to4 (can embed private IPv4)
  bl.addSubnet('fc00::', 7, 'ipv6'); // Unique Local Address
  bl.addSubnet('fe80::', 10, 'ipv6'); // Link-local
  bl.addSubnet('fec0::', 10, 'ipv6'); // Deprecated site-local
  bl.addSubnet('ff00::', 8, 'ipv6'); // Multicast
  return bl;
})();

export function isPrivateOrLoopbackIp(address: string): boolean {
  const raw = address.trim().toLowerCase().replace(/^\[|\]$/g, '');
  // Strip IPv6 zone identifier (e.g. fe80::1%eth0) before checking
  const normalized = raw.includes('%') ? raw.slice(0, raw.indexOf('%')) : raw;
  const ipVersion = isIP(normalized);
  if (ipVersion === 4) {
    return PRIVATE_IP_BLOCKLIST.check(normalized, 'ipv4');
  }
  if (ipVersion === 6) {
    return PRIVATE_IP_BLOCKLIST.check(normalized, 'ipv6');
  }
  return true;
}

export interface AsyncChunksOptions {
  readonly maxBytes?: number;
  readonly idleTimeoutMs?: number;
  readonly provider?: AnyProviderId;
  readonly signal?: AbortSignal;
}

export async function readWithIdleTimeout<T>(
  readPromise: Promise<T>,
  idleTimeoutMs: number | undefined,
  onTimeout: () => void,
  provider?: AnyProviderId,
): Promise<T> {
  if (idleTimeoutMs === undefined || idleTimeoutMs <= 0) {
    return readPromise;
  }
  let timer: ReturnType<typeof setTimeout> | null = null;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      onTimeout();
      if (provider) {
        reject(
          new ProviderError({
            code: 'timeout',
            provider,
            message: `${provider} audio stream stalled (${String(idleTimeoutMs)}ms idle timeout)`,
          }),
        );
      } else {
        reject(new DOMException('Audio stream idle timeout', 'TimeoutError'));
      }
    }, idleTimeoutMs);
    timer.unref?.();
  });

  try {
    return await Promise.race([readPromise, timeoutPromise]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export async function* responseToAsyncChunks(
  response: Response,
  maxBytesOrOptions?: number | AsyncChunksOptions,
): AsyncIterable<Uint8Array> {
  const opts: AsyncChunksOptions =
    typeof maxBytesOrOptions === 'number'
      ? { maxBytes: maxBytesOrOptions }
      : (maxBytesOrOptions ?? {});
  const { maxBytes, idleTimeoutMs, provider, signal } = opts;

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
  let finished = false;
  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener('abort', onAbort, { once: true });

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
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (maxBytes !== undefined && total > maxBytes) {
        await reader.cancel().catch(() => {});
        finished = true;
        throw new Error(`Audio download exceeded ${String(maxBytes)} byte limit.`);
      }
      yield value;
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (!finished) {
      await reader.cancel().catch(() => {});
    }
    reader.releaseLock();
  }
}

function hasHttpsProxyEnv(env: Readonly<Record<string, string | undefined>> = process.env): boolean {
  return Boolean(
    env.HTTPS_PROXY?.trim() ||
      env.https_proxy?.trim() ||
      env.ALL_PROXY?.trim() ||
      env.all_proxy?.trim(),
  );
}

/**
 * Direct HTTPS download pinned to pre-validated IP record(s) to close DNS rebinding / TOCTOU.
 * Preserves TLS SNI verification, refuses redirects, sends ZERO Authorization headers,
 * and enforces header timeout, per-chunk idle timeout, and maxBytes ceiling.
 */
async function pinnedHttpsAudioDownload(
  parsed: URL,
  hostname: string,
  pinnedRecords: readonly { readonly address: string; readonly family: number }[],
  options: {
    readonly provider: AudioProviderId;
    readonly format: AudioFormat;
    readonly sampleRate?: number;
    readonly signal?: AbortSignal;
    readonly maxBytes: number;
    readonly timeoutMs: number;
  },
): Promise<TtsAudioStream> {
  const first = pinnedRecords[0];
  if (!first) {
    throw new ProviderError({
      code: 'ssrf_blocked',
      provider: options.provider,
      message: 'Refused TTS audio download host with no valid resolved IPs.',
    });
  }

  return new Promise<TtsAudioStream>((resolve, reject) => {
    let settled = false;
    let timedOut = false;

    const customLookup = (
      _host: string,
      lookupOpts: { readonly all?: boolean } | ((err: NodeJS.ErrnoException | null, addr: string, fam: number) => void),
      cb?: (
        err: NodeJS.ErrnoException | null,
        addr: string | readonly { readonly address: string; readonly family: number }[],
        fam?: number,
      ) => void,
    ) => {
      if (typeof lookupOpts === 'function') {
        lookupOpts(null, first.address, first.family);
        return;
      }
      if (lookupOpts?.all) {
        cb?.(
          null,
          pinnedRecords.map((r) => ({ address: r.address, family: r.family })),
        );
      } else {
        cb?.(null, first.address, first.family);
      }
    };

    const req = https.request(
      {
        protocol: 'https:',
        hostname,
        servername: isIP(hostname) === 0 ? hostname : undefined,
        port: parsed.port ? Number(parsed.port) : 443,
        path: `${parsed.pathname}${parsed.search}`,
        method: 'GET',
        lookup: customLookup as unknown as typeof import('node:dns').lookup,
        ...(options.signal ? { signal: options.signal } : {}),
      },
      (res) => {
        clearTimeout(headerTimer);
        const status = res.statusCode ?? 0;

        if (status >= 300 && status < 400) {
          res.destroy();
          if (!settled) {
            settled = true;
            reject(
              new ProviderError({
                code: 'ssrf_blocked',
                provider: options.provider,
                message: `Refused redirect (${String(status)}) during TTS audio download.`,
              }),
            );
          }
          return;
        }

        if (status < 200 || status >= 300) {
          const errChunks: Buffer[] = [];
          let errLen = 0;
          res.on('data', (chunk: Buffer) => {
            if (errLen < 1024) {
              errChunks.push(chunk);
              errLen += chunk.byteLength;
            }
          });
          res.on('end', () => {
            if (!settled) {
              settled = true;
              const retryAfter = res.headers['retry-after'];
              const retryStr = Array.isArray(retryAfter) ? (retryAfter[0] ?? null) : (retryAfter ?? null);
              reject(
                classifyHttpError(
                  options.provider,
                  status,
                  Buffer.concat(errChunks).toString('utf8'),
                  retryStr,
                ),
              );
            }
          });
          res.on('error', (err) => {
            if (!settled) {
              settled = true;
              reject(wrapFetchError(options.provider, err, options.signal));
            }
          });
          return;
        }

        const contentLengthHeader = res.headers['content-length'];
        const contentLength = Array.isArray(contentLengthHeader)
          ? contentLengthHeader[0]
          : contentLengthHeader;
        if (contentLength && Number(contentLength) > options.maxBytes) {
          res.destroy();
          if (!settled) {
            settled = true;
            reject(
              new ProviderError({
                code: 'payload_too_large',
                provider: options.provider,
                message: `TTS audio download size (${contentLength} bytes) exceeds 10 MB limit.`,
              }),
            );
          }
          return;
        }

        settled = true;
        const chunks = (async function* (): AsyncIterable<Uint8Array> {
          let total = 0;
          let idleTimer: ReturnType<typeof setTimeout> | null = null;
          const resetIdle = () => {
            if (idleTimer) clearTimeout(idleTimer);
            idleTimer = setTimeout(() => {
              res.destroy(
                new ProviderError({
                  code: 'timeout',
                  provider: options.provider,
                  message: `${options.provider} audio download stalled (${String(options.timeoutMs)}ms idle timeout)`,
                }),
              );
            }, options.timeoutMs);
            idleTimer.unref?.();
          };
          resetIdle();

          try {
            for await (const raw of res) {
              resetIdle();
              const buf = raw instanceof Uint8Array ? raw : Buffer.from(raw as string);
              if (buf.byteLength === 0) continue;
              total += buf.byteLength;
              if (total > options.maxBytes) {
                res.destroy();
                throw new Error(`Audio download exceeded ${String(options.maxBytes)} byte limit.`);
              }
              yield buf;
            }
          } finally {
            if (idleTimer) clearTimeout(idleTimer);
            if (!res.destroyed) res.destroy();
          }
        })();

        resolve({
          format: options.format,
          ...(options.sampleRate !== undefined ? { sampleRate: options.sampleRate } : {}),
          chunks,
        });
      },
    );

    const headerTimer = setTimeout(() => {
      timedOut = true;
      req.destroy(new DOMException('Audio download header timed out', 'TimeoutError'));
    }, options.timeoutMs);
    headerTimer.unref?.();

    req.on('error', (err) => {
      clearTimeout(headerTimer);
      if (!settled) {
        settled = true;
        if (timedOut && !options.signal?.aborted) {
          reject(
            new ProviderError({
              code: 'timeout',
              provider: options.provider,
              message: `${options.provider} request timed out`,
            }),
          );
          return;
        }
        reject(wrapFetchError(options.provider, err, options.signal));
      }
    });

    req.end();
  });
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
    readonly pinnedDownloadImpl?: typeof pinnedHttpsAudioDownload;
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

  let pinnedRecords: readonly { readonly address: string; readonly family: number }[];
  const literalFamily = isIP(hostname);
  if (literalFamily !== 0) {
    if (isPrivateOrLoopbackIp(hostname)) {
      throw new ProviderError({
        code: 'ssrf_blocked',
        provider: options.provider,
        message: 'Refused private or loopback IP for TTS audio download.',
      });
    }
    pinnedRecords = [{ address: hostname, family: literalFamily }];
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
    pinnedRecords = records;
  }

  const maxBytes = options.maxBytes ?? MAX_SECONDARY_AUDIO_BYTES;
  const timeoutMs = options.timeoutMs ?? SECONDARY_DOWNLOAD_TIMEOUT_MS;

  // Use IP-pinned HTTPS transport in production when no custom fetchImpl or HTTPS proxy is active
  if (!options.fetchImpl && !hasHttpsProxyEnv()) {
    const pinnedImpl = options.pinnedDownloadImpl ?? pinnedHttpsAudioDownload;
    return pinnedImpl(parsed, hostname, pinnedRecords, {
      provider: options.provider,
      format: options.format,
      ...(options.sampleRate !== undefined ? { sampleRate: options.sampleRate } : {}),
      ...(options.signal ? { signal: options.signal } : {}),
      maxBytes,
      timeoutMs,
    });
  }

  const fetchImpl = options.fetchImpl ?? fetch;

  let response: Response;
  try {
    // Explicitly send NO Authorization header and refuse redirects
    response = await fetchWithHeaderTimeout(
      fetchImpl,
      parsed.toString(),
      {
        method: 'GET',
        redirect: 'error',
      },
      options.signal,
      timeoutMs,
    );
  } catch (err) {
    throw wrapFetchError(options.provider, err, options.signal);
  }

  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw classifyHttpError(options.provider, response.status, body, response.headers.get('retry-after'));
  }

  const contentLength = response.headers.get('content-length');
  if (contentLength && Number(contentLength) > maxBytes) {
    void response.body?.cancel().catch(() => {});
    throw new ProviderError({
      code: 'payload_too_large',
      provider: options.provider,
      message: `TTS audio download size (${contentLength} bytes) exceeds 10 MB limit.`,
    });
  }

  return {
    format: options.format,
    ...(options.sampleRate !== undefined ? { sampleRate: options.sampleRate } : {}),
    chunks: responseToAsyncChunks(response, {
      maxBytes,
      idleTimeoutMs: timeoutMs,
      provider: options.provider,
      ...(options.signal ? { signal: options.signal } : {}),
    }),
  };
}
