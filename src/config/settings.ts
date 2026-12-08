import { readFileSync } from 'node:fs';
import { lstat, mkdir, readFile, readlink, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { homedir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';

export type InputMode = 'manual' | 'vad';
export type DuplexMode = 'half' | 'full';
export type DispatchMode = 'direct' | 'confirm';
export type BusyDeliveryMode = 'followUp' | 'steer' | 'editor';
export type AudioProviderId = 'dashscope' | 'qwen-token-plan' | 'openrouter';
export type AsrProviderId = AudioProviderId | 'local-http';
export type SummarizerProviderId = AudioProviderId | 'pi' | 'none';
export type AudioFormat = 'mp3' | 'wav' | 'pcm' | 'ogg' | 'aac';
export type OpenRouterDataCollection = 'deny' | 'allow';

export interface VoiceSettings {
  readonly inputMode: InputMode;
  readonly shortcut: string;
  readonly dispatchMode: {
    readonly manual: DispatchMode;
    readonly vad: DispatchMode;
  };
  readonly busyDelivery: BusyDeliveryMode;
  readonly manual: {
    readonly minRecordingMs: number;
    readonly maxRecordingMs: number;
  };
  readonly asr: {
    readonly provider: AsrProviderId;
    readonly model: string;
    readonly language: string;
    readonly minRmsThreshold: number;
    readonly hallucinationFilter: boolean;
    readonly timeoutMs: number;
  };
  readonly summarizer: {
    readonly provider: SummarizerProviderId;
    readonly model: string;
    readonly timeoutMs: number;
    readonly maxTokens: number;
    readonly bypassMaxChars: number;
    readonly disableReasoning: boolean;
    readonly fallbackMaxChars: number;
  };
  readonly tts: {
    readonly provider: AudioProviderId;
    readonly model: string;
    readonly voice: string | null;
    readonly format: AudioFormat;
    readonly speed: number;
    readonly streaming: boolean;
    readonly timeoutMs: number;
  };
  readonly voiceInstructions: string;
  readonly vad: {
    readonly duplex: DuplexMode;
    readonly threshold: number;
    readonly silenceDurationMs: number;
    readonly prefixPaddingMs: number;
    readonly minSpeechMs: number;
    readonly bargeInMinSpeechMs: number;
    readonly echoCooldownMs: number;
    readonly maxUtteranceMs: number;
    readonly coalesceWindowMs: number;
  };
  readonly privacy: {
    readonly redactSecretsBeforeSummary: boolean;
    readonly openrouterDataCollection: OpenRouterDataCollection;
    readonly openrouterZdr: boolean;
  };
  readonly audio: {
    readonly captureCommand: readonly string[] | null;
    readonly playbackCommand: readonly string[] | null;
    readonly beepOnReady: boolean;
  };
  readonly showStatusLine: boolean;
  readonly endpoints: {
    readonly dashscopeBaseUrl: string;
    readonly dashscopeChatBaseUrl: string | null;
    readonly qwenTokenPlanBaseUrl: string;
    readonly qwenTokenPlanChatBaseUrl: string | null;
    readonly openrouterBaseUrl: string;
    readonly localAsrBaseUrl: string;
  };
}

export interface SecretFinding {
  readonly path: string;
  readonly reason: 'forbidden_key' | 'secret_value';
}

export interface LoadedSettings {
  readonly path: string;
  readonly loaded: boolean;
  readonly settings: VoiceSettings;
  readonly diagnostics: readonly string[];
  readonly secretFindings: readonly SecretFinding[];
}

export interface SaveSettingsOptions {
  readonly stripSecrets?: boolean;
}

export class SettingsSecurityError extends Error {
  readonly code = 'settings-secret';
  readonly findings: readonly SecretFinding[];

  constructor(message: string, findings: readonly SecretFinding[]) {
    super(message);
    this.name = 'SettingsSecurityError';
    this.findings = findings;
  }
}

export const BUILTIN_ENDPOINTS = {
  dashscopeBaseUrl: 'https://dashscope.aliyuncs.com',
  qwenTokenPlanBaseUrl: 'https://token-plan.maas.qianwenaiapi.com',
  openrouterBaseUrl: 'https://openrouter.ai/api/v1',
  localAsrBaseUrl: 'http://127.0.0.1:8787/v1',
} as const;

export const PROVIDER_PRESETS: Readonly<
  Record<
    AudioProviderId,
    {
      readonly asrModel: string;
      readonly summarizerModel: string;
      readonly ttsModel: string;
      readonly ttsVoice: string;
    }
  >
> = {
  dashscope: {
    asrModel: 'qwen-audio-3.0-asr-flash',
    summarizerModel: 'qwen-flash',
    ttsModel: 'qwen-audio-3.0-tts-plus',
    ttsVoice: 'longanlingxin',
  },
  'qwen-token-plan': {
    asrModel: 'qwen-audio-3.0-asr-flash',
    summarizerModel: 'qwen3.5-flash',
    ttsModel: 'qwen-audio-3.0-tts-plus',
    ttsVoice: 'longanlingxin',
  },
  openrouter: {
    asrModel: 'qwen/qwen-audio-3.1-asr-flash',
    summarizerModel: 'google/gemini-2.5-flash-lite',
    ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
    ttsVoice: 'longanhuan_v3.1',
  },
};

export const DEFAULT_SETTINGS: VoiceSettings = {
  inputMode: 'manual',
  shortcut: 'alt+m',
  dispatchMode: {
    manual: 'direct',
    vad: 'confirm',
  },
  busyDelivery: 'followUp',
  manual: {
    minRecordingMs: 250,
    maxRecordingMs: 120_000,
  },
  asr: {
    provider: 'dashscope',
    model: PROVIDER_PRESETS.dashscope.asrModel,
    language: 'auto',
    minRmsThreshold: 0.004,
    hallucinationFilter: true,
    timeoutMs: 20_000,
  },
  summarizer: {
    provider: 'dashscope',
    model: PROVIDER_PRESETS.dashscope.summarizerModel,
    timeoutMs: 6_000,
    maxTokens: 220,
    bypassMaxChars: 120,
    disableReasoning: true,
    fallbackMaxChars: 80,
  },
  tts: {
    provider: 'dashscope',
    model: PROVIDER_PRESETS.dashscope.ttsModel,
    voice: PROVIDER_PRESETS.dashscope.ttsVoice,
    format: 'mp3',
    speed: 1.0,
    streaming: true,
    timeoutMs: 20_000,
  },
  voiceInstructions: '自然口语、简洁直接，用1到3句话概括结果。',
  vad: {
    duplex: 'half',
    threshold: 0.5,
    silenceDurationMs: 1200,
    prefixPaddingMs: 300,
    minSpeechMs: 250,
    bargeInMinSpeechMs: 280,
    echoCooldownMs: 400,
    maxUtteranceMs: 60_000,
    coalesceWindowMs: 1500,
  },
  privacy: {
    redactSecretsBeforeSummary: true,
    openrouterDataCollection: 'deny',
    openrouterZdr: false,
  },
  audio: {
    captureCommand: null,
    playbackCommand: null,
    beepOnReady: false,
  },
  showStatusLine: true,
  endpoints: {
    dashscopeBaseUrl: BUILTIN_ENDPOINTS.dashscopeBaseUrl,
    dashscopeChatBaseUrl: null,
    qwenTokenPlanBaseUrl: BUILTIN_ENDPOINTS.qwenTokenPlanBaseUrl,
    qwenTokenPlanChatBaseUrl: null,
    openrouterBaseUrl: BUILTIN_ENDPOINTS.openrouterBaseUrl,
    localAsrBaseUrl: BUILTIN_ENDPOINTS.localAsrBaseUrl,
  },
};

const FORBIDDEN_SECRET_KEYS = new Set([
  'apikey',
  'api_key',
  'accesstoken',
  'access_token',
  'authtoken',
  'auth_token',
  'secret',
  'password',
  'authorization',
  'dashscope_api_key',
  'qwen_token_plan_api_key',
  'openrouter_api_key',
]);

const SECRET_VALUE_PATTERNS: readonly RegExp[] = [
  /^sk-[a-zA-Z0-9_-]{8,}/,
  /Bearer\s+[A-Za-z0-9._-]{6,}/i,
  /AKIA[0-9A-Z]{16}/,
  /-----BEGIN [A-Z ]+ KEY-----/,
  /:\/\/[^/\s@]+:[^/\s@]+@/,
];

const AUDIO_PROVIDERS = new Set<string>(['dashscope', 'qwen-token-plan', 'openrouter']);
const ASR_PROVIDERS = new Set<string>(['dashscope', 'qwen-token-plan', 'openrouter', 'local-http']);
const SUMMARIZER_PROVIDERS = new Set<string>(['dashscope', 'qwen-token-plan', 'openrouter', 'pi', 'none']);
const AUDIO_FORMATS = new Set<string>(['mp3', 'wav', 'pcm', 'ogg', 'aac']);

export function resolveSettingsPath(
  env: Readonly<Record<string, string | undefined>> = process.env,
): string {
  const xdg = env.XDG_CONFIG_HOME?.trim();
  const base = xdg && xdg.length > 0 ? xdg : join(homedir(), '.config');
  return join(base, 'pi-voice-bridge', 'settings.json');
}

const VALID_SHORTCUT_MODIFIERS = new Set(['ctrl', 'alt', 'shift', 'super']);
const VALID_FUNCTION_KEYS = new Set([
  'f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7', 'f8', 'f9', 'f10', 'f11', 'f12',
]);
const VALID_NAMED_KEYS = new Set([
  ...VALID_FUNCTION_KEYS,
  'space', 'tab', 'enter', 'return', 'backspace', 'delete', 'insert',
  'home', 'end', 'pageup', 'pagedown', 'up', 'down', 'left', 'right',
]);
const VALID_SYMBOL_KEYS = new Set([
  '`', '-', '=', '[', ']', '\\', ';', "'", ',', '.', '/',
]);
const RESERVED_HOST_SHORTCUTS = new Set(['ctrl+c', 'ctrl+d', 'ctrl+z', 'escape', 'esc', 'enter', 'return']);

/**
 * Validates and normalizes a Pi shortcut key identifier (e.g. "alt+m", "ctrl+alt+v", "f2").
 * Rejects bare printable characters (which would hijack typing), unknown tokens, and reserved host keys.
 */
export function validateShortcut(
  raw: string,
): { readonly ok: true; readonly shortcut: string } | { readonly ok: false; readonly reason: string } {
  const normalized = raw.trim().toLowerCase();
  if (!normalized) return { ok: false, reason: 'shortcut is empty' };
  if (/\s/.test(normalized)) return { ok: false, reason: 'shortcut cannot contain whitespace' };

  const parts = normalized.split('+');
  if (parts.some((p) => p.length === 0)) {
    return { ok: false, reason: 'shortcut has empty key segment' };
  }

  const baseKey = parts[parts.length - 1]!;
  const modifiers = parts.slice(0, -1);
  const seenMods = new Set<string>();
  for (const mod of modifiers) {
    if (!VALID_SHORTCUT_MODIFIERS.has(mod)) {
      return { ok: false, reason: `unknown modifier "${mod}" (use ctrl, alt, shift, super)` };
    }
    if (seenMods.has(mod)) {
      return { ok: false, reason: `duplicate modifier "${mod}"` };
    }
    seenMods.add(mod);
  }

  const isSingleAlnum = baseKey.length === 1 && /^[a-z0-9]$/.test(baseKey);
  const isSingleSymbol = baseKey.length === 1 && VALID_SYMBOL_KEYS.has(baseKey);
  const isNamed = VALID_NAMED_KEYS.has(baseKey);
  if (!isSingleAlnum && !isSingleSymbol && !isNamed) {
    return { ok: false, reason: `unsupported key "${baseKey}"` };
  }

  // Require at least one modifier unless binding a function key (f1..f12) so bare letters/keys don't hijack typing
  if (modifiers.length === 0 && !VALID_FUNCTION_KEYS.has(baseKey)) {
    return { ok: false, reason: `key "${baseKey}" requires a modifier (e.g. alt+${baseKey}) or use f1..f12` };
  }

  const canonical = [...modifiers, baseKey].join('+');
  if (RESERVED_HOST_SHORTCUTS.has(canonical)) {
    return { ok: false, reason: `"${canonical}" conflicts with a reserved Pi shortcut` };
  }

  return { ok: true, shortcut: canonical };
}

/**
 * Lightweight synchronous shortcut reader for extension factory load time so
 * `pi.registerShortcut(...)` honors user-configured shortcuts after `/reload`.
 */
export function readShortcutSync(path = resolveSettingsPath()): string {
  try {
    const parsed: unknown = JSON.parse(readFileSync(path, 'utf8'));
    if (isRecord(parsed) && typeof parsed.shortcut === 'string' && parsed.shortcut.trim().length > 0) {
      const checked = validateShortcut(parsed.shortcut);
      if (checked.ok) return checked.shortcut;
    }
  } catch {
    // Missing or malformed settings fall back safely to default shortcut
  }
  return DEFAULT_SETTINGS.shortcut;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isForbiddenKey(key: string): boolean {
  const normalized = key.trim().toLowerCase().replaceAll('-', '_');
  return FORBIDDEN_SECRET_KEYS.has(normalized);
}

function isSecretValue(value: unknown): boolean {
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  return SECRET_VALUE_PATTERNS.some((pattern) => pattern.test(trimmed));
}

export function scanSecrets(value: unknown, prefix = ''): SecretFinding[] {
  const findings: SecretFinding[] = [];

  if (Array.isArray(value)) {
    value.forEach((item, index) => {
      const path = `${prefix}[${String(index)}]`;
      if (isSecretValue(item)) {
        findings.push({ path, reason: 'secret_value' });
      } else if (isRecord(item) || Array.isArray(item)) {
        findings.push(...scanSecrets(item, path));
      }
    });
    return findings;
  }

  if (!isRecord(value)) return findings;

  for (const [key, entry] of Object.entries(value)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (isForbiddenKey(key)) {
      findings.push({ path, reason: 'forbidden_key' });
      continue;
    }
    if (isSecretValue(entry)) {
      findings.push({ path, reason: 'secret_value' });
      continue;
    }
    if (isRecord(entry) || Array.isArray(entry)) {
      findings.push(...scanSecrets(entry, path));
    }
  }

  return findings;
}

const COMMAND_ARRAY_KEYS = new Set(['captureCommand', 'playbackCommand']);

export function stripSecretEntries(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value
      .filter((item) => !isSecretValue(item))
      .map((item) => (isRecord(item) || Array.isArray(item) ? stripSecretEntries(item) : item));
  }
  if (!isRecord(value)) return value;

  const cleaned: Record<string, unknown> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (isForbiddenKey(key) || isSecretValue(entry)) continue;
    // Never delete individual arguments from command arrays (which would shift CLI flags); reset whole command to null (L-14).
    if (COMMAND_ARRAY_KEYS.has(key) && Array.isArray(entry) && entry.some((item) => isSecretValue(item))) {
      cleaned[key] = null;
      continue;
    }
    cleaned[key] = isRecord(entry) || Array.isArray(entry) ? stripSecretEntries(entry) : entry;
  }
  return cleaned;
}

export function validateHttpsUrl(raw: string): { ok: true; url: string } | { ok: false; reason: string } {
  const trimmed = raw.trim();
  if (!trimmed) return { ok: false, reason: 'URL is empty' };
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, reason: 'URL is malformed' };
  }
  if (parsed.protocol !== 'https:') {
    return { ok: false, reason: 'Only https:// URLs are allowed for cloud endpoints' };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, reason: 'URL must not contain embedded credentials' };
  }
  return { ok: true, url: parsed.toString().replace(/\/+$/, '') };
}

function isLoopbackHost(hostname: string): boolean {
  const bare = hostname.replace(/^\[|\]$/g, '').toLowerCase();
  return bare === '127.0.0.1' || bare === 'localhost' || bare === '::1';
}

export function validateLocalOrHttpsUrl(
  raw: string,
): { ok: true; url: string } | { ok: false; reason: string } {
  const trimmed = raw.trim();
  if (!trimmed) return { ok: false, reason: 'URL is empty' };
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, reason: 'URL is malformed' };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, reason: 'URL must not contain embedded credentials' };
  }
  if (parsed.protocol === 'https:') {
    return { ok: true, url: parsed.toString().replace(/\/+$/, '') };
  }
  if (parsed.protocol === 'http:' && isLoopbackHost(parsed.hostname)) {
    return { ok: true, url: parsed.toString().replace(/\/+$/, '') };
  }
  return {
    ok: false,
    reason: 'Local ASR URL must use http:// on loopback (127.0.0.1 / localhost / ::1) or https://',
  };
}

export function resolveLocalEndpointUrl(
  envValue: string | undefined,
  settingValue: string | null | undefined,
  fallback: string,
  label: string,
): { readonly url: string; readonly diagnostic?: string } {
  if (envValue !== undefined && envValue.trim().length > 0) {
    const checked = validateLocalOrHttpsUrl(envValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: fallback,
      diagnostic: `Invalid ${label} environment URL (${checked.reason}); falling back to ${fallback}.`,
    };
  }
  if (settingValue !== undefined && settingValue !== null && settingValue.trim().length > 0) {
    const checked = validateLocalOrHttpsUrl(settingValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: fallback,
      diagnostic: `Invalid ${label} setting URL (${checked.reason}); falling back to ${fallback}.`,
    };
  }
  return { url: fallback };
}

export function resolveEndpointUrl(
  envValue: string | undefined,
  settingValue: string | null | undefined,
  fallback: string,
  label: string,
): { readonly url: string; readonly diagnostic?: string } {
  if (envValue !== undefined && envValue.trim().length > 0) {
    const checked = validateHttpsUrl(envValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: fallback,
      diagnostic: `Invalid ${label} environment URL (${checked.reason}); falling back to ${fallback}.`,
    };
  }
  if (settingValue !== undefined && settingValue !== null && settingValue.trim().length > 0) {
    const checked = validateHttpsUrl(settingValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: fallback,
      diagnostic: `Invalid ${label} setting URL (${checked.reason}); falling back to ${fallback}.`,
    };
  }
  return { url: fallback };
}

export function resolveOptionalEndpointUrl(
  envValue: string | undefined,
  settingValue: string | null | undefined,
  label: string,
): { readonly url: string | null; readonly diagnostic?: string } {
  if (envValue !== undefined && envValue.trim().length > 0) {
    const checked = validateHttpsUrl(envValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: null,
      diagnostic: `Invalid ${label} environment URL (${checked.reason}); ignoring.`,
    };
  }
  if (settingValue !== undefined && settingValue !== null && settingValue.trim().length > 0) {
    const checked = validateHttpsUrl(settingValue);
    if (checked.ok) return { url: checked.url };
    return {
      url: null,
      diagnostic: `Invalid ${label} setting URL (${checked.reason}); ignoring.`,
    };
  }
  return { url: null };
}

function readEnum<T extends string>(
  raw: unknown,
  allowed: ReadonlySet<string>,
  fallback: T,
  label: string,
  diagnostics: string[],
): T {
  if (raw === undefined) return fallback;
  if (typeof raw === 'string' && allowed.has(raw)) return raw as T;
  diagnostics.push(`Invalid ${label}; using "${fallback}".`);
  return fallback;
}

function readBoolean(
  raw: unknown,
  fallback: boolean,
  label: string,
  diagnostics: string[],
): boolean {
  if (raw === undefined) return fallback;
  if (typeof raw === 'boolean') return raw;
  diagnostics.push(`Invalid ${label}; using ${String(fallback)}.`);
  return fallback;
}

function readBoundedNumber(
  raw: unknown,
  min: number,
  max: number,
  integer: boolean,
  fallback: number,
  label: string,
  diagnostics: string[],
): number {
  if (raw === undefined) return fallback;
  if (typeof raw === 'number' && Number.isFinite(raw) && raw >= min && raw <= max) {
    if (!integer || Number.isInteger(raw)) return raw;
  }
  diagnostics.push(`Invalid ${label} (expected ${min}..${max}); using ${String(fallback)}.`);
  return fallback;
}

function readNonEmptyString(
  raw: unknown,
  fallback: string,
  label: string,
  diagnostics: string[],
): string {
  if (raw === undefined) return fallback;
  if (typeof raw === 'string' && raw.trim().length > 0) return raw.trim();
  diagnostics.push(`Invalid ${label}; using "${fallback}".`);
  return fallback;
}

function readNullableString(
  raw: unknown,
  fallback: string | null,
  label: string,
  diagnostics: string[],
): string | null {
  if (raw === undefined) return fallback;
  if (raw === null) return null;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  diagnostics.push(`Invalid ${label}; ignoring.`);
  return fallback;
}

function readCommandArray(
  raw: unknown,
  label: string,
  diagnostics: string[],
): readonly string[] | null {
  if (raw === undefined || raw === null) return null;
  if (Array.isArray(raw) && raw.length > 0 && raw.every((part) => typeof part === 'string' && part.length > 0)) {
    return [...(raw as string[])];
  }
  diagnostics.push(`Invalid ${label} (expected non-empty string array or null); using default.`);
  return null;
}

export function normalizeSettings(raw: unknown): {
  readonly settings: VoiceSettings;
  readonly diagnostics: readonly string[];
  readonly secretFindings: readonly SecretFinding[];
} {
  const diagnostics: string[] = [];
  const secretFindings = scanSecrets(raw);
  let resetCaptureCommandForSecret = false;
  let resetPlaybackCommandForSecret = false;
  for (const finding of secretFindings) {
    if (finding.path.startsWith('audio.captureCommand[')) resetCaptureCommandForSecret = true;
    if (finding.path.startsWith('audio.playbackCommand[')) resetPlaybackCommandForSecret = true;
    diagnostics.push(
      `Ignored sensitive settings field "${finding.path}" (${finding.reason}). Move credentials to environment variables.`,
    );
  }
  if (resetCaptureCommandForSecret) {
    diagnostics.push('Reset audio.captureCommand to default because an argument contained embedded credentials.');
  }
  if (resetPlaybackCommandForSecret) {
    diagnostics.push('Reset audio.playbackCommand to default because an argument contained embedded credentials.');
  }

  const sanitized = stripSecretEntries(raw);
  const obj = isRecord(sanitized) ? sanitized : {};
  const dispatch = isRecord(obj.dispatchMode) ? obj.dispatchMode : {};
  const manual = isRecord(obj.manual) ? obj.manual : {};
  const asr = isRecord(obj.asr) ? obj.asr : {};
  const summarizer = isRecord(obj.summarizer) ? obj.summarizer : {};
  const tts = isRecord(obj.tts) ? obj.tts : {};
  const vad = isRecord(obj.vad) ? obj.vad : {};
  const privacy = isRecord(obj.privacy) ? obj.privacy : {};
  const audio = isRecord(obj.audio) ? obj.audio : {};
  const endpoints = isRecord(obj.endpoints) ? obj.endpoints : {};

  const dashUrl = resolveEndpointUrl(
    undefined,
    typeof endpoints.dashscopeBaseUrl === 'string' ? endpoints.dashscopeBaseUrl : undefined,
    DEFAULT_SETTINGS.endpoints.dashscopeBaseUrl,
    'endpoints.dashscopeBaseUrl',
  );
  if (dashUrl.diagnostic) diagnostics.push(dashUrl.diagnostic);

  const tokenPlanUrl = resolveEndpointUrl(
    undefined,
    typeof endpoints.qwenTokenPlanBaseUrl === 'string' ? endpoints.qwenTokenPlanBaseUrl : undefined,
    DEFAULT_SETTINGS.endpoints.qwenTokenPlanBaseUrl,
    'endpoints.qwenTokenPlanBaseUrl',
  );
  if (tokenPlanUrl.diagnostic) diagnostics.push(tokenPlanUrl.diagnostic);

  const openrouterUrl = resolveEndpointUrl(
    undefined,
    typeof endpoints.openrouterBaseUrl === 'string' ? endpoints.openrouterBaseUrl : undefined,
    DEFAULT_SETTINGS.endpoints.openrouterBaseUrl,
    'endpoints.openrouterBaseUrl',
  );
  if (openrouterUrl.diagnostic) diagnostics.push(openrouterUrl.diagnostic);

  const localAsrUrl = resolveLocalEndpointUrl(
    undefined,
    typeof endpoints.localAsrBaseUrl === 'string' ? endpoints.localAsrBaseUrl : undefined,
    DEFAULT_SETTINGS.endpoints.localAsrBaseUrl,
    'endpoints.localAsrBaseUrl',
  );
  if (localAsrUrl.diagnostic) diagnostics.push(localAsrUrl.diagnostic);

  let dashscopeChatBaseUrl: string | null = null;
  if (endpoints.dashscopeChatBaseUrl !== undefined && endpoints.dashscopeChatBaseUrl !== null) {
    if (typeof endpoints.dashscopeChatBaseUrl === 'string' && endpoints.dashscopeChatBaseUrl.trim().length > 0) {
      const checked = validateHttpsUrl(endpoints.dashscopeChatBaseUrl);
      if (checked.ok) {
        dashscopeChatBaseUrl = checked.url;
      } else {
        diagnostics.push(`Invalid endpoints.dashscopeChatBaseUrl (${checked.reason}); ignoring.`);
      }
    } else if (typeof endpoints.dashscopeChatBaseUrl !== 'string') {
      diagnostics.push('Invalid endpoints.dashscopeChatBaseUrl; ignoring.');
    }
  }

  let qwenTokenPlanChatBaseUrl: string | null = null;
  if (endpoints.qwenTokenPlanChatBaseUrl !== undefined && endpoints.qwenTokenPlanChatBaseUrl !== null) {
    if (
      typeof endpoints.qwenTokenPlanChatBaseUrl === 'string' &&
      endpoints.qwenTokenPlanChatBaseUrl.trim().length > 0
    ) {
      const checked = validateHttpsUrl(endpoints.qwenTokenPlanChatBaseUrl);
      if (checked.ok) {
        qwenTokenPlanChatBaseUrl = checked.url;
      } else {
        diagnostics.push(`Invalid endpoints.qwenTokenPlanChatBaseUrl (${checked.reason}); ignoring.`);
      }
    } else if (typeof endpoints.qwenTokenPlanChatBaseUrl !== 'string') {
      diagnostics.push('Invalid endpoints.qwenTokenPlanChatBaseUrl; ignoring.');
    }
  }

  if (endpoints.qwenChatBaseUrl !== undefined && endpoints.qwenChatBaseUrl !== null) {
    diagnostics.push(
      'Deprecated endpoints.qwenChatBaseUrl is ignored to prevent cross-provider key leakage; configure endpoints.dashscopeChatBaseUrl or endpoints.qwenTokenPlanChatBaseUrl instead.',
    );
  }

  const minRecordingMs = readBoundedNumber(
    manual.minRecordingMs,
    50,
    5_000,
    true,
    DEFAULT_SETTINGS.manual.minRecordingMs,
    'manual.minRecordingMs',
    diagnostics,
  );
  const maxRecordingMs = readBoundedNumber(
    manual.maxRecordingMs,
    Math.max(1_000, minRecordingMs),
    180_000,
    true,
    DEFAULT_SETTINGS.manual.maxRecordingMs,
    'manual.maxRecordingMs',
    diagnostics,
  );

  let shortcut = DEFAULT_SETTINGS.shortcut;
  if (obj.shortcut !== undefined) {
    if (typeof obj.shortcut === 'string') {
      const checked = validateShortcut(obj.shortcut);
      if (checked.ok) {
        shortcut = checked.shortcut;
      } else {
        diagnostics.push(`Invalid shortcut "${obj.shortcut}" (${checked.reason}); using "${DEFAULT_SETTINGS.shortcut}".`);
      }
    } else {
      diagnostics.push(`Invalid shortcut; using "${DEFAULT_SETTINGS.shortcut}".`);
    }
  }

  const settings: VoiceSettings = {
    inputMode: readEnum(obj.inputMode, new Set(['manual', 'vad']), DEFAULT_SETTINGS.inputMode, 'inputMode', diagnostics),
    shortcut,
    dispatchMode: {
      manual: readEnum(
        dispatch.manual,
        new Set(['direct', 'confirm']),
        DEFAULT_SETTINGS.dispatchMode.manual,
        'dispatchMode.manual',
        diagnostics,
      ),
      vad: readEnum(
        dispatch.vad,
        new Set(['direct', 'confirm']),
        DEFAULT_SETTINGS.dispatchMode.vad,
        'dispatchMode.vad',
        diagnostics,
      ),
    },
    busyDelivery: readEnum(
      obj.busyDelivery,
      new Set(['followUp', 'steer', 'editor']),
      DEFAULT_SETTINGS.busyDelivery,
      'busyDelivery',
      diagnostics,
    ),
    manual: {
      minRecordingMs,
      maxRecordingMs,
    },
    asr: {
      provider: readEnum(asr.provider, ASR_PROVIDERS, DEFAULT_SETTINGS.asr.provider, 'asr.provider', diagnostics),
      model: readNonEmptyString(asr.model, DEFAULT_SETTINGS.asr.model, 'asr.model', diagnostics),
      language: readNonEmptyString(asr.language, DEFAULT_SETTINGS.asr.language, 'asr.language', diagnostics),
      minRmsThreshold: readBoundedNumber(
        asr.minRmsThreshold,
        0,
        0.5,
        false,
        DEFAULT_SETTINGS.asr.minRmsThreshold,
        'asr.minRmsThreshold',
        diagnostics,
      ),
      hallucinationFilter: readBoolean(
        asr.hallucinationFilter,
        DEFAULT_SETTINGS.asr.hallucinationFilter,
        'asr.hallucinationFilter',
        diagnostics,
      ),
      timeoutMs: readBoundedNumber(
        asr.timeoutMs,
        1_000,
        120_000,
        true,
        DEFAULT_SETTINGS.asr.timeoutMs,
        'asr.timeoutMs',
        diagnostics,
      ),
    },
    summarizer: {
      provider: readEnum(
        summarizer.provider,
        SUMMARIZER_PROVIDERS,
        DEFAULT_SETTINGS.summarizer.provider,
        'summarizer.provider',
        diagnostics,
      ),
      model: readNonEmptyString(summarizer.model, DEFAULT_SETTINGS.summarizer.model, 'summarizer.model', diagnostics),
      timeoutMs: readBoundedNumber(
        summarizer.timeoutMs,
        1_000,
        60_000,
        true,
        DEFAULT_SETTINGS.summarizer.timeoutMs,
        'summarizer.timeoutMs',
        diagnostics,
      ),
      maxTokens: readBoundedNumber(
        summarizer.maxTokens,
        32,
        1024,
        true,
        DEFAULT_SETTINGS.summarizer.maxTokens,
        'summarizer.maxTokens',
        diagnostics,
      ),
      bypassMaxChars: readBoundedNumber(
        summarizer.bypassMaxChars,
        0,
        1000,
        true,
        DEFAULT_SETTINGS.summarizer.bypassMaxChars,
        'summarizer.bypassMaxChars',
        diagnostics,
      ),
      disableReasoning: readBoolean(
        summarizer.disableReasoning,
        DEFAULT_SETTINGS.summarizer.disableReasoning,
        'summarizer.disableReasoning',
        diagnostics,
      ),
      fallbackMaxChars: readBoundedNumber(
        summarizer.fallbackMaxChars,
        20,
        500,
        true,
        DEFAULT_SETTINGS.summarizer.fallbackMaxChars,
        'summarizer.fallbackMaxChars',
        diagnostics,
      ),
    },
    tts: {
      provider: readEnum(tts.provider, AUDIO_PROVIDERS, DEFAULT_SETTINGS.tts.provider, 'tts.provider', diagnostics),
      model: readNonEmptyString(tts.model, DEFAULT_SETTINGS.tts.model, 'tts.model', diagnostics),
      voice: readNullableString(tts.voice, DEFAULT_SETTINGS.tts.voice, 'tts.voice', diagnostics),
      format: readEnum(tts.format, AUDIO_FORMATS, DEFAULT_SETTINGS.tts.format, 'tts.format', diagnostics),
      speed: readBoundedNumber(tts.speed, 0.5, 2.0, false, DEFAULT_SETTINGS.tts.speed, 'tts.speed', diagnostics),
      streaming: readBoolean(tts.streaming, DEFAULT_SETTINGS.tts.streaming, 'tts.streaming', diagnostics),
      timeoutMs: readBoundedNumber(
        tts.timeoutMs,
        1_000,
        120_000,
        true,
        DEFAULT_SETTINGS.tts.timeoutMs,
        'tts.timeoutMs',
        diagnostics,
      ),
    },
    voiceInstructions:
      typeof obj.voiceInstructions === 'string'
        ? obj.voiceInstructions.trim()
        : DEFAULT_SETTINGS.voiceInstructions,
    vad: {
      duplex: readEnum(vad.duplex, new Set(['half', 'full']), DEFAULT_SETTINGS.vad.duplex, 'vad.duplex', diagnostics),
      threshold: readBoundedNumber(
        vad.threshold,
        0.2,
        0.95,
        false,
        DEFAULT_SETTINGS.vad.threshold,
        'vad.threshold',
        diagnostics,
      ),
      silenceDurationMs: readBoundedNumber(
        vad.silenceDurationMs,
        200,
        5_000,
        true,
        DEFAULT_SETTINGS.vad.silenceDurationMs,
        'vad.silenceDurationMs',
        diagnostics,
      ),
      prefixPaddingMs: readBoundedNumber(
        vad.prefixPaddingMs,
        0,
        2_000,
        true,
        DEFAULT_SETTINGS.vad.prefixPaddingMs,
        'vad.prefixPaddingMs',
        diagnostics,
      ),
      minSpeechMs: readBoundedNumber(
        vad.minSpeechMs,
        64,
        3_000,
        true,
        DEFAULT_SETTINGS.vad.minSpeechMs,
        'vad.minSpeechMs',
        diagnostics,
      ),
      bargeInMinSpeechMs: readBoundedNumber(
        vad.bargeInMinSpeechMs,
        64,
        2_000,
        true,
        DEFAULT_SETTINGS.vad.bargeInMinSpeechMs,
        'vad.bargeInMinSpeechMs',
        diagnostics,
      ),
      echoCooldownMs: readBoundedNumber(
        vad.echoCooldownMs,
        0,
        3_000,
        true,
        DEFAULT_SETTINGS.vad.echoCooldownMs,
        'vad.echoCooldownMs',
        diagnostics,
      ),
      maxUtteranceMs: readBoundedNumber(
        vad.maxUtteranceMs,
        3_000,
        180_000,
        true,
        DEFAULT_SETTINGS.vad.maxUtteranceMs,
        'vad.maxUtteranceMs',
        diagnostics,
      ),
      coalesceWindowMs: readBoundedNumber(
        vad.coalesceWindowMs,
        0,
        5_000,
        true,
        DEFAULT_SETTINGS.vad.coalesceWindowMs,
        'vad.coalesceWindowMs',
        diagnostics,
      ),
    },
    privacy: {
      redactSecretsBeforeSummary: readBoolean(
        privacy.redactSecretsBeforeSummary,
        DEFAULT_SETTINGS.privacy.redactSecretsBeforeSummary,
        'privacy.redactSecretsBeforeSummary',
        diagnostics,
      ),
      openrouterDataCollection: readEnum(
        privacy.openrouterDataCollection,
        new Set(['deny', 'allow']),
        DEFAULT_SETTINGS.privacy.openrouterDataCollection,
        'privacy.openrouterDataCollection',
        diagnostics,
      ),
      openrouterZdr: readBoolean(
        privacy.openrouterZdr,
        DEFAULT_SETTINGS.privacy.openrouterZdr,
        'privacy.openrouterZdr',
        diagnostics,
      ),
    },
    audio: {
      captureCommand: readCommandArray(audio.captureCommand, 'audio.captureCommand', diagnostics),
      playbackCommand: readCommandArray(audio.playbackCommand, 'audio.playbackCommand', diagnostics),
      beepOnReady: readBoolean(
        audio.beepOnReady,
        DEFAULT_SETTINGS.audio.beepOnReady,
        'audio.beepOnReady',
        diagnostics,
      ),
    },
    showStatusLine: readBoolean(
      obj.showStatusLine,
      DEFAULT_SETTINGS.showStatusLine,
      'showStatusLine',
      diagnostics,
    ),
    endpoints: {
      dashscopeBaseUrl: dashUrl.url,
      dashscopeChatBaseUrl,
      qwenTokenPlanBaseUrl: tokenPlanUrl.url,
      qwenTokenPlanChatBaseUrl,
      openrouterBaseUrl: openrouterUrl.url,
      localAsrBaseUrl: localAsrUrl.url,
    },
  };

  return { settings, diagnostics, secretFindings };
}

export async function loadSettings(
  path = resolveSettingsPath(),
): Promise<LoadedSettings> {
  let rawText: string;
  try {
    rawText = await readFile(path, 'utf8');
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === 'ENOENT') {
      return {
        path,
        loaded: false,
        settings: DEFAULT_SETTINGS,
        diagnostics: [],
        secretFindings: [],
      };
    }
    const message = err instanceof Error ? err.message : String(err);
    return {
      path,
      loaded: false,
      settings: DEFAULT_SETTINGS,
      diagnostics: [`Failed to read voice settings: ${message}`],
      secretFindings: [],
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return {
      path,
      loaded: false,
      settings: DEFAULT_SETTINGS,
      diagnostics: ['Voice settings JSON is malformed; using defaults.'],
      secretFindings: [],
    };
  }

  if (!isRecord(parsed)) {
    return {
      path,
      loaded: false,
      settings: DEFAULT_SETTINGS,
      diagnostics: ['Voice settings must be a JSON object; using defaults.'],
      secretFindings: [],
    };
  }

  const normalized = normalizeSettings(parsed);
  return {
    path,
    loaded: true,
    settings: normalized.settings,
    diagnostics: normalized.diagnostics,
    secretFindings: normalized.secretFindings,
  };
}

async function resolveAtomicWriteTarget(path: string): Promise<string> {
  const MAX_SYMLINK_HOPS = 40;
  let current = path;
  for (let hop = 0; hop < MAX_SYMLINK_HOPS; hop += 1) {
    try {
      const info = await lstat(current);
      if (!info.isSymbolicLink()) {
        return await realpath(current);
      }
      const linkTarget = await readlink(current);
      current = resolve(dirname(current), linkTarget);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === 'ENOENT') {
        const targetParent = dirname(current);
        await mkdir(targetParent, { recursive: true, mode: 0o700 });
        const resolvedParent = await realpath(targetParent);
        return join(resolvedParent, basename(current));
      }
      throw err;
    }
  }
  throw new Error(`Too many levels of symbolic links while resolving settings path: ${path}`);
}

export async function saveSettings(
  next: VoiceSettings,
  path = resolveSettingsPath(),
  options: SaveSettingsOptions = {},
): Promise<VoiceSettings> {
  const nextSecrets = scanSecrets(next);
  if (nextSecrets.length > 0 && !options.stripSecrets) {
    throw new SettingsSecurityError(
      `Refused to save settings containing sensitive fields: ${nextSecrets.map((f) => f.path).join(', ')}`,
      nextSecrets,
    );
  }

  let existingObject: Record<string, unknown> = {};
  try {
    const rawText = await readFile(path, 'utf8');
    const parsed: unknown = JSON.parse(rawText);
    if (!isRecord(parsed)) {
      throw new Error('Existing settings file is not a JSON object; left unchanged.');
    }
    const existingSecrets = scanSecrets(parsed);
    if (existingSecrets.length > 0 && !options.stripSecrets) {
      throw new SettingsSecurityError(
        `Existing settings file contains sensitive fields: ${existingSecrets.map((f) => f.path).join(', ')}. Remove them or confirm stripping before saving.`,
        existingSecrets,
      );
    }
    existingObject = (options.stripSecrets ? stripSecretEntries(parsed) : parsed) as Record<
      string,
      unknown
    >;
  } catch (err) {
    if (err instanceof SettingsSecurityError) throw err;
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code !== 'ENOENT') {
      throw err instanceof Error ? err : new Error(String(err));
    }
  }

  const normalized = normalizeSettings(options.stripSecrets ? stripSecretEntries(next) : next);
  const merged = { ...existingObject, ...normalized.settings };
  const targetPath = await resolveAtomicWriteTarget(path);
  const targetDir = dirname(targetPath);
  await mkdir(targetDir, { recursive: true, mode: 0o700 });

  const tmpPath = join(targetDir, `.settings.${randomUUID()}.tmp`);
  try {
    await writeFile(tmpPath, `${JSON.stringify(merged, null, 2)}\n`, {
      mode: 0o600,
      flag: 'wx',
    });
    await rename(tmpPath, targetPath);
  } finally {
    await rm(tmpPath, { force: true });
  }

  return normalized.settings;
}
