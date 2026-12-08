import {
  BUILTIN_ENDPOINTS,
  resolveEndpointUrl,
  resolveLocalEndpointUrl,
  resolveOptionalEndpointUrl,
  type AudioProviderId,
  type SummarizerProviderId,
  type VoiceSettings,
} from '../config/settings.ts';
import {
  assertSupportedDashScopeTtsModel,
  createDashScopeAsrProvider,
  createDashScopeSummarizerProvider,
  createDashScopeTtsProvider,
  validateDashScopeKeyPrefix,
  type DashScopeClientConfig,
  type DashScopeProviderId,
} from './dashscope.ts';
import { createLocalHttpAsrProvider } from './local-http.ts';
import {
  createOpenRouterAsrProvider,
  createOpenRouterSummarizerProvider,
  createOpenRouterTtsProvider,
  type OpenRouterClientConfig,
} from './openrouter.ts';
import {
  createNoneSummarizerProvider,
  createPiSummarizerProvider,
  type PiCompleteFn,
} from './pi-summarizer.ts';
import {
  ProviderError,
  type AsrProvider,
  type DnsLookupLike,
  type FetchLike,
  type SummarizerProvider,
  type TtsProvider,
} from './types.ts';

export interface ProviderBundle {
  readonly asr: AsrProvider;
  readonly summarizer: SummarizerProvider;
  readonly tts: TtsProvider;
  readonly warnings: readonly string[];
}

export interface BuildProvidersOptions {
  readonly settings: VoiceSettings;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly piComplete?: PiCompleteFn;
  readonly fetchImpl?: FetchLike;
  readonly lookupImpl?: DnsLookupLike;
}

const ENV_KEY_BY_PROVIDER: Readonly<Record<AudioProviderId, string>> = {
  dashscope: 'DASHSCOPE_API_KEY',
  'qwen-token-plan': 'QWEN_TOKEN_PLAN_API_KEY',
  openrouter: 'OPENROUTER_API_KEY',
};

function availableKeyHints(env: Readonly<Record<string, string | undefined>>): string {
  const present = (Object.entries(ENV_KEY_BY_PROVIDER) as [AudioProviderId, string][])
    .filter(([, envName]) => Boolean(env[envName]?.trim()))
    .map(([id, envName]) => `${id} (${envName})`);
  return present.length > 0
    ? ` Detected keys in environment: ${present.join(', ')}. Use /voice settings to switch providers.`
    : '';
}

function requireApiKey(
  provider: AudioProviderId,
  env: Readonly<Record<string, string | undefined>>,
): string {
  const envName = ENV_KEY_BY_PROVIDER[provider];
  const value = env[envName]?.trim();
  if (!value) {
    throw new ProviderError({
      code: 'auth',
      provider,
      message: `Missing ${envName} in environment for provider "${provider}".${availableKeyHints(env)}`,
    });
  }
  return value;
}

function buildDashScopeConfig(
  id: DashScopeProviderId,
  settings: VoiceSettings,
  env: Readonly<Record<string, string | undefined>>,
  warnings: string[],
  fetchImpl?: FetchLike,
  lookupImpl?: DnsLookupLike,
): DashScopeClientConfig {
  const apiKey = requireApiKey(id, env);
  const check = validateDashScopeKeyPrefix(id, apiKey);
  if (check.error) {
    throw new ProviderError({ code: 'auth', provider: id, message: check.error });
  }
  if (check.warning) warnings.push(check.warning);

  const envUrl = id === 'dashscope' ? env.DASHSCOPE_BASE_URL : env.QWEN_TOKEN_PLAN_BASE_URL;
  const settingUrl =
    id === 'dashscope' ? settings.endpoints.dashscopeBaseUrl : settings.endpoints.qwenTokenPlanBaseUrl;
  const builtinUrl =
    id === 'dashscope' ? BUILTIN_ENDPOINTS.dashscopeBaseUrl : BUILTIN_ENDPOINTS.qwenTokenPlanBaseUrl;
  const resolved = resolveEndpointUrl(envUrl, settingUrl, builtinUrl, `${id} baseUrl`);
  if (resolved.diagnostic) warnings.push(resolved.diagnostic);

  const envChatUrl =
    id === 'dashscope' ? env.DASHSCOPE_CHAT_BASE_URL : env.QWEN_TOKEN_PLAN_CHAT_BASE_URL;
  const settingChatUrl =
    id === 'dashscope'
      ? settings.endpoints.dashscopeChatBaseUrl
      : settings.endpoints.qwenTokenPlanChatBaseUrl;
  const resolvedChat = resolveOptionalEndpointUrl(envChatUrl, settingChatUrl, `${id} chatBaseUrl`);
  if (resolvedChat.diagnostic) warnings.push(resolvedChat.diagnostic);

  return {
    id,
    apiKey,
    baseUrl: resolved.url,
    chatBaseUrl: resolvedChat.url,
    asrModel: settings.asr.model,
    asrTimeoutMs: settings.asr.timeoutMs,
    summarizerModel: settings.summarizer.model,
    summarizerTimeoutMs: settings.summarizer.timeoutMs,
    summarizerMaxTokens: settings.summarizer.maxTokens,
    disableReasoning: settings.summarizer.disableReasoning,
    ttsModel: settings.tts.model,
    ttsStreaming: settings.tts.streaming,
    ttsTimeoutMs: settings.tts.timeoutMs,
    ...(fetchImpl ? { fetchImpl } : {}),
    ...(lookupImpl ? { lookupImpl } : {}),
  };
}

function buildOpenRouterConfig(
  settings: VoiceSettings,
  env: Readonly<Record<string, string | undefined>>,
  warnings: string[],
  fetchImpl?: FetchLike,
): OpenRouterClientConfig {
  const apiKey = requireApiKey('openrouter', env);
  const resolved = resolveEndpointUrl(
    env.OPENROUTER_BASE_URL,
    settings.endpoints.openrouterBaseUrl,
    BUILTIN_ENDPOINTS.openrouterBaseUrl,
    'openrouter baseUrl',
  );
  if (resolved.diagnostic) warnings.push(resolved.diagnostic);

  return {
    apiKey,
    baseUrl: resolved.url,
    asrModel: settings.asr.model,
    asrTimeoutMs: settings.asr.timeoutMs,
    summarizerModel: settings.summarizer.model,
    summarizerTimeoutMs: settings.summarizer.timeoutMs,
    summarizerMaxTokens: settings.summarizer.maxTokens,
    disableReasoning: settings.summarizer.disableReasoning,
    dataCollection: settings.privacy.openrouterDataCollection,
    zdr: settings.privacy.openrouterZdr,
    ttsModel: settings.tts.model,
    ttsTimeoutMs: settings.tts.timeoutMs,
    ...(fetchImpl ? { fetchImpl } : {}),
  };
}

export function buildProviders(options: BuildProvidersOptions): ProviderBundle {
  const { settings, fetchImpl, lookupImpl } = options;
  const env = options.env ?? process.env;
  const warnings: string[] = [];

  const dashCache = new Map<DashScopeProviderId, DashScopeClientConfig>();
  let openRouterCache: OpenRouterClientConfig | null = null;

  const getDash = (id: DashScopeProviderId): DashScopeClientConfig => {
    const existing = dashCache.get(id);
    if (existing) return existing;
    const created = buildDashScopeConfig(id, settings, env, warnings, fetchImpl, lookupImpl);
    dashCache.set(id, created);
    return created;
  };

  const getOpenRouter = (): OpenRouterClientConfig => {
    if (openRouterCache) return openRouterCache;
    openRouterCache = buildOpenRouterConfig(settings, env, warnings, fetchImpl);
    return openRouterCache;
  };

  let asr: AsrProvider;
  if (settings.asr.provider === 'local-http') {
    const resolved = resolveLocalEndpointUrl(
      env.LOCAL_ASR_BASE_URL,
      settings.endpoints.localAsrBaseUrl,
      BUILTIN_ENDPOINTS.localAsrBaseUrl,
      'local ASR baseUrl',
    );
    if (resolved.diagnostic) warnings.push(resolved.diagnostic);
    const localKey = env.LOCAL_ASR_API_KEY?.trim();
    asr = createLocalHttpAsrProvider({
      baseUrl: resolved.url,
      model: settings.asr.model,
      timeoutMs: settings.asr.timeoutMs,
      ...(localKey ? { apiKey: localKey } : {}),
      ...(fetchImpl ? { fetchImpl } : {}),
    });
  } else if (settings.asr.provider === 'openrouter') {
    asr = createOpenRouterAsrProvider(getOpenRouter());
  } else {
    asr = createDashScopeAsrProvider(getDash(settings.asr.provider));
  }

  const tts: TtsProvider =
    settings.tts.provider === 'openrouter'
      ? createOpenRouterTtsProvider(getOpenRouter())
      : (() => {
          const cfg = getDash(settings.tts.provider);
          assertSupportedDashScopeTtsModel(cfg.id, cfg.ttsModel);
          return createDashScopeTtsProvider(cfg);
        })();

  let summarizer: SummarizerProvider;
  const sumId: SummarizerProviderId = settings.summarizer.provider;
  if (sumId === 'none') {
    summarizer = createNoneSummarizerProvider(settings.summarizer.fallbackMaxChars);
  } else if (sumId === 'pi') {
    if (!options.piComplete) {
      warnings.push(
        'Summarizer provider "pi" has no active Pi model callback; falling back to local Markdown cleaner.',
      );
      summarizer = createNoneSummarizerProvider(settings.summarizer.fallbackMaxChars);
    } else {
      summarizer = createPiSummarizerProvider({
        complete: options.piComplete,
        timeoutMs: settings.summarizer.timeoutMs,
        maxTokens: settings.summarizer.maxTokens,
      });
    }
  } else if (sumId === 'openrouter') {
    summarizer = createOpenRouterSummarizerProvider(getOpenRouter());
  } else {
    summarizer = createDashScopeSummarizerProvider(getDash(sumId));
  }

  return { asr, summarizer, tts, warnings };
}
