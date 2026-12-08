import { createFfmpegMedia, type AudioMedia } from '../audio/media.ts';
import { loadMergedEnv, sanitizeEnvForSubprocess } from '../config/env-file.ts';
import {
  BUILTIN_ENDPOINTS,
  loadSettings,
  resolveEndpointUrl,
  resolveLocalEndpointUrl,
  resolveOptionalEndpointUrl,
  type AudioProviderId,
  type VoiceSettings,
} from '../config/settings.ts';
import { probeDashScopeConnectivity, type DashScopeProviderId } from '../providers/dashscope.ts';
import { checkLocalAsrHealth } from '../providers/local-http.ts';
import { fetchOpenRouterAudioCatalog } from '../providers/openrouter.ts';
import { buildProviders } from '../providers/registry.ts';
import type { FetchLike } from '../providers/types.ts';

export interface DoctorReport {
  readonly lines: readonly string[];
  readonly ok: boolean;
}

export async function runVoiceDoctor(options?: {
  readonly settingsPath?: string;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly media?: AudioMedia;
  readonly fetchImpl?: FetchLike;
  readonly probeCapture?: boolean;
}): Promise<DoctorReport> {
  const lines: string[] = [];
  let ok = true;

  let env: Readonly<Record<string, string | undefined>>;
  let loadedEnvKeys: readonly string[] = [];
  if (options?.env) {
    env = options.env;
  } else {
    const merged = await loadMergedEnv(process.env);
    env = merged.env;
    loadedEnvKeys = merged.loadedKeys;
    const shownPaths = merged.loadedPaths.length > 0 ? merged.loadedPaths.join(', ') : merged.path;
    lines.push(
      `Env file: ${shownPaths} (${merged.loaded ? `loaded ${String(merged.loadedKeys.length)} key(s)` : 'not found'})`,
    );
    for (const w of merged.warnings) lines.push(`  [warn] ${w}`);
  }

  const loaded = await loadSettings(options?.settingsPath);
  const settings: VoiceSettings = loaded.settings;
  lines.push(`Settings: ${loaded.path} (${loaded.loaded ? 'loaded' : 'defaults'})`);
  for (const d of loaded.diagnostics) {
    lines.push(`  [warn] ${d}`);
  }

  // 1. Audio binaries & 350ms test capture probe
  const ownedMedia = !options?.media;
  const media =
    options?.media ??
    createFfmpegMedia({
      captureCommand: settings.audio.captureCommand,
      playbackCommand: settings.audio.playbackCommand,
      env: sanitizeEnvForSubprocess(env, loadedEnvKeys),
    });

  try {
    const diag = await media.diagnose({ probeCapture: options?.probeCapture ?? true });
    lines.push(
      `Audio: backend=${diag.backend}, ffmpeg=${diag.ffmpegAvailable ? 'ok' : 'MISSING'}, ffplay=${diag.ffplayAvailable ? 'ok' : 'MISSING'}`,
    );
    if (!diag.ffmpegAvailable || !diag.ffplayAvailable) ok = false;
    if (diag.captureProbeOk !== undefined) {
      lines.push(
        `Capture probe (350ms): ${diag.captureProbeOk ? `ok (${String(diag.captureProbeBytes ?? 0)} bytes)` : 'FAILED'}`,
      );
      if (!diag.captureProbeOk) ok = false;
    } else if (options?.probeCapture === false) {
      lines.push('Capture probe (350ms): skipped (active voice capture running)');
    }
    for (const w of diag.warnings) lines.push(`  [warn] ${w}`);
  } finally {
    if (ownedMedia) await media.close().catch(() => {});
  }

  // 2. Environment variables & Provider registry checks
  const envSummary = (
    [
      ['dashscope', 'DASHSCOPE_API_KEY'],
      ['qwen-token-plan', 'QWEN_TOKEN_PLAN_API_KEY'],
      ['openrouter', 'OPENROUTER_API_KEY'],
    ] as readonly [AudioProviderId, string][]
  )
    .map(([id, key]) => `${id}:${env[key]?.trim() ? 'set' : 'unset'}`)
    .join(', ');
  lines.push(`Env keys: ${envSummary}`);

  try {
    const bundle = buildProviders({ settings, env, ...(options?.fetchImpl ? { fetchImpl: options.fetchImpl } : {}) });
    lines.push(
      `Active pipeline: ASR=${settings.asr.provider}/${settings.asr.model}, Sum=${settings.summarizer.provider}/${settings.summarizer.model}, TTS=${settings.tts.provider}/${settings.tts.model} (voice=${settings.tts.voice ?? 'omitted'})`,
    );
    for (const w of bundle.warnings) lines.push(`  [warn] ${w}`);
  } catch (err) {
    ok = false;
    lines.push(`  [error] ${err instanceof Error ? err.message : String(err)}`);
  }

  // 2b. Local HTTP ASR health check when active
  if (settings.asr.provider === 'local-http') {
    const resolvedLocal = resolveLocalEndpointUrl(
      env.LOCAL_ASR_BASE_URL,
      settings.endpoints.localAsrBaseUrl,
      BUILTIN_ENDPOINTS.localAsrBaseUrl,
      'local ASR',
    );
    const health = await checkLocalAsrHealth({
      baseUrl: resolvedLocal.url,
      ...(options?.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
    });
    if (health.ok) {
      lines.push(
        `Local ASR: ok (${health.url}${health.engine ? `, ${health.engine}` : ''}${health.model ? `/${health.model}` : ''})`,
      );
    } else {
      ok = false;
      lines.push(
        `  [error] Local ASR unreachable at ${health.url} (${health.error ?? 'down'}). Start with: npm run local-asr`,
      );
    }
  }

  // 2c. DashScope / Qwen Token Plan live connectivity probe when active
  const activeDashProviders = new Set<DashScopeProviderId>();
  for (const id of [settings.asr.provider, settings.summarizer.provider, settings.tts.provider]) {
    if (id === 'dashscope' || id === 'qwen-token-plan') {
      activeDashProviders.add(id);
    }
  }
  for (const dashId of activeDashProviders) {
    const keyName = dashId === 'dashscope' ? 'DASHSCOPE_API_KEY' : 'QWEN_TOKEN_PLAN_API_KEY';
    const apiKey = env[keyName]?.trim();
    if (!apiKey) continue;
    const baseResolved = resolveEndpointUrl(
      dashId === 'dashscope' ? env.DASHSCOPE_BASE_URL : env.QWEN_TOKEN_PLAN_BASE_URL,
      dashId === 'dashscope'
        ? settings.endpoints.dashscopeBaseUrl
        : settings.endpoints.qwenTokenPlanBaseUrl,
      dashId === 'dashscope'
        ? BUILTIN_ENDPOINTS.dashscopeBaseUrl
        : BUILTIN_ENDPOINTS.qwenTokenPlanBaseUrl,
      `${dashId} baseUrl`,
    );
    const chatResolved = resolveOptionalEndpointUrl(
      dashId === 'dashscope' ? env.DASHSCOPE_CHAT_BASE_URL : env.QWEN_TOKEN_PLAN_CHAT_BASE_URL,
      dashId === 'dashscope'
        ? settings.endpoints.dashscopeChatBaseUrl
        : settings.endpoints.qwenTokenPlanChatBaseUrl,
      `${dashId} chatBaseUrl`,
    );
    const probe = await probeDashScopeConnectivity({
      id: dashId,
      apiKey,
      baseUrl: baseResolved.url,
      chatBaseUrl: chatResolved.url,
      ...(options?.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
    });
    if (probe.ok) {
      lines.push(
        `${dashId} connectivity: ok (${probe.url}${probe.modelCount !== undefined ? `, ${String(probe.modelCount)} models` : ''})`,
      );
      if (probe.note) lines.push(`  [note] ${probe.note}`);
    } else {
      ok = false;
      lines.push(`  [error] ${dashId} connectivity check failed: ${probe.error ?? 'unreachable'}`);
    }
  }

  // 3. Optional OpenRouter catalog reachability check if OpenRouter is active or key is set
  const orKey = env.OPENROUTER_API_KEY?.trim();
  const usesOr =
    settings.asr.provider === 'openrouter' ||
    settings.summarizer.provider === 'openrouter' ||
    settings.tts.provider === 'openrouter';
  if (usesOr && orKey) {
    const resolved = resolveEndpointUrl(
      env.OPENROUTER_BASE_URL,
      settings.endpoints.openrouterBaseUrl,
      BUILTIN_ENDPOINTS.openrouterBaseUrl,
      'openrouter',
    );
    try {
      const catalog = await fetchOpenRouterAudioCatalog({
        apiKey: orKey,
        baseUrl: resolved.url,
        ...(options?.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
        forceRefresh: true,
      });
      const asrFound =
        settings.asr.provider !== 'openrouter' ||
        catalog.transcriptionModels.includes(settings.asr.model);
      const ttsEntry = catalog.speechModels.find((m) => m.id === settings.tts.model);
      lines.push(
        `OpenRouter catalog: ${String(catalog.transcriptionModels.length)} ASR models, ${String(catalog.speechModels.length)} TTS models`,
      );
      if (!asrFound) {
        lines.push(`  [warn] Configured OpenRouter ASR model "${settings.asr.model}" not listed in catalog.`);
      }
      if (settings.tts.provider === 'openrouter' && !ttsEntry) {
        lines.push(`  [warn] Configured OpenRouter TTS model "${settings.tts.model}" not listed in catalog.`);
      } else if (
        settings.tts.provider === 'openrouter' &&
        ttsEntry &&
        ttsEntry.voices.length > 0 &&
        settings.tts.voice &&
        !ttsEntry.voices.includes(settings.tts.voice)
      ) {
        lines.push(
          `  [warn] Voice "${settings.tts.voice}" not listed for ${ttsEntry.id} (sample: ${ttsEntry.voices.slice(0, 5).join(', ')}).`,
        );
      }
    } catch (err) {
      ok = false;
      lines.push(`  [error] OpenRouter catalog check failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // 4. Data flow disclosure summary
  lines.push(
    `Data flow: audio -> ${settings.asr.provider}; long reply -> ${settings.summarizer.provider} (redact=${String(settings.privacy.redactSecretsBeforeSummary)}); speech -> ${settings.tts.provider}`,
  );
  if (
    (settings.asr.provider === 'openrouter' || settings.tts.provider === 'openrouter') &&
    (settings.privacy.openrouterDataCollection === 'deny' || settings.privacy.openrouterZdr)
  ) {
    lines.push(
      '  [note] OpenRouter privacy routing (data_collection/zdr) applies to summarizer (/chat/completions) only, not audio ASR/TTS endpoints.',
    );
  }

  return { lines, ok };
}
