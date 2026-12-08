import type { ExtensionUIContext } from '@earendil-works/pi-coding-agent';
import {
  PROVIDER_PRESETS,
  SettingsSecurityError,
  loadSettings,
  saveSettings,
  validateShortcut,
  type AudioProviderId,
  type SummarizerProviderId,
  type VoiceSettings,
} from '../config/settings.ts';

export interface SettingsPanelResult {
  readonly saved: boolean;
  readonly restart: boolean;
  readonly shortcutChanged: boolean;
  readonly settings: VoiceSettings;
}

export async function showVoiceSettingsPanel(
  ui: Pick<ExtensionUIContext, 'select' | 'input' | 'confirm' | 'notify'>,
  settingsPath?: string,
  options?: { readonly sessionLive?: boolean },
): Promise<SettingsPanelResult> {
  const loaded = await loadSettings(settingsPath);
  for (const d of loaded.diagnostics) {
    ui.notify(d, 'warning');
  }

  let draft: VoiceSettings = loaded.settings;
  const originalShortcut = draft.shortcut;
  let dirty = false;

  while (true) {
    const items: readonly { readonly id: string; readonly label: string }[] = [
      { id: 'preset', label: `Quick switch all providers (ASR: ${draft.asr.provider}, Sum: ${draft.summarizer.provider}, TTS: ${draft.tts.provider})` },
      { id: 'inputMode', label: `Input mode: ${draft.inputMode}` },
      { id: 'shortcut', label: `Shortcut: ${draft.shortcut}` },
      { id: 'dispatch', label: `Dispatch mode: manual=${draft.dispatchMode.manual}, vad=${draft.dispatchMode.vad}` },
      { id: 'busyDelivery', label: `Busy delivery: ${draft.busyDelivery}` },
      { id: 'asr', label: `ASR: ${draft.asr.provider} / ${draft.asr.model} (lang=${draft.asr.language})` },
      { id: 'summarizer', label: `Summarizer: ${draft.summarizer.provider} / ${draft.summarizer.model} (bypass<=${String(draft.summarizer.bypassMaxChars)})` },
      { id: 'tts', label: `TTS: ${draft.tts.provider} / ${draft.tts.model} (voice=${draft.tts.voice ?? 'auto'}, fmt=${draft.tts.format})` },
      { id: 'vad', label: `VAD: duplex=${draft.vad.duplex}, threshold=${String(draft.vad.threshold)}, silence=${String(draft.vad.silenceDurationMs)}ms` },
      { id: 'privacy', label: `Privacy: redact=${String(draft.privacy.redactSecretsBeforeSummary)}, OR sum data=${draft.privacy.openrouterDataCollection}` },
      { id: 'style', label: `Voice instructions: ${draft.voiceInstructions.slice(0, 40) || '(default)'}` },
      { id: 'save', label: dirty ? 'Save settings' : 'Save settings (no changes)' },
      { id: 'cancel', label: 'Cancel' },
    ];

    const selectedLabel = await ui.select(
      'Pi Voice Bridge — Settings',
      items.map((i) => i.label),
    );
    const selected = items.find((i) => i.label === selectedLabel)?.id;
    if (!selected || selected === 'cancel') {
      return { saved: false, restart: false, shortcutChanged: false, settings: loaded.settings };
    }

    if (selected === 'preset') {
      const presetChoice = await ui.select('Switch ASR + Summarizer + TTS preset', [
        'local-openrouter (Local SenseVoice ASR + OpenRouter Sum/TTS)',
        'dashscope (Qwen Audio 3.0 + qwen-flash)',
        'qwen-token-plan (Qwen Audio 3.0 + qwen3.5-flash)',
        'openrouter (Qwen Audio 3.1 + Gemini 2.5 Flash Lite)',
      ]);
      if (presetChoice?.startsWith('local-openrouter')) {
        const p = PROVIDER_PRESETS.openrouter;
        draft = {
          ...draft,
          asr: { ...draft.asr, provider: 'local-http', model: 'sense-voice-small' },
          summarizer: { ...draft.summarizer, provider: 'openrouter', model: p.summarizerModel },
          tts: { ...draft.tts, provider: 'openrouter', model: p.ttsModel, voice: p.ttsVoice },
        };
        dirty = true;
      } else {
        const id = presetChoice?.split(' ')[0] as AudioProviderId | undefined;
        if (id && id in PROVIDER_PRESETS) {
          const p = PROVIDER_PRESETS[id];
          draft = {
            ...draft,
            asr: { ...draft.asr, provider: id, model: p.asrModel },
            summarizer: { ...draft.summarizer, provider: id, model: p.summarizerModel },
            tts: { ...draft.tts, provider: id, model: p.ttsModel, voice: p.ttsVoice },
          };
          dirty = true;
        }
      }
      continue;
    }

    if (selected === 'inputMode') {
      const choice = await ui.select('Input trigger mode', ['manual', 'vad']);
      if (choice === 'manual' || choice === 'vad') {
        draft = { ...draft, inputMode: choice };
        dirty = true;
      }
      continue;
    }

    if (selected === 'shortcut') {
      const nextKey = await ui.input('Shortcut key (e.g. alt+m or f2)', draft.shortcut);
      if (nextKey !== undefined && nextKey.trim()) {
        const checked = validateShortcut(nextKey);
        if (!checked.ok) {
          ui.notify(`Invalid shortcut "${nextKey.trim()}": ${checked.reason}.`, 'warning');
        } else {
          draft = { ...draft, shortcut: checked.shortcut };
          dirty = true;
        }
      }
      continue;
    }

    if (selected === 'dispatch') {
      const target = await ui.select('Configure dispatch mode for:', ['manual', 'vad']);
      if (target === 'manual' || target === 'vad') {
        const mode = await ui.select(`Dispatch mode for ${target}`, [
          'direct (send immediately to Pi)',
          'confirm (fill editor and wait for Enter)',
        ]);
        const value = mode?.startsWith('confirm') ? 'confirm' : mode?.startsWith('direct') ? 'direct' : undefined;
        if (value) {
          draft = {
            ...draft,
            dispatchMode: { ...draft.dispatchMode, [target]: value },
          };
          dirty = true;
        }
      }
      continue;
    }

    if (selected === 'busyDelivery') {
      const choice = await ui.select('Delivery when Pi is busy', ['followUp', 'steer', 'editor']);
      if (choice === 'followUp' || choice === 'steer' || choice === 'editor') {
        draft = { ...draft, busyDelivery: choice };
        dirty = true;
      }
      continue;
    }

    if (selected === 'asr') {
      const provider = await ui.select('ASR provider', [
        'local-http',
        'dashscope',
        'qwen-token-plan',
        'openrouter',
      ]);
      if (
        provider === 'local-http' ||
        provider === 'dashscope' ||
        provider === 'qwen-token-plan' ||
        provider === 'openrouter'
      ) {
        const defaultModel =
          provider === 'local-http' ? 'sense-voice-small' : PROVIDER_PRESETS[provider].asrModel;
        const model = await ui.input('ASR model', provider === draft.asr.provider ? draft.asr.model : defaultModel);
        const language = await ui.input('ASR language ("auto", "zh", "en")', draft.asr.language);
        draft = {
          ...draft,
          asr: {
            ...draft.asr,
            provider,
            model: model?.trim() || defaultModel,
            language: language?.trim() || 'auto',
          },
        };
        dirty = true;
      }
      continue;
    }

    if (selected === 'summarizer') {
      const provider = await ui.select('Summarizer provider', [
        'dashscope',
        'qwen-token-plan',
        'openrouter',
        'pi',
        'none',
      ]);
      if (
        provider === 'dashscope' ||
        provider === 'qwen-token-plan' ||
        provider === 'openrouter' ||
        provider === 'pi' ||
        provider === 'none'
      ) {
        const sumProvider: SummarizerProviderId = provider;
        let model = draft.summarizer.model;
        if (sumProvider !== 'none' && sumProvider !== 'pi') {
          const fallbackModel = PROVIDER_PRESETS[sumProvider].summarizerModel;
          const edited = await ui.input(
            'Summarizer model',
            sumProvider === draft.summarizer.provider ? draft.summarizer.model : fallbackModel,
          );
          model = edited?.trim() || fallbackModel;
        }
        draft = { ...draft, summarizer: { ...draft.summarizer, provider: sumProvider, model } };
        dirty = true;
      }
      continue;
    }

    if (selected === 'tts') {
      const provider = await ui.select('TTS provider', ['dashscope', 'qwen-token-plan', 'openrouter']);
      if (provider === 'dashscope' || provider === 'qwen-token-plan' || provider === 'openrouter') {
        const preset = PROVIDER_PRESETS[provider];
        const model = await ui.input('TTS model', provider === draft.tts.provider ? draft.tts.model : preset.ttsModel);
        const voice = await ui.input(
          'TTS voice (leave blank to omit)',
          provider === draft.tts.provider ? (draft.tts.voice ?? '') : preset.ttsVoice,
        );
        const format = await ui.select('TTS audio format', ['mp3', 'pcm', 'wav']);
        draft = {
          ...draft,
          tts: {
            ...draft.tts,
            provider,
            model: model?.trim() || preset.ttsModel,
            voice: voice !== undefined ? (voice.trim() || null) : preset.ttsVoice,
            format: format === 'mp3' || format === 'pcm' || format === 'wav' ? format : draft.tts.format,
          },
        };
        dirty = true;
      }
      continue;
    }

    if (selected === 'vad') {
      const duplex = await ui.select('VAD duplex mode', [
        'half (speaker-safe, mutes VAD while playing)',
        'full (headphones required, barge-in enabled)',
      ]);
      const duplexVal = duplex?.startsWith('full') ? 'full' : duplex?.startsWith('half') ? 'half' : draft.vad.duplex;
      const thresholdStr = await ui.input('VAD threshold (0.2..0.95)', String(draft.vad.threshold));
      const silenceStr = await ui.input('VAD silence duration ms (200..5000)', String(draft.vad.silenceDurationMs));
      const threshold = thresholdStr ? Number(thresholdStr) : draft.vad.threshold;
      const silence = silenceStr ? Number(silenceStr) : draft.vad.silenceDurationMs;
      draft = {
        ...draft,
        vad: {
          ...draft.vad,
          duplex: duplexVal,
          threshold: Number.isFinite(threshold) && threshold >= 0.2 && threshold <= 0.95 ? threshold : draft.vad.threshold,
          silenceDurationMs: Number.isInteger(silence) && silence >= 200 && silence <= 5000 ? silence : draft.vad.silenceDurationMs,
        },
      };
      dirty = true;
      continue;
    }

    if (selected === 'privacy') {
      const redactChoice = await ui.select(
        'Redact API keys / tokens before sending Pi replies to summarizer/TTS?',
        ['enabled (recommended)', 'disabled'],
      );
      if (!redactChoice) {
        continue;
      }
      const nextRedact = redactChoice.startsWith('enabled');
      const dataCol = await ui.select(
        'OpenRouter data_collection (applies to summarizer only)',
        ['deny', 'allow'],
      );
      const nextDataCol =
        dataCol === 'allow' || dataCol === 'deny'
          ? dataCol
          : draft.privacy.openrouterDataCollection;
      if (
        nextRedact !== draft.privacy.redactSecretsBeforeSummary ||
        nextDataCol !== draft.privacy.openrouterDataCollection
      ) {
        draft = {
          ...draft,
          privacy: {
            ...draft.privacy,
            redactSecretsBeforeSummary: nextRedact,
            openrouterDataCollection: nextDataCol,
          },
        };
        dirty = true;
      }
      continue;
    }

    if (selected === 'style') {
      const edited = await ui.input('Spoken style instructions', draft.voiceInstructions);
      if (edited !== undefined) {
        draft = { ...draft, voiceInstructions: edited.trim() };
        dirty = true;
      }
      continue;
    }

    if (selected === 'save') {
      let savedSettings: VoiceSettings;
      try {
        savedSettings = await saveSettings(draft, settingsPath);
      } catch (err) {
        if (err instanceof SettingsSecurityError) {
          const strip = await ui.confirm(
            'Sensitive keys detected in settings.json',
            `${err.message}\n\nStrip sensitive fields and save the remaining preferences?`,
          );
          if (!strip) continue;
          savedSettings = await saveSettings(draft, settingsPath, { stripSecrets: true });
        } else {
          ui.notify(err instanceof Error ? err.message : String(err), 'error');
          continue;
        }
      }

      const shortcutChanged = savedSettings.shortcut !== originalShortcut;
      if (shortcutChanged) {
        ui.notify(`Shortcut updated to "${savedSettings.shortcut}". Run /reload for the new keybinding to take effect.`, 'info');
      }
      let restart = false;
      if (options?.sessionLive) {
        restart = await ui.confirm(
          'Restart active voice session?',
          'Apply the saved voice settings by restarting the current session now?',
        );
      }
      return { saved: true, restart, shortcutChanged, settings: savedSettings };
    }
  }
}
