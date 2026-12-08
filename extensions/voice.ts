import type { ExtensionAPI, ExtensionContext } from '@earendil-works/pi-coding-agent';
import { createFfmpegMedia, type AudioMedia } from '../src/audio/media.ts';
import type { VadEngine } from '../src/audio/vad.ts';
import { loadMergedEnv, sanitizeEnvForSubprocess } from '../src/config/env-file.ts';
import { loadSettings, readShortcutSync, type InputMode, type VoiceSettings } from '../src/config/settings.ts';
import { VoiceController } from '../src/core/controller.ts';
import { deriveStatusBadge, initialVoiceState, type VoiceState } from '../src/core/state.ts';
import type { PiCompleteFn } from '../src/providers/pi-summarizer.ts';
import { buildProviders } from '../src/providers/registry.ts';
import {
  sanitizeErrorMessage,
  type AsrProvider,
  type FetchLike,
  type SummarizerProvider,
  type TtsProvider,
} from '../src/providers/types.ts';
import { runVoiceDoctor } from '../src/ui/doctor.ts';
import { showVoiceMenu } from '../src/ui/menu.ts';
import { UTTERANCE_ENTRY_TYPE, tryRegisterUtteranceRenderer } from '../src/ui/renderer.ts';
import { showVoiceSettingsPanel } from '../src/ui/settings-panel.ts';

export const STATUS_KEY = 'pi-voice-bridge';

export interface VoiceExtensionDependencies {
  readonly settings?: VoiceSettings;
  readonly settingsPath?: string;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly media?: AudioMedia;
  readonly asr?: AsrProvider;
  readonly summarizer?: SummarizerProvider;
  readonly tts?: TtsProvider;
  readonly createVadEngine?: (threshold: number) => VadEngine;
  readonly fetchImpl?: FetchLike;
  readonly now?: () => number;
}

function isTuiContext(ctx: ExtensionContext): boolean {
  if (typeof ctx.mode === 'string') return ctx.mode === 'tui';
  return Boolean(ctx.hasUI);
}

function formatShortcutDisplay(shortcut: string): string {
  return shortcut
    .split('+')
    .map((part) => (part.length > 0 ? part[0]!.toUpperCase() + part.slice(1) : part))
    .join('+');
}

/**
 * Matches bare Escape across legacy terminals (`\x1b`), Kitty keyboard protocol CSI u
 * (`\x1b[27u`, `\x1b[27;1u`, `\x1b[27;1:1u`, tolerating Lock bits), and xterm modifyOtherKeys (`\x1b[27;1;27~`).
 */
export function isEscapeInput(data: string): boolean {
  if (data === '\x1b') return true;
  if (data === '\x1b[27;1;27~') return true;
  const kittyMatch = data.match(/^\x1b\[27(?::\d*)*(?:;(\d+)(?::(\d+))?)?u$/);
  if (kittyMatch) {
    const modValue = kittyMatch[1] ? Number(kittyMatch[1]) : 1;
    const eventType = kittyMatch[2] ? Number(kittyMatch[2]) : 1;
    const effectiveMod = (modValue - 1) & ~(64 | 128); // strip CapsLock/NumLock
    return effectiveMod === 0 && eventType !== 3; // ignore key release
  }
  return false;
}

function buildPiCompleteCallback(getCtx: () => ExtensionContext): PiCompleteFn | undefined {
  const initialCtx = getCtx();
  if (!initialCtx.modelRegistry || typeof initialCtx.modelRegistry.complete !== 'function') {
    return undefined;
  }

  return async ({ systemPrompt, userText, maxTokens, signal }) => {
    const liveCtx = getCtx();
    const registry = liveCtx.modelRegistry;
    const activeModel = liveCtx.model;
    if (!registry || typeof registry.complete !== 'function' || !activeModel) {
      throw new Error('No active Pi model available for voice summary.');
    }
    const response = await registry.complete(
      activeModel,
      {
        systemPrompt,
        messages: [{ role: 'user', content: userText, timestamp: Date.now() }],
      },
      { maxTokens, signal },
    );
    const content = response.content;
    if (Array.isArray(content)) {
      return content
        .filter(
          (b): b is { type: 'text'; text: string } =>
            typeof b === 'object' &&
            b !== null &&
            (b as { type?: unknown }).type === 'text' &&
            typeof (b as { text?: unknown }).text === 'string',
        )
        .map((b) => b.text)
        .join('')
        .trim();
    }
    return '';
  };
}

export default function piVoiceBridgeExtension(
  pi: ExtensionAPI,
  dependencies: VoiceExtensionDependencies = {},
): void {
  // Zero heavy work at factory time: no subprocess spawns, no WASM load, no HTTP calls.
  let activeSettings: VoiceSettings | null = dependencies.settings ?? null;
  let activeMedia: AudioMedia | null = null;
  let ownsMedia = false;
  let controller: VoiceController | null = null;
  let startingPromise: Promise<VoiceController | null> | null = null;
  let sessionEpoch = 0;
  let currentCtx: ExtensionContext | null = null;
  let unsubTerminalInput: (() => void) | null = null;
  let cycleMessages: unknown[] = [];
  let disclosedThisSession = false;

  const syncKillHandler = () => {
    activeMedia?.killSync();
  };

  function publishStatus(ctx: ExtensionContext, state: VoiceState): void {
    const settings = activeSettings;
    if (!settings || !settings.showStatusLine) {
      ctx.ui.setStatus(STATUS_KEY, undefined);
      ctx.ui.setWidget(STATUS_KEY, undefined);
      return;
    }
    const badge = deriveStatusBadge(state, {
      shortcutLabel: formatShortcutDisplay(settings.shortcut),
      duplex: settings.vad.duplex,
      maxRecordingMs: settings.manual.maxRecordingMs,
      nowMs: dependencies.now ? dependencies.now() : Date.now(),
    });
    ctx.ui.setStatus(STATUS_KEY, badge);
    ctx.ui.setWidget(STATUS_KEY, badge ? [badge] : undefined);
  }

  function detachEscapeListener(): void {
    unsubTerminalInput?.();
    unsubTerminalInput = null;
  }

  function attachEscapeListener(ctx: ExtensionContext): void {
    detachEscapeListener();
    if (typeof ctx.ui.onTerminalInput !== 'function') return;
    unsubTerminalInput = ctx.ui.onTerminalInput((data: string) => {
      // Intercept bare Escape ONLY while manual recording is active so Pi's own Esc (abort agent) stays untouched otherwise.
      if (
        isEscapeInput(data) &&
        controller &&
        controller.state.lifecycle === 'active' &&
        controller.state.mode === 'manual' &&
        (controller.state.capture === 'starting' || controller.state.capture === 'recording')
      ) {
        void controller.cancelRecording();
        return { consume: true };
      }
      return undefined;
    });
  }

  async function teardownSession(): Promise<void> {
    sessionEpoch += 1;
    detachEscapeListener();
    process.off('exit', syncKillHandler);

    if (startingPromise) {
      await startingPromise.catch(() => null);
    }

    const prevController = controller;
    const prevMedia = activeMedia;
    const shouldCloseMedia = ownsMedia;
    controller = null;
    activeMedia = null;
    ownsMedia = false;
    cycleMessages = [];

    if (prevController) {
      await prevController.stop().catch(() => {});
    }
    if (shouldCloseMedia && prevMedia) {
      await prevMedia.close().catch(() => {});
    }
    if (currentCtx && isTuiContext(currentCtx)) {
      try {
        currentCtx.ui.setStatus(STATUS_KEY, undefined);
        currentCtx.ui.setWidget(STATUS_KEY, undefined);
      } catch {
        /* ignore stale ctx during shutdown/reload */
      }
    }
  }

  async function doStart(
    ctx: ExtensionContext,
    modeOverride: InputMode | undefined,
    myEpoch: number,
  ): Promise<VoiceController | null> {
    const loaded = dependencies.settings
      ? { settings: dependencies.settings, diagnostics: [] as readonly string[] }
      : await loadSettings(dependencies.settingsPath);
    if (myEpoch !== sessionEpoch) return null;
    for (const d of loaded.diagnostics) {
      ctx.ui.notify(d, 'warning');
    }
    const settings = loaded.settings;

    let env: Readonly<Record<string, string | undefined>>;
    let loadedEnvKeys: readonly string[] = [];
    if (dependencies.env) {
      env = dependencies.env;
    } else {
      const mergedEnv = await loadMergedEnv(process.env);
      if (myEpoch !== sessionEpoch) return null;
      for (const w of mergedEnv.warnings) ctx.ui.notify(w, 'warning');
      env = mergedEnv.env;
      loadedEnvKeys = mergedEnv.loadedKeys;
    }
    let asr: AsrProvider;
    let summarizer: SummarizerProvider;
    let tts: TtsProvider;

    if (dependencies.asr && dependencies.summarizer && dependencies.tts) {
      asr = dependencies.asr;
      summarizer = dependencies.summarizer;
      tts = dependencies.tts;
    } else {
      try {
        const piComplete =
          settings.summarizer.provider === 'pi'
            ? buildPiCompleteCallback(() => currentCtx ?? ctx)
            : undefined;
        if (settings.summarizer.provider === 'pi' && ctx.model?.reasoning) {
          ctx.ui.notify(
            `Active Pi model "${ctx.model.id}" is a reasoning model; voice summaries may have higher latency.`,
            'warning',
          );
        }
        const bundle = buildProviders({
          settings,
          env,
          ...(piComplete ? { piComplete } : {}),
          ...(dependencies.fetchImpl ? { fetchImpl: dependencies.fetchImpl } : {}),
        });
        for (const w of bundle.warnings) ctx.ui.notify(w, 'warning');
        asr = dependencies.asr ?? bundle.asr;
        summarizer = dependencies.summarizer ?? bundle.summarizer;
        tts = dependencies.tts ?? bundle.tts;
      } catch (err) {
        ctx.ui.notify(err instanceof Error ? err.message : String(err), 'error');
        return null;
      }
    }

    if (myEpoch !== sessionEpoch) return null;

    if (!disclosedThisSession) {
      disclosedThisSession = true;
      if (env.SSH_CONNECTION || env.SSH_TTY) {
        ctx.ui.notify(
          'SSH session detected: audio capture and playback run on the remote host.',
          'warning',
        );
      }
    }

    const media =
      dependencies.media ??
      createFfmpegMedia({
        captureCommand: settings.audio.captureCommand,
        playbackCommand: settings.audio.playbackCommand,
        env: sanitizeEnvForSubprocess(env, loadedEnvKeys),
      });
    const owns = !dependencies.media;

    if (myEpoch !== sessionEpoch) {
      if (owns) await media.close().catch(() => {});
      return null;
    }

    activeSettings = settings;
    activeMedia = media;
    ownsMedia = owns;

    process.off('exit', syncKillHandler);
    process.on('exit', syncKillHandler);
    attachEscapeListener(ctx);

    const nextController = new VoiceController({
      settings,
      media,
      asr,
      summarizer,
      tts,
      ...(dependencies.createVadEngine ? { createVadEngine: dependencies.createVadEngine } : {}),
      ...(dependencies.now ? { now: dependencies.now } : {}),
      host: {
        isBusy() {
          const liveCtx = currentCtx ?? ctx;
          return !liveCtx.isIdle() || liveCtx.hasPendingMessages();
        },
        sendVoiceMessage(text, meta) {
          const liveCtx = currentCtx ?? ctx;
          const busy = !liveCtx.isIdle() || liveCtx.hasPendingMessages();
          const deliverAs =
            busy && (meta.busyDelivery === 'followUp' || meta.busyDelivery === 'steer')
              ? meta.busyDelivery
              : undefined;
          pi.sendUserMessage(text, deliverAs ? { deliverAs } : undefined);
          if (typeof pi.appendEntry === 'function') {
            pi.appendEntry(UTTERANCE_ENTRY_TYPE, {
              mode: meta.mode,
              durationMs: meta.durationMs,
              preview: text.slice(0, 120),
            });
          }
        },
        fillEditor(text) {
          const liveCtx = currentCtx ?? ctx;
          const existing = typeof liveCtx.ui.getEditorText === 'function' ? liveCtx.ui.getEditorText() : '';
          const combined = existing.trim().length > 0 ? `${existing}\n${text}` : text;
          liveCtx.ui.setEditorText(combined);
          liveCtx.ui.notify('Voice transcript placed in editor — press Enter to send.', 'info');
          return combined;
        },
        onStateChange(state) {
          const liveCtx = currentCtx ?? ctx;
          publishStatus(liveCtx, state);
        },
        notify(message, level) {
          const liveCtx = currentCtx ?? ctx;
          liveCtx.ui.notify(message, level);
        },
        beep() {
          process.stdout.write('\x07');
        },
      },
    });

    controller = nextController;
    await nextController.start(modeOverride);
    if (myEpoch !== sessionEpoch) {
      await nextController.stop().catch(() => {});
      if (owns) await media.close().catch(() => {});
      if (controller === nextController) controller = null;
      if (activeMedia === media) {
        activeMedia = null;
        ownsMedia = false;
      }
      return null;
    }

    // Sync initial agent state if voice session was started mid-run
    if (!ctx.isIdle()) {
      nextController.onAgentStart();
    }

    return nextController;
  }

  function ensureStarted(ctx: ExtensionContext, modeOverride?: InputMode): Promise<VoiceController | null> {
    currentCtx = ctx;
    if (!isTuiContext(ctx)) {
      ctx.ui.notify('Pi Voice Bridge requires interactive TUI mode.', 'warning');
      return Promise.resolve(null);
    }
    if (controller && controller.state.lifecycle === 'active') {
      return Promise.resolve(controller);
    }
    if (startingPromise) {
      return startingPromise;
    }

    const myEpoch = sessionEpoch;
    const task = doStart(ctx, modeOverride, myEpoch).finally(() => {
      if (startingPromise === task) startingPromise = null;
    });
    startingPromise = task;
    return task;
  }

  // Register custom entry renderer asynchronously when Pi loads the extension
  void tryRegisterUtteranceRenderer(
    typeof pi.registerEntryRenderer === 'function'
      ? pi.registerEntryRenderer.bind(pi)
      : undefined,
  );

  // Register configured shortcut (default alt+m); reads settings.json synchronously so /reload applies saved keybindings
  const configuredShortcut =
    dependencies.settings?.shortcut ?? readShortcutSync(dependencies.settingsPath);
  const shortcutId = configuredShortcut as Parameters<ExtensionAPI['registerShortcut']>[0];
  if (typeof pi.registerShortcut === 'function') {
    pi.registerShortcut(shortcutId, {
      description: 'Pi Voice Bridge: toggle manual recording or mute VAD',
      handler: async (ctx) => {
        if (!isTuiContext(ctx)) return;
        const wasActive = Boolean(controller && controller.state.lifecycle === 'active');
        const active = await ensureStarted(ctx);
        if (!active) return;
        // In VAD mode, the first shortcut press starts listening instead of immediately muting (M-1).
        if (!wasActive && active.state.mode === 'vad') return;
        await active.toggleTalk();
      },
    });
  }

  pi.registerCommand('voice', {
    description: 'Pi Voice Bridge: start, stop, talk, mode, mute, settings, doctor',
    getArgumentCompletions: (prefix) => {
      const subs = ['start', 'stop', 'talk', 'mode', 'mute', 'settings', 'doctor'];
      const matches = subs.filter((s) => s.startsWith(prefix)).map((value) => ({ value, label: value }));
      return matches.length > 0 ? matches : null;
    },
    handler: async (args, ctx) => {
      currentCtx = ctx;
      if (!isTuiContext(ctx)) {
        ctx.ui.notify('Pi Voice Bridge requires interactive TUI mode.', 'warning');
        return;
      }

      const parts = args.trim().split(/\s+/).filter(Boolean);
      let sub = parts[0] ?? '';

      if (!sub) {
        const state = controller?.state ?? initialVoiceState(activeSettings?.inputMode ?? 'manual');
        const picked = await showVoiceMenu(
          ctx.ui,
          state,
          formatShortcutDisplay(activeSettings?.shortcut ?? configuredShortcut),
        );
        if (!picked) return;
        sub = picked;
      }

      if (sub === 'stop') {
        await teardownSession();
        ctx.ui.notify('Voice session stopped.', 'info');
        return;
      }

      if (sub === 'doctor') {
        const liveCaptureActive = Boolean(
          controller &&
            controller.state.lifecycle === 'active' &&
            (controller.state.capture === 'starting' ||
              controller.state.capture === 'recording' ||
              controller.state.capture === 'listening'),
        );
        const report = await runVoiceDoctor({
          ...(dependencies.settingsPath ? { settingsPath: dependencies.settingsPath } : {}),
          ...(dependencies.env ? { env: dependencies.env } : {}),
          ...(dependencies.media ? { media: dependencies.media } : {}),
          ...(dependencies.fetchImpl ? { fetchImpl: dependencies.fetchImpl } : {}),
          probeCapture: !liveCaptureActive,
        });
        ctx.ui.notify(report.lines.join('\n'), report.ok ? 'info' : 'warning');
        return;
      }

      if (sub === 'settings') {
        const result = await showVoiceSettingsPanel(ctx.ui, dependencies.settingsPath, {
          sessionLive: Boolean(controller && controller.state.lifecycle === 'active'),
        });
        if (!result.saved) return;
        if (result.restart) {
          activeSettings = result.settings;
          await teardownSession();
          await ensureStarted(ctx);
        } else if (controller && controller.state.lifecycle === 'active') {
          // Keep live controller's runtime settings in status badge so UI never lies about active duplex/shortcut
          if (activeSettings) {
            activeSettings = { ...activeSettings, showStatusLine: result.settings.showStatusLine };
          }
          publishStatus(ctx, controller.state);
          ctx.ui.notify('Settings saved. Restart the voice session (/voice stop then /voice start) for runtime changes to take effect.', 'info');
        } else {
          activeSettings = result.settings;
        }
        return;
      }

      if (sub === 'start') {
        await ensureStarted(ctx);
        return;
      }

      if (sub === 'talk') {
        if (controller && controller.state.lifecycle === 'active' && controller.state.mode === 'vad') {
          ctx.ui.notify(
            'Voice session is in VAD mode; use /voice mute to mute or /voice mode manual to switch.',
            'info',
          );
          return;
        }
        const active = await ensureStarted(ctx, 'manual');
        if (active) await active.toggleTalk();
        return;
      }

      if (sub === 'mute') {
        if (!controller || controller.state.lifecycle !== 'active') {
          ctx.ui.notify('Voice session is not active.', 'warning');
          return;
        }
        await controller.toggleMute();
        return;
      }

      if (sub === 'mode') {
        const rawMode = parts[1];
        const nextMode: InputMode | undefined =
          rawMode === 'manual' || rawMode === 'vad' ? rawMode : undefined;
        if (!controller || controller.state.lifecycle !== 'active') {
          let target: InputMode;
          if (nextMode) {
            target = nextMode;
          } else {
            const configuredMode =
              dependencies.settings?.inputMode ??
              activeSettings?.inputMode ??
              (await loadSettings(dependencies.settingsPath)).settings.inputMode;
            target = configuredMode === 'manual' ? 'vad' : 'manual';
          }
          const active = await ensureStarted(ctx, target);
          if (!active) return;
          ctx.ui.notify(`Voice input mode: ${active.state.mode}`, 'info');
          return;
        }
        await controller.switchMode(nextMode);
        ctx.ui.notify(`Voice input mode: ${controller.state.mode}`, 'info');
        return;
      }

      ctx.ui.notify(`Unknown /voice subcommand "${sub}". Use: start, stop, talk, mode, mute, settings, doctor.`, 'warning');
    },
  });

  pi.on('session_start', async (_event, ctx) => {
    currentCtx = ctx;
    cycleMessages = [];
  });

  pi.on('input', (event, ctx) => {
    currentCtx = ctx;
    if (!controller || controller.state.lifecycle !== 'active') return;
    if (event.source === 'extension') return;
    // H-3 + INV-1/INV-2: Allow editor-confirmed voice transcripts on interactive submit;
    // suppress speech on unrelated interactive typing or RPC input.
    if (event.source === 'interactive' && typeof event.text === 'string') {
      controller.onInteractiveInput(event.text);
      return;
    }
    controller.onNonVoiceInput();
  });

  pi.on('agent_start', () => {
    controller?.onAgentStart();
  });

  pi.on('agent_end', (event) => {
    if (Array.isArray(event.messages)) {
      cycleMessages.push(...event.messages);
    }
  });

  pi.on('agent_settled', (event, ctx) => {
    currentCtx = ctx;
    const accumulated = cycleMessages;
    cycleMessages = [];
    if (!controller) return;
    // Do NOT await speech pipeline inside agent_settled: Pi defers user prompts & extension commands
    // (including /voice stop and input events for INV-2) while _isEmittingAgentSettled is true.
    void controller.onAgentSettled(accumulated, Boolean(event.aborted)).catch((err) => {
      const msg = sanitizeErrorMessage(err instanceof Error ? err.message : String(err));
      try {
        ctx.ui.notify(`Voice playback error: ${msg}`, 'warning');
      } catch {
        /* ignore stale ctx */
      }
    });
  });

  pi.on('session_shutdown', async () => {
    await teardownSession();
    currentCtx = null;
  });
}
