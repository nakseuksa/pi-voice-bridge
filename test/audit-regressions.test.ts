import assert from 'node:assert/strict';
import { lstat, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it } from 'node:test';
import type { ExtensionAPI, ExtensionContext, ExtensionUIContext } from '@earendil-works/pi-coding-agent';
import piVoiceBridgeExtension, { isEscapeInput } from '../extensions/voice.ts';
import { CAPTURE_FRAME_BYTES } from '../src/audio/chunker.ts';
import { createFakeMedia, createFfmpegMedia } from '../src/audio/media.ts';
import { UtteranceSegmenter } from '../src/audio/segmenter.ts';
import { createFakeVadEngine, createFluidVadEngine, type VadEngine } from '../src/audio/vad.ts';
import { sanitizeEnvForSubprocess } from '../src/config/env-file.ts';
import {
  DEFAULT_SETTINGS,
  loadSettings,
  normalizeSettings,
  readShortcutSync,
  saveSettings,
  validateShortcut,
  type VoiceSettings,
} from '../src/config/settings.ts';
import { VoiceController } from '../src/core/controller.ts';
import { deriveStatusBadge } from '../src/core/state.ts';
import { canBypassSummary, redactSecrets } from '../src/core/text.ts';
import {
  createDashScopeAsrProvider,
  createDashScopeSummarizerProvider,
  createDashScopeTtsProvider,
} from '../src/providers/dashscope.ts';
import { createLocalHttpAsrProvider } from '../src/providers/local-http.ts';
import {
  createOpenRouterAsrProvider,
  createOpenRouterSummarizerProvider,
  createOpenRouterTtsProvider,
  fetchOpenRouterAudioCatalog,
} from '../src/providers/openrouter.ts';
import { buildProviders } from '../src/providers/registry.ts';
import {
  ProviderError,
  classifyHttpError,
  isPrivateOrLoopbackIp,
  responseToAsyncChunks,
  secureDownloadAudioStream,
  type AsrProvider,
  type FetchLike,
  type SummarizerProvider,
  type TtsProvider,
} from '../src/providers/types.ts';
import { runVoiceDoctor } from '../src/ui/doctor.ts';
import { showVoiceSettingsPanel } from '../src/ui/settings-panel.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const FAKE_BINS_DIR = HERE.endsWith(join('dist', 'test'))
  ? join(HERE, '..', '..', 'test', 'fake-bins')
  : join(HERE, 'fake-bins');
const FAKE_FFMPEG = join(FAKE_BINS_DIR, 'fake-ffmpeg.mjs');
const FAKE_FFPLAY = join(FAKE_BINS_DIR, 'fake-ffplay.mjs');

function makeFrame(amplitude: number): Uint8Array {
  const buf = new Uint8Array(CAPTURE_FRAME_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < CAPTURE_FRAME_BYTES / 2; i += 1) {
    view.setInt16(i * 2, amplitude, true);
  }
  return buf;
}

function makeMockPiHost() {
  const handlers = new Map<string, ((event: unknown, ctx: ExtensionContext) => unknown)[]>();
  const commands = new Map<string, { handler: (args: string, ctx: ExtensionContext) => Promise<void> }>();
  const shortcuts = new Map<string, (ctx: ExtensionContext) => Promise<void> | void>();
  const sentUserMessages: { text: string; options?: unknown }[] = [];
  const notifications: { message: string; level?: string }[] = [];
  const statuses: (string | undefined)[] = [];
  let terminalInputHandler: ((data: string) => { consume?: boolean } | undefined) | null = null;
  let editorText = '';
  let idle = true;
  let pending = false;

  const ctx = {
    mode: 'tui',
    hasUI: true,
    cwd: '/tmp',
    isIdle: () => idle,
    hasPendingMessages: () => pending,
    ui: {
      notify(message: string, level?: string) {
        notifications.push({ message, ...(level ? { level } : {}) });
      },
      setStatus(_key: string, text: string | undefined) {
        statuses.push(text);
      },
      setWidget() {},
      getEditorText: () => editorText,
      setEditorText(next: string) {
        editorText = next;
      },
      onTerminalInput(fn: (data: string) => { consume?: boolean } | undefined) {
        terminalInputHandler = fn;
        return () => {
          if (terminalInputHandler === fn) terminalInputHandler = null;
        };
      },
      async select() {
        return undefined;
      },
      async confirm() {
        return false;
      },
      async input() {
        return undefined;
      },
    },
  } as unknown as ExtensionContext;

  const pi = {
    on(event: string, handler: (ev: unknown, c: ExtensionContext) => unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
      return () => {};
    },
    registerCommand(name: string, opts: { handler: (args: string, c: ExtensionContext) => Promise<void> }) {
      commands.set(name, opts);
    },
    registerShortcut(id: string, opts: { handler: (c: ExtensionContext) => Promise<void> | void }) {
      shortcuts.set(id, opts.handler);
    },
    registerEntryRenderer() {},
    sendUserMessage(content: string, options?: unknown) {
      sentUserMessages.push({ text: content, options });
      for (const h of handlers.get('input') ?? []) {
        h({ type: 'input', text: content, source: 'extension' }, ctx);
      }
    },
    appendEntry() {},
  } as unknown as ExtensionAPI;

  async function emit(event: string, payload: unknown): Promise<void> {
    for (const h of handlers.get(event) ?? []) {
      await h(payload, ctx);
    }
  }

  return {
    pi,
    ctx,
    commands,
    shortcuts,
    sentUserMessages,
    notifications,
    statuses,
    emit,
    setIdle(v: boolean) {
      idle = v;
    },
    setPending(v: boolean) {
      pending = v;
    },
    get editorText() {
      return editorText;
    },
    sendTerminalKey(data: string) {
      return terminalInputHandler?.(data);
    },
  };
}

describe('Audit regression suite (H1-H3, M1-M9, L1-L14, E4-E5)', () => {
  it('H1: agent_settled returns immediately without awaiting playback and allows typing input to interrupt (INV-2)', async () => {
    const host = makeMockPiHost();
    const media = createFakeMedia({ playDelayMs: 250 });

    piVoiceBridgeExtension(host.pi, {
      settings: DEFAULT_SETTINGS,
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '开始任务' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize() {
          return {
            format: 'mp3',
            chunks: (async function* () {
              yield new Uint8Array([1, 2]);
              yield new Uint8Array([3, 4]);
            })(),
          };
        },
      },
    });

    const shortcut = host.shortcuts.get('alt+m')!;
    await shortcut(host.ctx);
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await shortcut(host.ctx);
    await new Promise((resolve) => setTimeout(resolve, 30));

    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '任务已完成。' }] }],
    });

    const t0 = Date.now();
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    const elapsed = Date.now() - t0;

    // Must return immediately so Pi never defers user input / /voice commands
    assert.ok(elapsed < 100, `agent_settled blocked for ${String(elapsed)}ms`);

    // Typing input arrives immediately while playback is in flight and aborts playback (INV-2)
    await new Promise((resolve) => setTimeout(resolve, 30));
    await host.emit('input', { type: 'input', text: 'stop talking', source: 'interactive' });
    await new Promise((resolve) => setTimeout(resolve, 300));

    assert.ok(media.clearPlaybackCount >= 1);
    assert.equal(media.playedStreams.length, 0);
    await host.emit('session_shutdown', { type: 'session_shutdown' });
  });

  it('H2: concurrent ensureStarted calls share one in-flight start and teardown mid-start leaves no orphan', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-h2-'));
    try {
      const settingsPath = join(dir, 'settings.json');
      await writeFile(settingsPath, JSON.stringify({ inputMode: 'manual' }), 'utf8');
      const host = makeMockPiHost();
      let captureStarts = 0;
      const baseMedia = createFakeMedia();
      const media = {
        ...baseMedia,
        async startCapture() {
          captureStarts += 1;
          await new Promise((resolve) => setTimeout(resolve, 40));
          return baseMedia.startCapture();
        },
      };

      piVoiceBridgeExtension(host.pi, {
        settingsPath,
        media,
        env: { DASHSCOPE_API_KEY: 'sk-test1234567890' },
        asr: { id: 'dashscope', async transcribe() { return { text: 'ok' }; } },
        summarizer: { id: 'none', async summarize(r) { return r.text; } },
        tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      });

      const voiceCmd = host.commands.get('voice')!;
      // Trigger two concurrent starts simultaneously
      await Promise.all([
        voiceCmd.handler('start', host.ctx),
        voiceCmd.handler('start', host.ctx),
      ]);
      // Only one session active; starting talk once starts capture once
      await voiceCmd.handler('talk', host.ctx);
      assert.equal(captureStarts, 1);

      // Now teardown and race start vs stop
      await voiceCmd.handler('stop', host.ctx);
      const startP = voiceCmd.handler('start', host.ctx);
      const stopP = voiceCmd.handler('stop', host.ctx);
      await Promise.all([startP, stopP]);

      // After stop finishes, session must be inactive (mute warns session is not active)
      host.notifications.length = 0;
      await voiceCmd.handler('mute', host.ctx);
      assert.ok(host.notifications.some((n) => n.message.includes('not active')));
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('H3: VAD coalesce window does not strand transcript after short noise blip or filtered second ASR', async () => {
    const media = createFakeMedia();
    let frameIndex = 0;
    // Utterance 1: frames 0..19 speech (640ms), 20..59 silence (1280ms)
    // Short blip: frames 60..62 speech (96ms < minSpeechMs=250ms), 63..105 silence
    const vadEngine = createFakeVadEngine(() => {
      const idx = frameIndex;
      frameIndex += 1;
      if (idx < 20) return 0.9;
      if (idx < 60) return 0.05;
      if (idx < 63) return 0.9;
      return 0.05;
    });

    const asr: AsrProvider = {
      id: 'dashscope',
      async transcribe() {
        await new Promise((resolve) => setTimeout(resolve, 40));
        return { text: 'hello world' };
      },
    };
    const summarizer: SummarizerProvider = { id: 'none', async summarize(r) { return r.text; } };
    const tts: TtsProvider = { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } };
    const filled: string[] = [];

    const settings: VoiceSettings = {
      ...DEFAULT_SETTINGS,
      inputMode: 'vad',
      vad: { ...DEFAULT_SETTINGS.vad, coalesceWindowMs: 120, silenceDurationMs: 1200, minSpeechMs: 250 },
    };

    const controller = new VoiceController({
      settings,
      media,
      asr,
      summarizer,
      tts,
      createVadEngine: () => vadEngine,
      host: {
        sendVoiceMessage() {},
        fillEditor(text) {
          filled.push(text);
        },
        onStateChange() {},
        notify() {},
      },
    });

    await controller.start('vad');
    const loud = makeFrame(8000);
    const silent = makeFrame(0);
    const feedFrames = async (frame: Uint8Array, count: number) => {
      for (let i = 0; i < count; i += 1) {
        media.emitFrame(frame);
        if ((i + 1) % 10 === 0) {
          await new Promise((resolve) => setTimeout(resolve, 1));
        }
      }
      await new Promise((resolve) => setTimeout(resolve, 2));
    };

    // Scenario 1: Utterance #1 -> ASR in flight -> short 3-frame noise blip while ASR #1 returns -> silence ends blip
    await feedFrames(loud, 20);
    await feedFrames(silent, 40);
    // Emit short noise blip right while ASR #1 is in flight (40ms)
    await feedFrames(loud, 3);
    await new Promise((resolve) => setTimeout(resolve, 60));
    // Now blip ends in silence (< minSpeechMs -> no utterance emitted)
    await feedFrames(silent, 42);

    await new Promise((resolve) => setTimeout(resolve, 250));
    assert.deepEqual(filled, ['hello world']);
    await controller.stop();

    // Scenario 2: ASR #1 returns, timer fires while ASR #2 is in flight, then ASR #2 returns empty/filtered
    const media2 = createFakeMedia();
    let idx2 = 0;
    const vad2 = createFakeVadEngine(() => {
      const i = idx2++;
      // Utterance 1: 0..15 speech, 16..55 silence; Utterance 2: 56..71 speech, 72..111 silence
      if (i < 16) return 0.9;
      if (i < 56) return 0.05;
      if (i < 72) return 0.9;
      return 0.05;
    });
    let asrCalls = 0;
    const filled2: string[] = [];
    const controller2 = new VoiceController({
      settings: {
        ...DEFAULT_SETTINGS,
        inputMode: 'vad',
        vad: { ...DEFAULT_SETTINGS.vad, coalesceWindowMs: 80, silenceDurationMs: 1200, minSpeechMs: 250 },
      },
      media: media2,
      asr: {
        id: 'dashscope',
        async transcribe() {
          asrCalls += 1;
          if (asrCalls === 1) return { text: 'first chunk' };
          await new Promise((resolve) => setTimeout(resolve, 120));
          return { text: '' }; // empty / rejected second ASR
        },
      },
      summarizer,
      tts,
      createVadEngine: () => vad2,
      host: {
        sendVoiceMessage() {},
        fillEditor(text) {
          filled2.push(text);
        },
        onStateChange() {},
        notify() {},
      },
    });
    await controller2.start('vad');
    const feed2 = async (frame: Uint8Array, count: number) => {
      for (let i = 0; i < count; i += 1) {
        media2.emitFrame(frame);
        if ((i + 1) % 10 === 0) await new Promise((r) => setTimeout(r, 1));
      }
      await new Promise((r) => setTimeout(r, 2));
    };
    await feed2(loud, 16);
    await feed2(silent, 40);
    await feed2(loud, 16);
    await feed2(silent, 40);
    await new Promise((resolve) => setTimeout(resolve, 350));
    assert.deepEqual(filled2, ['first chunk']);
    await controller2.stop();
  });

  it('M1: SSRF guard blocks hex IPv4-mapped IPv6, NAT64, site-local, expanded loopback, and allows public IPs', async () => {
    const mustBlock = [
      '::ffff:7f00:1',
      '::ffff:a9fe:a9fe',
      '::ffff:127.0.0.1',
      '::ffff:10.0.0.1',
      '0:0:0:0:0:0:0:1',
      '::7f00:1',
      'fec0::1',
      '64:ff9b::7f00:1',
      '198.18.0.1',
      '192.0.0.1',
      'ff02::1',
      'fe80::1%eth0',
    ];
    for (const ip of mustBlock) {
      assert.equal(isPrivateOrLoopbackIp(ip), true, `Expected ${ip} to be blocked`);
    }

    const mustAllow = ['8.8.8.8', '1.1.1.1', '::ffff:808:808', '2606:4700:4700::1111'];
    for (const ip of mustAllow) {
      assert.equal(isPrivateOrLoopbackIp(ip), false, `Expected ${ip} to be allowed`);
    }

    await assert.rejects(
      () =>
        secureDownloadAudioStream('https://[::ffff:127.0.0.1]/audio.mp3', {
          provider: 'dashscope',
          format: 'mp3',
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'ssrf_blocked',
    );
    await assert.rejects(
      () =>
        secureDownloadAudioStream('https://[::ffff:169.254.169.254]/latest/meta-data', {
          provider: 'dashscope',
          format: 'mp3',
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'ssrf_blocked',
    );
  });

  it('M2 & M5 & M6: media stops in-flight capture start, reports signal/code=0 exits, and cleans up ffplay on stream throw', async () => {
    // M2: stopCapture during slow startCapture cancels startup cleanly without leaving capture active
    const slowMedia = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFMPEG_MODE: 'slow-start' },
    });
    const startP = slowMedia.startCapture();
    await new Promise((resolve) => setTimeout(resolve, 30));
    await slowMedia.stopCapture();
    await startP;
    await slowMedia.close();

    // M5: unexpected exit with code 0 emits error
    const exitZeroErrors: string[] = [];
    const exitZeroMedia = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFMPEG_MODE: 'exit-zero-after-frames' },
    });
    exitZeroMedia.onError((m) => exitZeroErrors.push(m));
    await exitZeroMedia.startCapture();
    await new Promise((resolve) => setTimeout(resolve, 150));
    assert.ok(exitZeroErrors.some((e) => e.includes('exited unexpectedly')));
    await exitZeroMedia.close();

    // M5: unexpected exit via signal (code === null) emits error
    const sigErrors: string[] = [];
    const sigMedia = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFMPEG_MODE: 'signal-after-frames' },
    });
    sigMedia.onError((m) => sigErrors.push(m));
    await sigMedia.startCapture();
    await new Promise((resolve) => setTimeout(resolve, 150));
    assert.ok(sigErrors.some((e) => e.includes('signal SIGTERM')));
    await sigMedia.close();

    // M6: playStream throwing mid-stream kills ffplay and does not hang or leave unhandled rejection
    const playMedia = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFPLAY_MODE: 'slow' },
    });
    await assert.rejects(
      () =>
        playMedia.playStream({
          format: 'mp3',
          chunks: (async function* () {
            yield new Uint8Array([1, 2, 3]);
            throw new Error('upstream network dropped');
          })(),
        }),
      /upstream network dropped/,
    );
    await playMedia.close();
  });

  it('M2 (controller): startVadPipeline stops capture if muted mid-start, and L2 resets capture on start failure', async () => {
    let releaseStart: (() => void) | null = null;
    let stopCalled = 0;
    const baseMedia = createFakeMedia();
    const racingMedia = {
      ...baseMedia,
      async startCapture() {
        await new Promise<void>((resolve) => {
          releaseStart = resolve;
        });
        await baseMedia.startCapture();
      },
      async stopCapture() {
        stopCalled += 1;
        return baseMedia.stopCapture();
      },
    };

    const controller = new VoiceController({
      settings: { ...DEFAULT_SETTINGS, inputMode: 'vad' },
      media: racingMedia,
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      createVadEngine: () => createFakeVadEngine(() => 0),
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify() {} },
    });

    const startP = controller.start('vad');
    await new Promise((resolve) => setTimeout(resolve, 15));
    // Mute while startCapture is still awaiting
    const muteP = controller.toggleMute();
    releaseStart!();
    await Promise.all([startP, muteP]);

    assert.equal(controller.state.capture, 'muted');
    assert.equal(baseMedia.captureActive, false);
    assert.ok(stopCalled >= 1);
    await controller.stop();

    // L2: failed VAD startup resets capture from 'starting' to 'off' so badge shows error
    const failMedia = {
      ...createFakeMedia(),
      async startCapture() {
        throw new Error('mic busy');
      },
    };
    const failController = new VoiceController({
      settings: { ...DEFAULT_SETTINGS, inputMode: 'vad' },
      media: failMedia,
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      createVadEngine: () => createFakeVadEngine(() => 0),
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify() {} },
    });

    await failController.start('vad');
    assert.equal(failController.state.capture, 'off');
    const badge = deriveStatusBadge(failController.state, {
      shortcutLabel: 'Alt+M',
      duplex: 'half',
      maxRecordingMs: 120_000,
      nowMs: Date.now(),
    });
    assert.ok(badge?.includes('⚠'), `Expected error badge, got ${String(badge)}`);
    await failController.stop();
  });

  it('M3: stopping and restarting the same VoiceController dispatches new transcripts without seq holes', async () => {
    const media = createFakeMedia();
    let callNum = 0;
    const asr: AsrProvider = {
      id: 'dashscope',
      async transcribe({ signal }) {
        callNum += 1;
        const myCall = callNum;
        if (myCall === 1) {
          await new Promise((resolve) => {
            const t = setTimeout(resolve, 200);
            signal?.addEventListener('abort', () => {
              clearTimeout(t);
              resolve(undefined);
            });
          });
          return { text: 'old slow 1' };
        }
        if (myCall === 2) {
          return { text: 'old fast 2' };
        }
        return { text: 'new session 3' };
      },
    };
    const sent: string[] = [];
    const controller = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media,
      asr,
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      host: {
        sendVoiceMessage(text) {
          sent.push(text);
        },
        fillEditor() {},
        onStateChange() {},
        notify() {},
      },
    });

    await controller.start('manual');
    // Recording #1 (slow)
    await controller.startManualRecording();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await controller.stopManualAndTranscribe();
    // Recording #2 (fast -> completes into completedAsr waiting behind #1)
    await controller.startManualRecording();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await controller.stopManualAndTranscribe();
    await new Promise((resolve) => setTimeout(resolve, 20));

    // Stop and restart same controller instance
    await controller.stop();
    await controller.start('manual');

    // Recording #3 in new session must dispatch cleanly
    await controller.startManualRecording();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await controller.stopManualAndTranscribe();
    await controller.waitForIdleForTest();

    assert.deepEqual(sent, ['new session 3']);
    await controller.stop();
  });

  it('M4 & E5: cancelling privacy menu preserves redaction=true and settings panel returns normalized settings', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-m4-'));
    try {
      const settingsPath = join(dir, 'settings.json');
      const selectResponses: (string | undefined)[] = [
        // Open Privacy menu
        'Privacy: redact=true, OR sum data=deny',
        // Press Esc on redaction select -> undefined!
        undefined,
        // Save settings
        'Save settings (no changes)',
      ];
      let idx = 0;
      const ui: Pick<ExtensionUIContext, 'select' | 'input' | 'confirm' | 'notify'> = {
        async select(_title, items) {
          const next = selectResponses[idx];
          idx += 1;
          if (next === undefined) return undefined;
          return items.find((i) => i === next) ?? next;
        },
        async input() {
          return undefined;
        },
        async confirm() {
          return false;
        },
        notify() {},
      };

      const res = await showVoiceSettingsPanel(ui, settingsPath);
      assert.equal(res.saved, true);
      assert.equal(res.settings.privacy.redactSecretsBeforeSummary, true);
      const reloaded = await loadSettings(settingsPath);
      assert.equal(reloaded.settings.privacy.redactSecretsBeforeSummary, true);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('M8: busyDelivery=editor uses host.isBusy() even if session started mid-run without agent_start', async () => {
    const host = makeMockPiHost();
    const media = createFakeMedia();
    host.setIdle(false); // Agent is already running before voice starts!

    piVoiceBridgeExtension(host.pi, {
      settings: { ...DEFAULT_SETTINGS, busyDelivery: 'editor' },
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '先放进编辑器' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
    });

    const shortcut = host.shortcuts.get('alt+m')!;
    await shortcut(host.ctx);
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await shortcut(host.ctx);
    await new Promise((resolve) => setTimeout(resolve, 30));

    assert.equal(host.sentUserMessages.length, 0);
    assert.equal(host.editorText, '先放进编辑器');
    await host.emit('session_shutdown', { type: 'session_shutdown' });
  });

  it('M9 & L6 & L12: DashScope SSE surfaces error frames, parses unterminated final line, respects disableReasoning, and cancels body on early break', async () => {
    // M9a: SSE error frame throws ProviderError instead of empty stream
    const errSseFetch: FetchLike = async () => {
      const sse = 'event: error\ndata: {"code":"InvalidParameter","message":"voice not found"}\n\n';
      return new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(new TextEncoder().encode(sse));
            c.close();
          },
        }),
        { status: 200, headers: { 'content-type': 'text/event-stream' } },
      );
    };
    const ttsErr = createDashScopeTtsProvider({
      id: 'dashscope',
      apiKey: 'sk-test1234567890',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: true,
      ttsTimeoutMs: 5000,
      fetchImpl: errSseFetch,
    });
    const errStream = await ttsErr.synthesize({ text: 'hi', format: 'mp3' });
    await assert.rejects(async () => {
      for await (const _chunk of errStream.chunks) {
        /* consume */
      }
    }, (err: unknown) => err instanceof ProviderError && /InvalidParameter.*voice not found/.test(err.message));

    // M9b: Final unterminated SSE line (no trailing \n) is still parsed
    const unterminatedSseFetch: FetchLike = async () => {
      const b64 = Buffer.from([0xaa, 0xbb, 0xcc]).toString('base64');
      const sse = `data: {"output":{"audio":{"data":"${b64}"}}}`;
      return new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(new TextEncoder().encode(sse));
            c.close();
          },
        }),
        { status: 200, headers: { 'content-type': 'text/event-stream' } },
      );
    };
    const ttsUnterm = createDashScopeTtsProvider({
      id: 'dashscope',
      apiKey: 'sk-test1234567890',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: true,
      ttsTimeoutMs: 5000,
      fetchImpl: unterminatedSseFetch,
    });
    const okStream = await ttsUnterm.synthesize({ text: 'hi', format: 'mp3' });
    const received: Buffer[] = [];
    for await (const chunk of okStream.chunks) received.push(Buffer.from(chunk));
    assert.deepEqual([...Buffer.concat(received)], [0xaa, 0xbb, 0xcc]);

    // L6: DashScope summarizer respects disableReasoning: false
    let capturedBody: Record<string, unknown> = {};
    const sumProvider = createDashScopeSummarizerProvider({
      id: 'dashscope',
      apiKey: 'sk-test1234567890',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      disableReasoning: false,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: true,
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(JSON.stringify({ choices: [{ message: { content: 'done' } }] }), { status: 200 });
      },
    });
    await sumProvider.summarize({ text: 'long reply' });
    assert.equal('enable_thinking' in capturedBody, false);

    // L12: early break cancels underlying ReadableStream reader
    let cancelled = false;
    const cancelRes = new Response(
      new ReadableStream<Uint8Array>({
        pull(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
        },
        cancel() {
          cancelled = true;
        },
      }),
    );
    for await (const _chunk of responseToAsyncChunks(cancelRes)) {
      break;
    }
    assert.equal(cancelled, true);
  });

  it('L3 & L4 & L5: TTS header timeout does not truncate long playback; OpenRouter catalog fails on 401 and does not poison cache', async () => {
    // L3: header timeout 80ms; headers arrive in 10ms, chunks arrive at 50ms + 50ms (total 110ms > 80ms) -> succeeds!
    const streamingTts = createOpenRouterTtsProvider({
      apiKey: 'sk-or-test123456',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: 'qwen/qwen-audio-3.1-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'google/gemini-2.5-flash-lite',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
      ttsTimeoutMs: 80,
      fetchImpl: async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
        return new Response(
          new ReadableStream<Uint8Array>({
            async start(c) {
              await new Promise((r) => setTimeout(r, 45));
              c.enqueue(new Uint8Array([1, 2]));
              await new Promise((r) => setTimeout(r, 45));
              c.enqueue(new Uint8Array([3, 4]));
              c.close();
            },
          }),
          { status: 200, headers: { 'content-type': 'audio/mpeg' } },
        );
      },
    });
    const stream = await streamingTts.synthesize({ text: 'hello', format: 'mp3' });
    const chunks: Buffer[] = [];
    for await (const ch of stream.chunks) chunks.push(Buffer.from(ch));
    assert.deepEqual([...Buffer.concat(chunks)], [1, 2, 3, 4]);

    // L4: OpenRouter retry reuses the same AbortSignal across both attempts
    const signals: (AbortSignal | null | undefined)[] = [];
    const sum = createOpenRouterSummarizerProvider({
      apiKey: 'sk-or-test123456',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: 'openai/whisper-1',
      asrTimeoutMs: 5000,
      summarizerModel: 'google/gemini-2.5-flash-lite',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        signals.push(init?.signal);
        if (signals.length === 1) {
          return new Response(JSON.stringify({ error: { message: 'reasoning unsupported' } }), { status: 400 });
        }
        return new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }] }), { status: 200 });
      },
    });
    assert.equal(await sum.summarize({ text: 'test' }), 'ok');
    assert.equal(signals.length, 2);
    assert.equal(signals[0], signals[1]);

    // L4 for ASR too
    const asrSignals: (AbortSignal | null | undefined)[] = [];
    const asr = createOpenRouterAsrProvider({
      apiKey: 'sk-or-test123456',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: 'openai/whisper-1',
      asrTimeoutMs: 5000,
      summarizerModel: 'google/gemini-2.5-flash-lite',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        asrSignals.push(init?.signal);
        if (asrSignals.length === 1) {
          return new Response('verbose_json not supported', { status: 400 });
        }
        return new Response(JSON.stringify({ text: 'hello' }), { status: 200 });
      },
    });
    assert.equal((await asr.transcribe({ wav: new Uint8Array(44), durationMs: 500 })).text, 'hello');
    assert.equal(asrSignals.length, 2);
    assert.equal(asrSignals[0], asrSignals[1]);

    // L5: OpenRouter catalog throws auth ProviderError on 401 and does not cache failure
    const uniqueUrl = `https://openrouter.example.test/l5-${String(Date.now())}`;
    await assert.rejects(
      () =>
        fetchOpenRouterAudioCatalog({
          apiKey: 'sk-or-bad-key',
          baseUrl: uniqueUrl,
          fetchImpl: async () => new Response('unauthorized', { status: 401 }),
        }),
      (err: unknown) => err instanceof ProviderError && err.code === 'auth',
    );
    const catalog = await fetchOpenRouterAudioCatalog({
      apiKey: 'sk-or-bad-key',
      baseUrl: uniqueUrl,
      fetchImpl: async (url) => {
        if (String(url).includes('transcriptions')) {
          return new Response(JSON.stringify({ data: [{ id: 'qwen/asr' }] }), { status: 200 });
        }
        return new Response(JSON.stringify({ data: [{ id: 'qwen/tts', output_modalities: [] }] }), { status: 200 });
      },
    });
    assert.deepEqual(catalog.transcriptionModels, ['qwen/asr']);
  });

  it('L1: throwing host callbacks in executeAsrJob do not stall pending ASR queue', async () => {
    const media = createFakeMedia();
    let count = 0;
    const seen: string[] = [];
    const controller = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media,
      asr: {
        id: 'dashscope',
        async transcribe() {
          count += 1;
          return { text: `msg-${String(count)}` };
        },
      },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      host: {
        sendVoiceMessage(text) {
          seen.push(text);
          if (seen.length === 1) throw new Error('simulated stale host throw');
        },
        fillEditor() {},
        onStateChange() {},
        notify() {},
      },
    });

    await controller.start('manual');
    for (let j = 0; j < 3; j += 1) {
      await controller.startManualRecording();
      for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
      await controller.stopManualAndTranscribe();
    }
    await controller.waitForIdleForTest();
    assert.deepEqual(seen, ['msg-1', 'msg-2', 'msg-3']);
    await controller.stop();
  });

  it('L7: full-duplex barge-in preserves speechFrames spoken before playback started', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'full',
      threshold: 0.5,
      silenceDurationMs: 128,
      prefixPaddingMs: 64,
      minSpeechMs: 128,
      bargeInMinSpeechMs: 96,
      echoCooldownMs: 400,
      maxUtteranceMs: 10_000,
      minRmsThreshold: 0.004,
    });
    const loud = makeFrame(8000);
    const silent = makeFrame(0);

    // 5 frames (160ms) spoken BEFORE playback begins
    for (let i = 0; i < 5; i += 1) {
      seg.processFrame(loud, 0.9, { isPlaying: false, echoCooldownUntilMs: 0, nowMs: i * 32 });
    }
    assert.equal(seg.isSpeaking, true);

    // Playback begins while user is still speaking -> 3 frames (96ms) confirm barge-in
    let confirmed = false;
    for (let i = 0; i < 3; i += 1) {
      const { events } = seg.processFrame(loud, 0.9, { isPlaying: true, echoCooldownUntilMs: 0, nowMs: 160 + i * 32 });
      if (events.some((e) => e.type === 'barge_in_confirmed')) confirmed = true;
    }
    assert.equal(confirmed, true);

    // Silence ends the utterance -> duration must include pre-playback 160ms + 96ms barge-in + 128ms silence = 384ms
    let emittedDuration = 0;
    for (let i = 0; i < 5; i += 1) {
      const { events } = seg.processFrame(silent, 0.05, { isPlaying: false, echoCooldownUntilMs: 0, nowMs: 260 + i * 32 });
      const u = events.find((e) => e.type === 'utterance');
      if (u && u.type === 'utterance') emittedDuration = u.durationMs;
    }
    assert.ok(emittedDuration >= 384, `Expected pre-playback frames preserved (>=384ms), got ${String(emittedDuration)}ms`);
  });

  it('L9 & L10: stripInlineMarkdown preserves snake_case and multiplication; redactSecrets covers JWT, AIza, Stripe, Slack, env', () => {
    const bypass = canBypassSummary('check my_var_name, foo__bar__baz, and a * b * c with **bold** and _italic_', {
      bypassMaxChars: 120,
      truncated: false,
    });
    assert.equal(bypass.bypass, true);
    assert.equal(bypass.spokenText, 'check my_var_name, foo__bar__baz, and a * b * c with bold and italic');

    const redacted = redactSecrets(
      [
        'jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.abcdefghijkl',
        'gcp=AIzaSyA123456789012345678901234567890123',
        'stripe=sk_live_1234567890abcdef123456',
        'slack=xapp-1-A0123456789-abcdef',
        'gh=github_pat_1234567890abcdefghij',
        'MY_SERVICE_API_KEY=supersecretvalue99',
      ].join(' '),
    );
    assert.equal(redacted.includes('eyJhbGci'), false);
    assert.equal(redacted.includes('AIzaSy'), false);
    assert.equal(redacted.includes('sk_live_'), false);
    assert.equal(redacted.includes('xapp-'), false);
    assert.equal(redacted.includes('github_pat_'), false);
    assert.equal(redacted.includes('supersecretvalue99'), false);
  });

  it('L13, L14, E4, E5: validates/lowercases shortcuts, matches Kitty Escape, and strips secrets from subprocess env', async () => {
    // L13 + E5 shortcut validation & lowercasing
    assert.equal(validateShortcut('Alt+M').ok, true);
    assert.equal(validateShortcut('f2').ok, true);
    assert.equal(validateShortcut('a').ok, false);
    assert.equal(validateShortcut('ctrl+c').ok, false);
    assert.equal(validateShortcut('escape').ok, false);
    assert.equal(validateShortcut('opt+m').ok, false);

    const normalized = normalizeSettings({ shortcut: 'Alt+M' });
    assert.equal(normalized.settings.shortcut, 'alt+m');
    const invalid = normalizeSettings({ shortcut: 'a' });
    assert.equal(invalid.settings.shortcut, 'alt+m');
    assert.ok(invalid.diagnostics.some((d) => d.includes('Invalid shortcut')));

    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-l13-'));
    try {
      const p = join(dir, 'settings.json');
      await writeFile(p, JSON.stringify({ shortcut: 'ctrl+c' }), 'utf8');
      assert.equal(readShortcutSync(p), 'alt+m');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }

    // L14: Kitty CSI u & modifyOtherKeys Escape
    assert.equal(isEscapeInput('\x1b'), true);
    assert.equal(isEscapeInput('\x1b[27u'), true);
    assert.equal(isEscapeInput('\x1b[27;1u'), true);
    assert.equal(isEscapeInput('\x1b[27;1:1u'), true);
    assert.equal(isEscapeInput('\x1b[27;65u'), true); // CapsLock + Escape
    assert.equal(isEscapeInput('\x1b[27;1:3u'), false); // key release ignored
    assert.equal(isEscapeInput('\x1b[27;5u'), false); // Ctrl+Escape ignored
    assert.equal(isEscapeInput('\x1b[27;1;27~'), true);

    // E4: subprocess env strips .env keys & secret vars while keeping audio runtime vars
    const cleanEnv = sanitizeEnvForSubprocess(
      {
        PATH: '/usr/bin',
        PULSE_SERVER: 'unix:/run/user/1000/pulse/native',
        XDG_RUNTIME_DIR: '/run/user/1000',
        OPENROUTER_API_KEY: 'sk-or-secret',
        CUSTOM_DOTENV_VAR: 'secret-from-dotenv',
      },
      ['CUSTOM_DOTENV_VAR'],
    );
    assert.equal(cleanEnv.PATH, '/usr/bin');
    assert.equal(cleanEnv.PULSE_SERVER, 'unix:/run/user/1000/pulse/native');
    assert.equal(cleanEnv.OPENROUTER_API_KEY, undefined);
    assert.equal(cleanEnv.CUSTOM_DOTENV_VAR, undefined);
  });
});

describe('Audit 2026-12-08 regression suite (H-1..H-3, M-1..M-8, L-1..L-16)', () => {
  it('H-1 & L-3 & L-4: startVadPipeline single-flights slow init across mute/unmute, never deafens, and throttles/circuit-breaks VAD errors', async () => {
    const media = createFakeMedia();
    const notifications: { message: string; level: string }[] = [];
    const filled: string[] = [];
    let initCalls = 0;
    let initFinished = false;
    let scoreCalls = 0;

    const slowEngine: VadEngine = {
      async init() {
        initCalls += 1;
        await new Promise((resolve) => setTimeout(resolve, 70));
        initFinished = true;
      },
      async scoreFrame() {
        if (!initFinished) throw new Error('FluidVadEngine is not initialized.');
        scoreCalls += 1;
        // First 3 frames speech, next 4 silence
        return scoreCalls <= 3 ? 0.9 : 0.05;
      },
      reset() {},
      async dispose() {
        initFinished = false;
      },
    };

    const controller = new VoiceController({
      settings: {
        ...DEFAULT_SETTINGS,
        inputMode: 'vad',
        vad: {
          ...DEFAULT_SETTINGS.vad,
          minSpeechMs: 64,
          silenceDurationMs: 96,
          prefixPaddingMs: 0,
          echoCooldownMs: 0,
          coalesceWindowMs: 0,
        },
      },
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: 'vad still hears' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      createVadEngine: () => slowEngine,
      host: {
        sendVoiceMessage() {},
        fillEditor(text) { filled.push(text); },
        onStateChange() {},
        notify(message, level) { notifications.push({ message, level }); },
      },
    });

    const firstStart = controller.start('vad');
    await new Promise((resolve) => setTimeout(resolve, 15));
    // Mute -> unmute while first VAD init() is still in flight
    await controller.toggleMute();
    const secondUnmute = controller.toggleMute();
    await Promise.all([firstStart, secondUnmute]);

    assert.equal(initCalls, 1);
    assert.equal(controller.state.capture, 'listening');
    assert.equal(notifications.filter((n) => n.message.includes('VAD error')).length, 0);

    // Emit frames after both settle: VAD must still be alive and transcribe!
    for (let i = 0; i < 3; i += 1) media.emitFrame(makeFrame(9000));
    for (let i = 0; i < 4; i += 1) media.emitFrame(makeFrame(0));
    await new Promise((resolve) => setTimeout(resolve, 40));
    await controller.waitForIdleForTest();
    assert.deepEqual(filled, ['vad still hears']);
    await controller.stop();

    // L-4: Continuous VAD scoreFrame errors are rate-limited and trip circuit breaker (failCapture)
    const errMedia = createFakeMedia();
    const errNotes: string[] = [];
    const brokenVad: VadEngine = {
      async init() {},
      async scoreFrame() { throw new Error('wasm trap'); },
      reset() {},
      async dispose() {},
    };
    const errController = new VoiceController({
      settings: { ...DEFAULT_SETTINGS, inputMode: 'vad' },
      media: errMedia,
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      createVadEngine: () => brokenVad,
      host: {
        sendVoiceMessage() {},
        fillEditor() {},
        onStateChange() {},
        notify(msg) { errNotes.push(msg); },
      },
    });
    await errController.start('vad');
    for (let i = 0; i < 12; i += 1) errMedia.emitFrame(makeFrame(8000));
    await new Promise((resolve) => setTimeout(resolve, 50));
    assert.equal(errController.state.capture, 'off');
    assert.ok(errNotes.length <= 2, `Expected throttled VAD notifications (<=2), got ${String(errNotes.length)}`);
    assert.ok(errNotes.some((m) => m.includes('VAD stopped after repeated errors')));
    await errController.stop();
  });

  it('H-2: startCapture following stopCapture while earlier start is pending restarts cleanly and produces live frames', async () => {
    const media = createFfmpegMedia({
      captureCommand: [process.execPath, FAKE_FFMPEG],
      playbackCommand: [process.execPath, FAKE_FFPLAY],
      env: { ...process.env, FAKE_FFMPEG_MODE: 'slow-start' },
    });
    const frames: Uint8Array[] = [];
    media.onCaptureFrame((f) => frames.push(f));

    const startA = media.startCapture();
    await new Promise((resolve) => setTimeout(resolve, 25));
    const stopP = media.stopCapture();
    // Trigger start B immediately while A is still settling from stopCapture
    const startB = media.startCapture();
    await Promise.all([startA, stopP, startB]);

    await new Promise((resolve) => setTimeout(resolve, 80));
    assert.ok(frames.length >= 1, `Expected live frames after start B resolved, got ${String(frames.length)}`);
    await media.stopCapture();
    await media.close();
  });

  it('H-3: VAD confirm mode & busyDelivery=editor speak replies on Enter confirmation while unrelated typing still suppresses TTS', async () => {
    const host = makeMockPiHost();
    const media = createFakeMedia();
    const spoken: string[] = [];
    let frameIdx = 0;
    const vadEngine = createFakeVadEngine(() => {
      const idx = frameIdx++;
      // Utterance 1: 0..3 speech, 4..8 silence; Utterance 2: 9..12 speech, 13..17 silence; Utterance 3: 18..21 speech, 22..26 silence
      const phase = idx % 9;
      return phase < 4 ? 0.9 : 0.05;
    });
    const transcripts = ['帮我看一下 cube ctl 日志', '检查 git 状态', '随便说一句'];
    let asrCall = 0;

    piVoiceBridgeExtension(host.pi, {
      settings: {
        ...DEFAULT_SETTINGS,
        inputMode: 'vad',
        dispatchMode: { manual: 'direct', vad: 'confirm' },
        vad: {
          ...DEFAULT_SETTINGS.vad,
          minSpeechMs: 64,
          silenceDurationMs: 96,
          prefixPaddingMs: 0,
          echoCooldownMs: 0,
          coalesceWindowMs: 0,
        },
      },
      media,
      createVadEngine: () => vadEngine,
      asr: {
        id: 'dashscope',
        async transcribe() {
          return { text: transcripts[asrCall++] ?? '' };
        },
      },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize(r) {
          spoken.push(r.text);
          return { format: 'mp3', chunks: (async function* () { yield new Uint8Array([1, 2]); })() };
        },
      },
    });

    await host.commands.get('voice')!.handler('start', host.ctx);
    const feedUtterance = async () => {
      for (let i = 0; i < 4; i += 1) media.emitFrame(makeFrame(9000));
      for (let i = 0; i < 5; i += 1) media.emitFrame(makeFrame(0));
      await new Promise((resolve) => setTimeout(resolve, 40));
    };

    // Case 1: User fixes minor ASR typo ("cube ctl" -> "kubectl") and presses Enter -> MUST speak!
    await feedUtterance();
    assert.equal(host.editorText, '帮我看一下 cube ctl 日志');
    await host.emit('input', { type: 'input', text: '帮我看一下 kubectl 日志', source: 'interactive' });
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '日志正常。' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.deepEqual(spoken, ['日志正常。']);

    // Case 2: User presses Enter directly without edits -> MUST speak!
    host.ctx.ui.setEditorText('');
    await feedUtterance();
    assert.equal(host.editorText, '检查 git 状态');
    await host.emit('input', { type: 'input', text: '检查 git 状态', source: 'interactive' });
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '工作区干净。' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.deepEqual(spoken, ['日志正常。', '工作区干净。']);

    // Case 3: User deletes voice transcript and types completely unrelated text -> MUST stay silent (INV-1)!
    host.ctx.ui.setEditorText('');
    await feedUtterance();
    await host.emit('input', { type: 'input', text: 'completely unrelated typed command', source: 'interactive' });
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '不应该播报。' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.deepEqual(spoken, ['日志正常。', '工作区干净。']);

    await host.emit('session_shutdown', { type: 'session_shutdown' });
  });

  it('M-1 & L-10: first shortcut in VAD starts listening (not muted), /voice talk does not mute VAD, /voice mode starts directly in target', async () => {
    const host = makeMockPiHost();
    const media = createFakeMedia();
    let vadCreated = 0;

    piVoiceBridgeExtension(host.pi, {
      settings: { ...DEFAULT_SETTINGS, inputMode: 'vad' },
      media,
      createVadEngine: () => {
        vadCreated += 1;
        return createFakeVadEngine(() => 0.05);
      },
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
    });

    // L-10: /voice mode manual while inactive with inputMode='vad' starts directly in manual (zero VAD load!)
    await host.commands.get('voice')!.handler('mode manual', host.ctx);
    assert.equal(vadCreated, 0);
    assert.equal(media.captureActive, false);
    await host.commands.get('voice')!.handler('stop', host.ctx);

    // M-1: First shortcut press in VAD mode starts listening (NOT muted!)
    const shortcut = host.shortcuts.get('alt+m')!;
    await shortcut(host.ctx);
    assert.equal(vadCreated, 1);
    assert.equal(media.captureActive, true);
    assert.equal(host.statuses[host.statuses.length - 1], '🎙 vad');

    // L-10: /voice talk on active VAD session notifies instead of silently muting
    host.notifications.length = 0;
    await host.commands.get('voice')!.handler('talk', host.ctx);
    assert.equal(media.captureActive, true);
    assert.ok(host.notifications.some((n) => n.message.includes('VAD mode')));

    // Second shortcut press mutes VAD as expected
    await shortcut(host.ctx);
    assert.equal(media.captureActive, false);
    assert.equal(host.statuses[host.statuses.length - 1], '🔇 muted');
    await host.emit('session_shutdown', { type: 'session_shutdown' });
  });

  it('M-3 & M-4: DashScope ASR puts language under parameters.asr_options.language and TTS preserves pinned download path when fetchImpl is omitted', async () => {
    // M-3
    const asrBodies: Record<string, unknown>[] = [];
    const asr = createDashScopeAsrProvider({
      id: 'dashscope',
      apiKey: 'sk-test-key',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: false,
      ttsTimeoutMs: 5000,
      fetchImpl: async (_url, init) => {
        asrBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(
          JSON.stringify({ output: { choices: [{ message: { content: [{ text: '你好' }] } }] } }),
          { status: 200 },
        );
      },
    });
    await asr.transcribe({ wav: new Uint8Array(64), durationMs: 500, language: 'zh' });
    await asr.transcribe({ wav: new Uint8Array(64), durationMs: 500, language: 'auto' });
    assert.deepEqual(asrBodies[0]?.parameters, { asr_options: { language: 'zh' } });
    assert.equal('parameters' in asrBodies[1]!, false);

    // M-4a: DashScope TTS passes fetchImpl=undefined to downloadAudioImpl when config.fetchImpl is unset
    const originalFetch = globalThis.fetch;
    let passedFetchImpl: unknown = 'sentinel';
    try {
      globalThis.fetch = (async () =>
        new Response(
          JSON.stringify({ output: { audio: { url: 'https://cdn.example.com/out.mp3' } } }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )) as typeof fetch;

      const tts = createDashScopeTtsProvider({
        id: 'dashscope',
        apiKey: 'sk-test-key',
        baseUrl: 'https://dashscope.aliyuncs.com',
        asrModel: 'qwen-audio-3.0-asr-flash',
        asrTimeoutMs: 5000,
        summarizerModel: 'qwen-flash',
        summarizerTimeoutMs: 5000,
        summarizerMaxTokens: 200,
        ttsModel: 'qwen-audio-3.0-tts-plus',
        ttsStreaming: false,
        ttsTimeoutMs: 5000,
        downloadAudioImpl: async (_url, opts) => {
          passedFetchImpl = opts.fetchImpl;
          return { format: opts.format, chunks: (async function* () { yield new Uint8Array([7]); })() };
        },
      });
      await tts.synthesize({ text: 'hello', format: 'mp3' });
      assert.equal(passedFetchImpl, undefined);
    } finally {
      globalThis.fetch = originalFetch;
    }

    // M-4b: secureDownloadAudioStream invokes pinnedDownloadImpl (not global fetch) when fetchImpl is omitted
    const prevHttpsProxy = process.env.HTTPS_PROXY;
    const prevLowerHttpsProxy = process.env.https_proxy;
    const prevAllProxy = process.env.ALL_PROXY;
    const prevLowerAllProxy = process.env.all_proxy;
    delete process.env.HTTPS_PROXY;
    delete process.env.https_proxy;
    delete process.env.ALL_PROXY;
    delete process.env.all_proxy;
    let pinnedCalled = false;
    try {
      const stream = await secureDownloadAudioStream('https://cdn.example.com/pinned.mp3', {
        provider: 'dashscope',
        format: 'mp3',
        lookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedDownloadImpl: async (_parsed, _host, records, opts) => {
          pinnedCalled = true;
          assert.equal(records[0]?.address, '93.184.216.34');
          return { format: opts.format, chunks: (async function* () { yield new Uint8Array([42]); })() };
        },
      });
      const bytes: Buffer[] = [];
      for await (const c of stream.chunks) bytes.push(Buffer.from(c));
      assert.equal(pinnedCalled, true);
      assert.deepEqual([...Buffer.concat(bytes)], [42]);
    } finally {
      if (prevHttpsProxy !== undefined) process.env.HTTPS_PROXY = prevHttpsProxy;
      if (prevLowerHttpsProxy !== undefined) process.env.https_proxy = prevLowerHttpsProxy;
      if (prevAllProxy !== undefined) process.env.ALL_PROXY = prevAllProxy;
      if (prevLowerAllProxy !== undefined) process.env.all_proxy = prevLowerAllProxy;
    }
  });

  it('M-5: full-duplex segmenter does not count mid-probability pre-playback speech as silence', () => {
    const seg = new UtteranceSegmenter({
      duplex: 'full',
      threshold: 0.5, // positive=0.5, negative=0.35
      silenceDurationMs: 128, // 4 frames
      prefixPaddingMs: 0,
      minSpeechMs: 96,
      bargeInMinSpeechMs: 256,
      echoCooldownMs: 400,
      maxUtteranceMs: 10_000,
      minRmsThreshold: 0.004,
    });
    const loud = makeFrame(8000);

    // User starts speaking before playback begins
    for (let i = 0; i < 4; i += 1) {
      seg.processFrame(loud, 0.9, { isPlaying: false, echoCooldownUntilMs: 0, nowMs: i * 32 });
    }
    assert.equal(seg.isSpeaking, true);

    // Playback begins; user continues speaking at probability 0.42 (>= negative 0.35, < positive 0.5) for 10 frames (320ms > silenceDurationMs=128ms)
    const emittedDuringPlayback: unknown[] = [];
    for (let i = 0; i < 10; i += 1) {
      const { events } = seg.processFrame(loud, 0.42, { isPlaying: true, echoCooldownUntilMs: 0, nowMs: 128 + i * 32 });
      emittedDuringPlayback.push(...events);
    }
    assert.equal(emittedDuringPlayback.length, 0);
    assert.equal(seg.isSpeaking, true);
  });

  it('M-6: createFluidVadEngine frees WASM instance if disposed while init() is in flight', async () => {
    let releaseCreate: (() => void) | null = null;
    let freedCount = 0;
    const engine = createFluidVadEngine({
      threshold: 0.5,
      createVadImpl: async () => {
        await new Promise<void>((resolve) => {
          releaseCreate = resolve;
        });
        return {
          push: () => [],
          reset() {},
          free() {
            freedCount += 1;
          },
          lastProbability: 0,
        };
      },
    });

    const initP = engine.init();
    await new Promise((resolve) => setTimeout(resolve, 5));
    await engine.dispose();
    releaseCreate!();
    await initP;

    assert.equal(freedCount, 1);
  });

  it('M-7 & M-8: DashScope/Token Plan chatBaseUrl are isolated and doctor probes DashScope connectivity & skips capture probe when active', async () => {
    // M-7: setting qwenTokenPlanChatBaseUrl must NOT affect dashscope summarizer, and deprecated qwenChatBaseUrl is ignored
    const normLegacy = normalizeSettings({
      endpoints: { qwenChatBaseUrl: 'https://legacy.example.com/v1' },
    });
    assert.ok(normLegacy.diagnostics.some((d) => d.includes('Deprecated endpoints.qwenChatBaseUrl')));

    const urlsSeen: { url: string; auth: string }[] = [];
    const mixedSettings: VoiceSettings = {
      ...DEFAULT_SETTINGS,
      asr: { ...DEFAULT_SETTINGS.asr, provider: 'dashscope' },
      summarizer: { ...DEFAULT_SETTINGS.summarizer, provider: 'dashscope' },
      tts: { ...DEFAULT_SETTINGS.tts, provider: 'qwen-token-plan' },
      endpoints: {
        ...DEFAULT_SETTINGS.endpoints,
        qwenTokenPlanChatBaseUrl: 'https://tp-chat.example.com/v1',
      },
    };
    const bundle = buildProviders({
      settings: mixedSettings,
      env: {
        DASHSCOPE_API_KEY: 'sk-dash-key-123456',
        QWEN_TOKEN_PLAN_API_KEY: 'sk-sp-tp-key-123456',
      },
      fetchImpl: async (url, init) => {
        const headers = init?.headers as Record<string, string>;
        urlsSeen.push({ url: String(url), auth: headers.Authorization ?? '' });
        return new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }] }), { status: 200 });
      },
    });
    await bundle.summarizer.summarize({ text: 'summary input' });
    assert.equal(urlsSeen[0]?.url, 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions');
    assert.equal(urlsSeen[0]?.auth, 'Bearer sk-dash-key-123456');

    // M-8: doctor runs DashScope connectivity probe (fails on 401, passes on 200) and respects probeCapture=false
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-m8-'));
    try {
      const settingsPath = join(dir, 'settings.json');
      await writeFile(settingsPath, JSON.stringify({ asr: { provider: 'dashscope' } }), 'utf8');
      const media = createFakeMedia();

      const badReport = await runVoiceDoctor({
        settingsPath,
        media,
        env: { DASHSCOPE_API_KEY: 'sk-invalid-key-123456' },
        probeCapture: false,
        fetchImpl: async () => new Response('unauthorized', { status: 401 }),
      });
      assert.equal(badReport.ok, false);
      assert.ok(badReport.lines.some((l) => l.includes('skipped (active voice capture running)')));
      assert.ok(badReport.lines.some((l) => l.includes('dashscope connectivity check failed')));

      const goodReport = await runVoiceDoctor({
        settingsPath,
        media,
        env: { DASHSCOPE_API_KEY: 'sk-valid-key-123456' },
        probeCapture: false,
        fetchImpl: async () => new Response(JSON.stringify({ data: [{ id: 'qwen-flash' }] }), { status: 200 }),
      });
      assert.equal(goodReport.ok, true);
      assert.ok(goodReport.lines.some((l) => l.includes('dashscope connectivity: ok')));
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('L-1, L-2, L-5, L-6: start() waits for stopping, aborted playStream does not clobber newer speech, stale TTS stream is aborted/closed, muted manual refuses record', async () => {
    // L-1: start() during stop() waits and ends active
    let releaseStop: (() => void) | null = null;
    const baseMedia = createFakeMedia();
    const slowStopMedia = {
      ...baseMedia,
      async stopCapture() {
        await new Promise<void>((resolve) => {
          releaseStop = resolve;
        });
        return baseMedia.stopCapture();
      },
    };
    const l1Ctrl = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media: slowStopMedia,
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify() {} },
    });
    await l1Ctrl.start('manual');
    const stopP = l1Ctrl.stop();
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(l1Ctrl.state.lifecycle, 'stopping');
    const startP = l1Ctrl.start('manual');
    releaseStop!();
    await Promise.all([stopP, startP]);
    assert.equal(l1Ctrl.state.lifecycle, 'active');

    // L-6: muted manual recording is refused with notification
    const l6Notes: string[] = [];
    const l6Media = createFakeMedia();
    const l6Ctrl = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media: l6Media,
      asr: { id: 'dashscope', async transcribe() { return { text: '' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify(m) { l6Notes.push(m); } },
    });
    await l6Ctrl.start('manual');
    await l6Ctrl.toggleMute();
    assert.equal(l6Ctrl.state.capture, 'muted');
    await l6Ctrl.toggleTalk();
    assert.equal(l6Ctrl.state.capture, 'muted');
    assert.equal(l6Media.captureActive, false);
    assert.ok(l6Notes.some((m) => m.includes('muted')));
    await l6Ctrl.stop();

    // L-2: second speech pipeline aborting in-flight playStream does not get clobbered to idle
    let playCalls = 0;
    let releaseFirstPlay: () => void = () => {};
    let releaseSecondSum: () => void = () => {};
    const l2Media = {
      ...createFakeMedia(),
      async playStream(_stream: { readonly chunks: AsyncIterable<Uint8Array> }, signal?: AbortSignal) {
        playCalls += 1;
        if (playCalls > 1) return;
        await new Promise<void>((resolve) => {
          releaseFirstPlay = resolve;
          signal?.addEventListener('abort', () => setTimeout(resolve, 10), { once: true });
        });
      },
    };
    let ttsCount = 0;
    const l2Ctrl = new VoiceController({
      settings: { ...DEFAULT_SETTINGS, summarizer: { ...DEFAULT_SETTINGS.summarizer, bypassMaxChars: 0 } },
      media: l2Media,
      asr: { id: 'dashscope', async transcribe() { return { text: 'go' }; } },
      summarizer: {
        id: 'dashscope',
        async summarize() {
          if (ttsCount === 0) return 'first';
          await new Promise<void>((resolve) => {
            releaseSecondSum = resolve;
          });
          return 'second';
        },
      },
      tts: {
        id: 'dashscope',
        async synthesize() {
          ttsCount += 1;
          return { format: 'mp3', chunks: (async function* () { yield new Uint8Array([1]); })() };
        },
      },
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify() {} },
    });
    await l2Ctrl.toggleTalk();
    for (let i = 0; i < 10; i += 1) l2Media.emitFrame(makeFrame(9000));
    await l2Ctrl.toggleTalk();
    await l2Ctrl.waitForIdleForTest();

    const settle1 = l2Ctrl.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'first reply' }] }],
      false,
    );
    await new Promise((resolve) => setTimeout(resolve, 15));
    assert.equal(l2Ctrl.state.speech, 'playing');

    // Second settle aborts first playStream and enters summarizing; first playStream resolves 10ms later
    const settle2 = l2Ctrl.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: 'second reply' }] }],
      false,
    );
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.equal(l2Ctrl.state.speech, 'summarizing');
    releaseSecondSum();
    releaseFirstPlay();
    await Promise.all([settle1, settle2]);
    await l2Ctrl.stop();

    // L-5: stale TTS response after inputGeneration change (without prior abort) aborts signal and closes chunks iterator
    let synthSignal: AbortSignal | undefined;
    let releaseSynth: () => void = () => {};
    let iterReturned = false;
    let l5FrameIdx = 0;
    const l5Media = createFakeMedia();
    const l5Vad = createFakeVadEngine(() => {
      const phase = l5FrameIdx++ % 9;
      return phase < 4 ? 0.9 : 0.05;
    });
    const l5Ctrl = new VoiceController({
      settings: {
        ...DEFAULT_SETTINGS,
        inputMode: 'vad',
        dispatchMode: { manual: 'direct', vad: 'direct' },
        vad: {
          ...DEFAULT_SETTINGS.vad,
          duplex: 'full',
          minSpeechMs: 64,
          silenceDurationMs: 96,
          prefixPaddingMs: 0,
          echoCooldownMs: 0,
          coalesceWindowMs: 0,
        },
      },
      media: l5Media,
      createVadEngine: () => l5Vad,
      asr: { id: 'dashscope', async transcribe() { return { text: 'hi' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize(req) {
          synthSignal = req.signal;
          await new Promise<void>((resolve) => {
            releaseSynth = resolve;
          });
          return {
            format: 'mp3',
            chunks: {
              [Symbol.asyncIterator]() {
                return {
                  async next() { return { done: true, value: undefined }; },
                  async return() {
                    iterReturned = true;
                    return { done: true, value: undefined };
                  },
                };
              },
            },
          };
        },
      },
      host: { sendVoiceMessage() {}, fillEditor() {}, onStateChange() {}, notify() {} },
    });
    await l5Ctrl.start('vad');
    const emitVadUtterance = async () => {
      for (let i = 0; i < 4; i += 1) l5Media.emitFrame(makeFrame(9000));
      for (let i = 0; i < 5; i += 1) l5Media.emitFrame(makeFrame(0));
      await new Promise((resolve) => setTimeout(resolve, 25));
    };
    await emitVadUtterance();

    const p = l5Ctrl.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '短回复' }] }],
      false,
    );
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(synthSignal?.aborted, false);
    // Second VAD direct utterance dispatches noteVoiceDispatch (bumps inputGeneration WITHOUT aborting synthSignal!)
    await emitVadUtterance();
    assert.equal(synthSignal?.aborted, false);
    releaseSynth();
    await p;
    assert.equal(synthSignal?.aborted, true);
    assert.equal(iterReturned, true);
    await l5Ctrl.stop();
  });

  it('L-7 & L-8: wraps body-read timeout errors as ProviderError, classifies 413/408/5xx/429 retry hint, and retries ASR 5xx once', async () => {
    // L-7: res.text() throwing TimeoutError is wrapped in ProviderError('timeout')
    const timeoutBodyResponse = (): Response =>
      ({
        ok: true,
        status: 200,
        headers: new Headers(),
        async text() {
          throw new DOMException('body timed out', 'TimeoutError');
        },
      }) as unknown as Response;

    const dashAsr = createDashScopeAsrProvider({
      id: 'dashscope',
      apiKey: 'sk-test-key',
      baseUrl: 'https://dashscope.aliyuncs.com',
      asrModel: 'qwen-audio-3.0-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'qwen-flash',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      ttsModel: 'qwen-audio-3.0-tts-plus',
      ttsStreaming: false,
      ttsTimeoutMs: 5000,
      fetchImpl: async () => timeoutBodyResponse(),
    });
    await assert.rejects(
      () => dashAsr.transcribe({ wav: new Uint8Array(64), durationMs: 500 }),
      (err: unknown) => err instanceof ProviderError && err.code === 'timeout',
    );

    const orAsr = createOpenRouterAsrProvider({
      apiKey: 'sk-or-test',
      baseUrl: 'https://openrouter.ai/api/v1',
      asrModel: 'qwen/qwen-audio-3.1-asr-flash',
      asrTimeoutMs: 5000,
      summarizerModel: 'google/gemini-2.5-flash-lite',
      summarizerTimeoutMs: 5000,
      summarizerMaxTokens: 200,
      disableReasoning: true,
      dataCollection: 'deny',
      zdr: false,
      ttsModel: 'qwen/qwen-audio-3.1-tts-flash',
      ttsTimeoutMs: 5000,
      fetchImpl: async () => timeoutBodyResponse(),
    });
    await assert.rejects(
      () => orAsr.transcribe({ wav: new Uint8Array(64), durationMs: 500 }),
      (err: unknown) => err instanceof ProviderError && err.code === 'timeout',
    );

    const localAsr = createLocalHttpAsrProvider({
      baseUrl: 'http://127.0.0.1:8787/v1',
      model: 'sense-voice-small',
      timeoutMs: 5000,
      fetchImpl: async () => timeoutBodyResponse(),
    });
    await assert.rejects(
      () => localAsr.transcribe({ wav: new Uint8Array(64), durationMs: 500 }),
      (err: unknown) => err instanceof ProviderError && err.code === 'timeout',
    );

    // L-8: classifyHttpError codes & retry-after message hint
    assert.equal(classifyHttpError('local-http', 413, 'too big').code, 'payload_too_large');
    assert.equal(classifyHttpError('dashscope', 408, 'timeout').code, 'timeout');
    assert.equal(classifyHttpError('dashscope', 504, 'gateway timeout').code, 'timeout');
    assert.equal(classifyHttpError('dashscope', 502, 'bad gateway').code, 'server_error');
    const err429 = classifyHttpError('dashscope', 429, 'quota', '12');
    assert.equal(err429.code, 'rate_limited');
    assert.ok(err429.message.includes('12s'));

    // L-8: VoiceController retries transient ASR 502 once and succeeds
    const retryMedia = createFakeMedia();
    let attempts = 0;
    const sent: string[] = [];
    const retryCtrl = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media: retryMedia,
      asr: {
        id: 'dashscope',
        async transcribe() {
          attempts += 1;
          if (attempts === 1) {
            throw classifyHttpError('dashscope', 502, 'temporary bad gateway');
          }
          return { text: '重试成功' };
        },
      },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
      host: { sendVoiceMessage(t) { sent.push(t); }, fillEditor() {}, onStateChange() {}, notify() {} },
    });
    await retryCtrl.toggleTalk();
    for (let i = 0; i < 10; i += 1) retryMedia.emitFrame(makeFrame(9000));
    await retryCtrl.toggleTalk();
    await retryCtrl.waitForIdleForTest();
    assert.equal(attempts, 2);
    assert.deepEqual(sent, ['重试成功']);
    await retryCtrl.stop();
  });

  it('L-11: pi summarizer dynamically reads updated ctx.model after switching models mid-session', async () => {
    const host = makeMockPiHost();
    const media = createFakeMedia();
    const usedModels: string[] = [];
    let activeModel = { id: 'model-v1', reasoning: false };
    (host.ctx as unknown as { model: unknown; modelRegistry: unknown }).model = activeModel;
    (host.ctx as unknown as { modelRegistry: unknown }).modelRegistry = {
      async complete(model: { id: string }) {
        usedModels.push(model.id);
        return { content: [{ type: 'text', text: `summary by ${model.id}` }] };
      },
    };

    piVoiceBridgeExtension(host.pi, {
      settings: {
        ...DEFAULT_SETTINGS,
        summarizer: { ...DEFAULT_SETTINGS.summarizer, provider: 'pi', bypassMaxChars: 0 },
      },
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '总结一下' }; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () { yield new Uint8Array([1]); })() }; } },
      env: { DASHSCOPE_API_KEY: 'sk-test-key-123456' },
    });

    const shortcut = host.shortcuts.get('alt+m')!;
    await shortcut(host.ctx);
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeFrame(9000));
    await shortcut(host.ctx);
    await new Promise((resolve) => setTimeout(resolve, 25));

    // Switch active model in Pi BEFORE agent_settled fires!
    activeModel = { id: 'model-v2', reasoning: false };
    (host.ctx as unknown as { model: unknown }).model = activeModel;

    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '详细回复内容超过直通阈值。' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    await new Promise((resolve) => setTimeout(resolve, 40));

    assert.deepEqual(usedModels, ['model-v2']);
    await host.emit('session_shutdown', { type: 'session_shutdown' });
  });

  it('L-12 & L-14: saveSettings preserves broken/dangling symlinks and resets credentialed command arrays to null instead of shifting args', async () => {
    // L-12: dangling symlink target does not exist yet
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-l12-'));
    try {
      const targetPath = join(dir, 'dotfiles', 'nested', 'settings.json');
      const linkPath = join(dir, 'settings.json');
      await symlink(targetPath, linkPath);

      await saveSettings({ ...DEFAULT_SETTINGS, inputMode: 'vad' }, linkPath);

      const linkStat = await lstat(linkPath);
      assert.equal(linkStat.isSymbolicLink(), true, 'Dangling symlink must be preserved, not replaced');
      const saved = JSON.parse(await readFile(targetPath, 'utf8')) as Record<string, unknown>;
      assert.equal(saved.inputMode, 'vad');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }

    // L-14: command array containing embedded URL credentials is reset to null, NOT argument-shifted
    const rawWithCreds = {
      audio: {
        captureCommand: ['ffmpeg', '-i', 'rtsp://user:pass@10.0.0.5/stream', '-f', 's16le', 'pipe:1'],
      },
    };
    const norm = normalizeSettings(rawWithCreds);
    assert.equal(norm.settings.audio.captureCommand, null);
    assert.ok(norm.diagnostics.some((d) => d.includes('Reset audio.captureCommand')));

    const dir2 = await mkdtemp(join(tmpdir(), 'pi-voice-l14-'));
    try {
      const p = join(dir2, 'settings.json');
      await saveSettings(
        {
          ...DEFAULT_SETTINGS,
          audio: {
            ...DEFAULT_SETTINGS.audio,
            captureCommand: ['ffmpeg', '-i', 'rtsp://user:pass@10.0.0.5/stream', '-f', 's16le', 'pipe:1'],
          },
        },
        p,
        { stripSecrets: true },
      );
      const reloaded = await loadSettings(p);
      assert.equal(reloaded.settings.audio.captureCommand, null);
    } finally {
      await rm(dir2, { recursive: true, force: true });
    }
  });
});
