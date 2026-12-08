import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it } from 'node:test';
import type { ExtensionAPI, ExtensionContext, ExtensionUIContext } from '@earendil-works/pi-coding-agent';
import piVoiceBridgeExtension, { isEscapeInput } from '../extensions/voice.ts';
import { CAPTURE_FRAME_BYTES } from '../src/audio/chunker.ts';
import { createFakeMedia, createFfmpegMedia } from '../src/audio/media.ts';
import { UtteranceSegmenter } from '../src/audio/segmenter.ts';
import { createFakeVadEngine } from '../src/audio/vad.ts';
import { sanitizeEnvForSubprocess } from '../src/config/env-file.ts';
import {
  DEFAULT_SETTINGS,
  loadSettings,
  normalizeSettings,
  readShortcutSync,
  validateShortcut,
  type VoiceSettings,
} from '../src/config/settings.ts';
import { VoiceController } from '../src/core/controller.ts';
import { deriveStatusBadge } from '../src/core/state.ts';
import { canBypassSummary, redactSecrets } from '../src/core/text.ts';
import {
  createDashScopeSummarizerProvider,
  createDashScopeTtsProvider,
} from '../src/providers/dashscope.ts';
import {
  createOpenRouterAsrProvider,
  createOpenRouterSummarizerProvider,
  createOpenRouterTtsProvider,
  fetchOpenRouterAudioCatalog,
} from '../src/providers/openrouter.ts';
import {
  ProviderError,
  isPrivateOrLoopbackIp,
  responseToAsyncChunks,
  secureDownloadAudioStream,
  type AsrProvider,
  type FetchLike,
  type SummarizerProvider,
  type TtsProvider,
} from '../src/providers/types.ts';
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
