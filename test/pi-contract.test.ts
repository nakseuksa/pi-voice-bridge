import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import type { ExtensionAPI, ExtensionContext } from '@earendil-works/pi-coding-agent';
import piVoiceBridgeExtension from '../extensions/voice.ts';
import { CAPTURE_FRAME_BYTES } from '../src/audio/chunker.ts';
import { createFakeMedia } from '../src/audio/media.ts';
import { DEFAULT_SETTINGS } from '../src/config/settings.ts';

function makeLoudFrame(value = 9000): Uint8Array {
  const buf = new Uint8Array(CAPTURE_FRAME_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < CAPTURE_FRAME_BYTES / 2; i += 1) {
    view.setInt16(i * 2, value, true);
  }
  return buf;
}

function createMockPiHost(mode: 'tui' | 'print' = 'tui') {
  const handlers = new Map<string, ((event: unknown, ctx: ExtensionContext) => unknown)[]>();
  const commands = new Map<string, { handler: (args: string, ctx: ExtensionContext) => Promise<void> }>();
  const shortcuts = new Map<string, (ctx: ExtensionContext) => Promise<void> | void>();
  const sentUserMessages: { text: string; options?: unknown }[] = [];
  const entries: { customType: string; data: unknown }[] = [];
  const notifications: { message: string; level?: string }[] = [];
  const statuses: (string | undefined)[] = [];
  let terminalInputHandler: ((data: string) => { consume?: boolean } | undefined) | null = null;
  let editorText = '';
  let idle = true;

  const ctx = {
    mode,
    hasUI: mode === 'tui',
    cwd: '/tmp',
    isIdle: () => idle,
    hasPendingMessages: () => false,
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
      // Mirror real Pi EXP-3 behavior: sendUserMessage fires `input` with source === 'extension'
      for (const h of handlers.get('input') ?? []) {
        h({ type: 'input', text: content, source: 'extension' }, ctx);
      }
    },
    appendEntry(customType: string, data: unknown) {
      entries.push({ customType, data });
    },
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
    entries,
    notifications,
    statuses,
    emit,
    setIdle(value: boolean) {
      idle = value;
    },
    get editorText() {
      return editorText;
    },
    sendTerminalKey(data: string) {
      return terminalInputHandler?.(data);
    },
  };
}

describe('Pi Extension contract tests (grounded in EXP-3 & EXP-5)', () => {
  it('silently disables in non-TUI mode without starting media', async () => {
    const host = createMockPiHost('print');
    const media = createFakeMedia();
    piVoiceBridgeExtension(host.pi, {
      settings: DEFAULT_SETTINGS,
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: 'hi' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: { id: 'dashscope', async synthesize() { return { format: 'mp3', chunks: (async function* () {})() }; } },
    });

    await host.commands.get('voice')!.handler('talk', host.ctx);
    assert.equal(media.captureActive, false);
    assert.ok(host.notifications.some((n) => n.message.includes('TUI')));
  });

  it('handles sendUserMessage (source=extension), busy followUp, multi-agent_end, aborted settle, Esc cancel, and session_shutdown listener cleanup', async () => {
    const exitListenersBefore = process.listenerCount('exit');
    const host = createMockPiHost('tui');
    const media = createFakeMedia();
    const spoken: string[] = [];

    piVoiceBridgeExtension(host.pi, {
      settings: DEFAULT_SETTINGS,
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '修复这个测试' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize(r) {
          spoken.push(r.text);
          return { format: 'mp3', chunks: (async function* () { yield new Uint8Array([1, 2]); })() };
        },
      },
    });

    // Trigger recording via registered Alt+M default shortcut
    const shortcut = host.shortcuts.get('alt+m');
    assert.ok(shortcut);
    await shortcut(host.ctx);
    assert.equal(media.captureActive, true);

    // Pressing Esc while recording consumes the key and cancels recording
    const consumed = host.sendTerminalKey('\x1b');
    assert.deepEqual(consumed, { consume: true });
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(media.captureActive, false);
    assert.equal(host.sentUserMessages.length, 0);

    // Pressing Esc when NOT recording does NOT consume the key (Pi's own Esc works untouched)
    assert.equal(host.sendTerminalKey('\x1b'), undefined);

    // Now record a valid clip while Pi is busy -> delivered as followUp
    host.setIdle(false);
    await shortcut(host.ctx);
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeLoudFrame());
    await shortcut(host.ctx);
    await new Promise((resolve) => setTimeout(resolve, 30));

    assert.equal(host.sentUserMessages.length, 1);
    assert.deepEqual(host.sentUserMessages[0], { text: '修复这个测试', options: { deliverAs: 'followUp' } });
    assert.equal(host.entries.length, 1);

    // Multi-agent_end in one settled cycle; aborted settle must NOT speak
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '中间消息' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: true });
    assert.equal(spoken.length, 0);

    // Successful multi-agent_end settled cycle speaks ONLY the final assistant message
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'toolUse', content: [{ type: 'text', text: '正在执行工具' }] }],
    });
    await host.emit('agent_end', {
      type: 'agent_end',
      messages: [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '测试已修复并通过。' }] }],
    });
    await host.emit('agent_settled', { type: 'agent_settled', aborted: false });
    assert.deepEqual(spoken, ['测试已修复并通过。']);

    // session_shutdown tears down and removes process.on('exit') listener cleanly (no leak on reload)
    await host.emit('session_shutdown', { type: 'session_shutdown', reason: 'reload' });
    assert.equal(process.listenerCount('exit'), exitListenersBefore);
  });

  it('registers user-configured shortcut from settings.json at extension load time', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-shortcut-'));
    try {
      const settingsPath = join(dir, 'settings.json');
      await writeFile(settingsPath, JSON.stringify({ shortcut: 'f2' }), 'utf8');
      const host = createMockPiHost('tui');
      piVoiceBridgeExtension(host.pi, { settingsPath });
      assert.equal(host.shortcuts.has('f2'), true);
      assert.equal(host.shortcuts.has('alt+m'), false);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
