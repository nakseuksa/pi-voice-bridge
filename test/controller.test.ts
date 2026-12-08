import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CAPTURE_FRAME_BYTES } from '../src/audio/chunker.ts';
import { createFakeMedia } from '../src/audio/media.ts';
import { createFakeVadEngine } from '../src/audio/vad.ts';
import { DEFAULT_SETTINGS, type VoiceSettings } from '../src/config/settings.ts';
import { VoiceController } from '../src/core/controller.ts';
import type { AsrProvider, SummarizerProvider, TtsProvider } from '../src/providers/types.ts';

function makeLoudFrame(value = 9000): Uint8Array {
  const buf = new Uint8Array(CAPTURE_FRAME_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < CAPTURE_FRAME_BYTES / 2; i += 1) {
    view.setInt16(i * 2, value, true);
  }
  return buf;
}

function makeSilentFrame(): Uint8Array {
  return new Uint8Array(CAPTURE_FRAME_BYTES);
}

describe('VoiceController end-to-end manual, VAD, ordering, fast-path, and fallback tests', () => {
  it('completes manual toggle -> ASR -> sendVoiceMessage -> fast-path TTS playback without calling summarizer', async () => {
    const media = createFakeMedia();
    const sent: string[] = [];
    let summaryCalls = 0;
    const ttsTexts: string[] = [];

    const asr: AsrProvider = {
      id: 'dashscope',
      async transcribe() {
        return { text: '检查一下 git 状态' };
      },
    };
    const summarizer: SummarizerProvider = {
      id: 'dashscope',
      async summarize() {
        summaryCalls += 1;
        return 'summary';
      },
    };
    const tts: TtsProvider = {
      id: 'dashscope',
      async synthesize(req) {
        ttsTexts.push(req.text);
        return {
          format: 'mp3',
          chunks: (async function* () {
            yield new Uint8Array([0x49, 0x44, 0x33]);
          })(),
        };
      },
    };

    const controller = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media,
      asr,
      summarizer,
      tts,
      host: {
        sendVoiceMessage(text) {
          sent.push(text);
        },
        fillEditor() {},
        onStateChange() {},
        notify() {},
      },
    });

    await controller.toggleTalk(); // starts session + manual recording
    assert.equal(controller.state.capture, 'recording');
    // Emit 10 loud frames (~320ms >= 250ms minRecordingMs)
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeLoudFrame());
    await controller.toggleTalk(); // stop + transcribe
    await controller.waitForIdleForTest();

    assert.deepEqual(sent, ['检查一下 git 状态']);

    // Short plain reply -> should bypass summarizer directly to TTS!
    await controller.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '工作区干净，没有未提交修改。' }] }],
      false,
    );

    assert.equal(summaryCalls, 0);
    assert.deepEqual(ttsTexts, ['工作区干净，没有未提交修改。']);
    assert.equal(media.playedStreams.length, 1);
    await controller.stop();
  });

  it('falls back to 80-char cleaned Markdown when summarizer throws/times out', async () => {
    const media = createFakeMedia();
    const ttsTexts: string[] = [];

    const controller = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '重构代码' }; } },
      summarizer: {
        id: 'dashscope',
        async summarize() {
          throw new Error('summarizer timeout');
        },
      },
      tts: {
        id: 'dashscope',
        async synthesize(req) {
          ttsTexts.push(req.text);
          return {
            format: 'mp3',
            chunks: (async function* () {
              yield new Uint8Array([1, 2, 3]);
            })(),
          };
        },
      },
      host: {
        sendVoiceMessage() {},
        fillEditor() {},
        onStateChange() {},
        notify() {},
      },
    });

    await controller.toggleTalk();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeLoudFrame());
    await controller.toggleTalk();
    await controller.waitForIdleForTest();

    await controller.onAgentSettled(
      [
        {
          role: 'assistant',
          stopReason: 'stop',
          content: [
            {
              type: 'text',
              text: '已完成模块拆分并修复了并发 bug。以下是完整代码：\n```ts\nexport const x = 1;\n```',
            },
          ],
        },
      ],
      false,
    );

    assert.equal(ttsTexts.length, 1);
    assert.ok(ttsTexts[0]!.length <= 80);
    assert.ok(ttsTexts[0]!.includes('已完成模块拆分'));
    assert.ok(!ttsTexts[0]!.includes('```'));
    await controller.stop();
  });

  it('preserves utteranceSeq ordering under out-of-order ASR responses and merges within coalesceWindowMs', async () => {
    const media = createFakeMedia();
    const editorTexts: string[] = [];
    let callCount = 0;

    // 1st ASR call resolves SLOWER (60ms) than 2nd ASR call (10ms) -> must still emit "第一句 第二句"!
    const asr: AsrProvider = {
      id: 'dashscope',
      async transcribe() {
        const myIndex = ++callCount;
        await new Promise((resolve) => setTimeout(resolve, myIndex === 1 ? 60 : 10));
        return { text: myIndex === 1 ? '第一句' : '第二句' };
      },
    };

    const settings: VoiceSettings = {
      ...DEFAULT_SETTINGS,
      inputMode: 'vad',
      vad: {
        ...DEFAULT_SETTINGS.vad,
        silenceDurationMs: 96, // 3 frames
        prefixPaddingMs: 0,
        minSpeechMs: 64, // 2 frames
        coalesceWindowMs: 120,
      },
    };

    // Frame probability script:
    // Utterance 1: 3 loud frames + 3 silent frames
    // Utterance 2: 3 loud frames + 3 silent frames
    const probs = [0.9, 0.9, 0.9, 0.05, 0.05, 0.05, 0.9, 0.9, 0.9, 0.05, 0.05, 0.05];
    const fakeVad = createFakeVadEngine((_f, idx) => probs[idx] ?? 0.05);

    const controller = new VoiceController({
      settings,
      media,
      asr,
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize() {
          return { format: 'mp3', chunks: (async function* () {})() };
        },
      },
      createVadEngine: () => fakeVad,
      host: {
        sendVoiceMessage() {},
        fillEditor(text) {
          editorTexts.push(text);
        },
        onStateChange() {},
        notify() {},
      },
    });

    await controller.start('vad');
    for (let i = 0; i < probs.length; i += 1) {
      media.emitFrame(probs[i]! > 0.5 ? makeLoudFrame() : makeSilentFrame());
    }

    await new Promise((resolve) => setTimeout(resolve, 260));
    await controller.waitForIdleForTest();

    // VAD default dispatchMode is 'confirm' -> fillEditor receives coalesced strictly ordered text
    assert.deepEqual(editorTexts, ['第一句 第二句']);
    await controller.stop();
    assert.equal(fakeVad.disposed, true);
  });

  it('enforces INV-1 & INV-3: non-voice typing and starting manual recording suppress playback', async () => {
    const media = createFakeMedia({ playDelayMs: 40 });
    const ttsCalls: string[] = [];

    const controller = new VoiceController({
      settings: DEFAULT_SETTINGS,
      media,
      asr: { id: 'dashscope', async transcribe() { return { text: '你好' }; } },
      summarizer: { id: 'none', async summarize(r) { return r.text; } },
      tts: {
        id: 'dashscope',
        async synthesize(r) {
          ttsCalls.push(r.text);
          return { format: 'mp3', chunks: (async function* () { yield new Uint8Array([1]); })() };
        },
      },
      host: {
        sendVoiceMessage() {},
        fillEditor() {},
        onStateChange() {},
        notify() {},
      },
    });

    await controller.toggleTalk();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeLoudFrame());
    await controller.toggleTalk();
    await controller.waitForIdleForTest();

    // User types manually -> suppresses speaker (INV-1)
    controller.onNonVoiceInput();
    await controller.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '不应该被播报' }] }],
      false,
    );
    assert.equal(ttsCalls.length, 0);

    // Next voice turn, but user starts recording again right before settlement -> INV-3 blocks playback
    await controller.toggleTalk();
    for (let i = 0; i < 10; i += 1) media.emitFrame(makeLoudFrame());
    await controller.toggleTalk();
    await controller.waitForIdleForTest();

    await controller.startManualRecording();
    await controller.onAgentSettled(
      [{ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text: '录音中也不该播报' }] }],
      false,
    );
    assert.equal(ttsCalls.length, 0);
    await controller.cancelRecording();
    await controller.stop();
  });
});
