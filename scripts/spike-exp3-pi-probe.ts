/**
 * EXP-3 + EXP-5: Temporary Pi CLI extension probe.
 *
 * Mount in your local Pi CLI with:
 *   pi -e /home/wanghaichen/codebase/pi-voice-bridge/scripts/spike-exp3-pi-probe.ts
 *
 * Then inside Pi TUI:
 *  1) Run `/voice-probe` to test `sendUserMessage`, `getEditorText`, `setEditorText`,
 *     `registerEntryRenderer`, and `modelRegistry.complete`.
 *  2) Press `Ctrl+Alt+V` to test EXP-5 shortcut capture.
 *  3) Inspect `/tmp/pi-voice-exp3-log.jsonl` after one voice-triggered turn.
 */
import { appendFileSync } from 'node:fs';
import type { ExtensionAPI, ExtensionContext } from '@earendil-works/pi-coding-agent';

const LOG_PATH = process.env.SPIKE_PI_LOG_PATH || '/tmp/pi-voice-exp3-log.jsonl';

function log(event: string, data: unknown): void {
  appendFileSync(
    LOG_PATH,
    `${JSON.stringify({ ts: new Date().toISOString(), event, data })}\n`,
    'utf8',
  );
}

export default function piProbeExtension(pi: ExtensionAPI): void {
  log('factory_loaded', {
    hasSendUserMessage: typeof pi.sendUserMessage === 'function',
    hasRegisterEntryRenderer: typeof pi.registerEntryRenderer === 'function',
    hasRegisterShortcut: typeof pi.registerShortcut === 'function',
  });

  pi.on('input', (event) => {
    log('input', {
      source: event.source,
      streamingBehavior: event.streamingBehavior,
      textPreview: event.text.slice(0, 80),
    });
  });

  pi.on('agent_start', () => {
    log('agent_start', {});
  });

  pi.on('agent_end', (event) => {
    log('agent_end', {
      messageCount: event.messages.length,
      lastMessageSummary: event.messages.slice(-1).map((m) => ({
        role: (m as { role?: string }).role,
        stopReason: (m as { stopReason?: string }).stopReason,
        contentBlocks: Array.isArray((m as { content?: unknown }).content)
          ? ((m as { content: { type?: string }[] }).content).map((b) => b.type)
          : typeof (m as { content?: unknown }).content,
      })),
    });
  });

  pi.on('agent_settled', (event) => {
    log('agent_settled', { aborted: event.aborted });
  });

  pi.on('session_shutdown', (event) => {
    log('session_shutdown', { reason: event.reason });
  });

  pi.registerShortcut('ctrl+alt+v', {
    description: 'EXP-5 probe shortcut (Ctrl+Alt+V)',
    handler: (ctx: ExtensionContext) => {
      log('shortcut_triggered', { shortcut: 'ctrl+alt+v', mode: ctx.mode, isIdle: ctx.isIdle() });
      ctx.ui.notify('EXP-5: Ctrl+Alt+V captured!', 'info');
    },
  });

  pi.registerCommand('voice-probe', {
    description: 'Run EXP-3 host API checks',
    handler: async (args, ctx) => {
      const capabilities = {
        mode: ctx.mode,
        hasUI: ctx.hasUI,
        hasGetEditorText: typeof ctx.ui.getEditorText === 'function',
        hasSetEditorText: typeof ctx.ui.setEditorText === 'function',
        hasOnTerminalInput: typeof ctx.ui.onTerminalInput === 'function',
        hasModelRegistryComplete: typeof ctx.modelRegistry?.complete === 'function',
        currentModelId: ctx.model?.id ?? null,
      };
      log('capabilities', capabilities);

      if (args.trim() === 'editor') {
        const before = ctx.ui.getEditorText();
        ctx.ui.setEditorText(before ? `${before}\n[voice-probe]` : '[voice-probe]');
        log('editor_test', { before, after: ctx.ui.getEditorText() });
        ctx.ui.notify('EXP-3 editor test logged.', 'info');
        return;
      }

      if (args.trim() === 'send') {
        const busy = !ctx.isIdle() || ctx.hasPendingMessages();
        pi.sendUserMessage('请只回复「收到语音探针」六个字。', busy ? { deliverAs: 'followUp' } : undefined);
        ctx.ui.notify('EXP-3 sendUserMessage dispatched.', 'info');
        return;
      }

      ctx.ui.notify(`EXP-3 logged to ${LOG_PATH}. Subcommands: editor | send`, 'info');
    },
  });
}
