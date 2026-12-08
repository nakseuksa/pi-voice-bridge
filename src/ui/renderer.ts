import type { EntryRenderer } from '@earendil-works/pi-coding-agent';
import type { InputMode } from '../config/settings.ts';

export const UTTERANCE_ENTRY_TYPE = 'pi-voice-bridge.utterance';

export interface UtteranceEntryData {
  readonly mode: InputMode;
  readonly durationMs: number;
  readonly preview: string;
}

interface TuiModule {
  readonly Text: new (text: string, padX?: number, padY?: number) => {
    render(width: number): string[];
    invalidate(): void;
  };
  readonly truncateToWidth?: (text: string, width: number) => string;
}

let cachedTuiModule: TuiModule | null | undefined;

async function loadTuiModule(): Promise<TuiModule | null> {
  if (cachedTuiModule !== undefined) return cachedTuiModule;
  for (const specifier of ['@earendil-works/pi-tui', '@mariozechner/pi-tui'] as const) {
    try {
      const mod = (await import(specifier)) as Partial<TuiModule>;
      if (typeof mod.Text === 'function') {
        cachedTuiModule = mod as TuiModule;
        return cachedTuiModule;
      }
    } catch {
      // Try fallback package name
    }
  }
  cachedTuiModule = null;
  return null;
}

/**
 * Registers the compact voice utterance metadata entry renderer if both Pi's
 * `registerEntryRenderer` and a compatible pi-tui package are available.
 */
export async function tryRegisterUtteranceRenderer(
  registerEntryRenderer:
    | ((customType: string, renderer: EntryRenderer<UtteranceEntryData>) => void)
    | undefined,
): Promise<boolean> {
  if (typeof registerEntryRenderer !== 'function') return false;
  const tui = await loadTuiModule();
  if (!tui) return false;

  registerEntryRenderer(UTTERANCE_ENTRY_TYPE, (entry, options, theme) => {
    const raw = entry.data;
    const mode = raw?.mode ?? 'manual';
    const seconds = ((raw?.durationMs ?? 0) / 1000).toFixed(1);
    const preview = (raw?.preview ?? '').replace(/\s+/g, ' ').trim();
    const header = `🎙 ${theme.fg('dim', `[${mode} · ${seconds}s]`)} ${theme.fg('text', preview)}`;
    const body = options.expanded && preview ? `${header}\n${theme.fg('muted', preview)}` : header;
    const textComponent = new tui.Text(body, 0, 0);

    return {
      render(width: number): string[] {
        const line = tui.truncateToWidth ? tui.truncateToWidth(header, width) : header;
        return options.expanded ? textComponent.render(width) : [line];
      },
      invalidate() {
        textComponent.invalidate();
      },
    };
  });

  return true;
}
