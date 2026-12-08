import type { ExtensionUIContext } from '@earendil-works/pi-coding-agent';
import type { VoiceState } from '../core/state.ts';

export type VoiceMenuAction =
  | 'start'
  | 'stop'
  | 'talk'
  | 'mode'
  | 'mute'
  | 'settings'
  | 'doctor';

export async function showVoiceMenu(
  ui: Pick<ExtensionUIContext, 'select'>,
  state: VoiceState,
  shortcutLabel: string,
): Promise<VoiceMenuAction | undefined> {
  const active = state.lifecycle === 'active';
  const entries: readonly { readonly label: string; readonly action: VoiceMenuAction }[] = active
    ? [
        ...(state.mode === 'manual'
          ? [
              {
                label:
                  state.capture === 'recording' || state.capture === 'starting'
                    ? `Stop recording & transcribe (${shortcutLabel})`
                    : `Start recording (${shortcutLabel})`,
                action: 'talk' as const,
              },
            ]
          : []),
        {
          label: `Switch input mode (current: ${state.mode} → ${state.mode === 'manual' ? 'vad' : 'manual'})`,
          action: 'mode',
        },
        {
          label: state.capture === 'muted' ? 'Unmute microphone' : 'Mute microphone',
          action: 'mute',
        },
        { label: 'Settings (providers, models, voice, VAD)', action: 'settings' },
        { label: 'Run diagnostics (/voice doctor)', action: 'doctor' },
        { label: 'Stop voice session', action: 'stop' },
      ]
    : [
        { label: `Start voice session (mode: ${state.mode})`, action: 'start' },
        { label: `Start recording now (${shortcutLabel})`, action: 'talk' },
        { label: 'Settings (providers, models, voice, VAD)', action: 'settings' },
        { label: 'Run diagnostics (/voice doctor)', action: 'doctor' },
      ];

  const choice = await ui.select(
    `Pi Voice Bridge (${active ? state.mode : 'inactive'})`,
    entries.map((e) => e.label),
  );
  if (!choice) return undefined;
  return entries.find((e) => e.label === choice)?.action;
}
