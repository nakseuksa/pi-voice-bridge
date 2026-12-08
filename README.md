# Pi Voice Bridge

Decoupled cloud voice extension for [Pi Coding Agent](https://github.com/badlogic/pi-mono) — **without OpenAI Realtime**.

Pipeline:
`ffmpeg (16 kHz PCM) → Manual Toggle / Silero VAD (WASM) → Cloud ASR → Pi Agent → Secret Redaction & Spoken Summary → Streaming Cloud TTS → ffplay`

## Requirements

- Node.js `>= 22.19.0`
- Pi CLI (`@earendil-works/pi-coding-agent` or `@mariozechner/pi-coding-agent`) in interactive TUI mode
- `ffmpeg` and `ffplay` on `PATH`
  - macOS: `brew install ffmpeg`
  - Debian/Ubuntu: `sudo apt install ffmpeg`
  - openSUSE / Fedora: `sudo zypper install ffmpeg` / `sudo dnf install ffmpeg`
- At least one cloud provider API key exported in the shell:
  - `DASHSCOPE_API_KEY` (default: Alibaba Cloud DashScope pay-as-you-go)
  - `QWEN_TOKEN_PLAN_API_KEY` (`sk-sp-...` for Qwen Token Plan; optional `QWEN_TOKEN_PLAN_BASE_URL`, default `https://token-plan.maas.qianwenaiapi.com`)
  - `OPENROUTER_API_KEY` (OpenRouter unified ASR / Chat / TTS)

> **Security**: Never place API keys inside `settings.json`. Export them in your shell or place them in `~/.config/pi-voice-bridge/.env` (`chmod 600`). Shell-exported variables always override `.env`.

## Install

```sh
npm install
npm run build
pi install /path/to/pi-voice-bridge
```

## Quick Start

```sh
# Example 1: DashScope (default)
export DASHSCOPE_API_KEY="sk-..."

# Example 2: OpenRouter (switch via /voice settings → Quick switch all providers)
export OPENROUTER_API_KEY="sk-or-..."

# Example 3: Qwen Token Plan
export QWEN_TOKEN_PLAN_API_KEY="sk-sp-..."

pi
```

Inside Pi TUI:
- Press **`Alt+M`** (or run `/voice talk`) to start recording; press again to stop, transcribe, and send to Pi.
- Press **`Esc`** while recording to cancel and discard the clip.
- Run **`/voice doctor`** to verify `ffmpeg`/`ffplay`, microphone capture, keys, and provider connectivity.
- Run **`/voice mode vad`** to switch to hands-free Silero VAD listening (defaults to `duplex: "half"` speaker-safe mode and `dispatchMode.vad: "confirm"` editor confirmation).

## Controls

| Command / Key | Description |
| --- | --- |
| `/voice` | Open interactive voice menu |
| `/voice start` | Start voice session |
| `/voice stop` | Stop session and release all audio/VAD resources |
| `/voice talk` | Toggle manual recording (auto-starts session if inactive) |
| `/voice mode [manual\|vad]` | Switch between manual toggle and Silero VAD |
| `/voice mute` | Mute/unmute microphone and interrupt playback |
| `/voice settings` | Open interactive settings panel |
| `/voice doctor` | Run full local + cloud diagnostic self-check |
| `Alt+M` | Default shortcut (configurable; run `/reload` after changing) |
| `Esc` (recording only) | Cancel and discard current manual recording |

## Data Flow & Privacy

- Recorded audio → configured `asr.provider`
- Redacted long Pi replies (`> 120` chars or containing code/tables) → configured `summarizer.provider` (set `"pi"` to reuse Pi's own model, or `"none"` for zero external summary calls)
- Final spoken summary → configured `tts.provider`
- Secret redaction (`privacy.redactSecretsBeforeSummary: true`) and OpenRouter `data_collection: "deny"` are enabled by default.

## Platform Notes

- **macOS Terminal / iTerm2**: Enable **Use Option as Meta key** for `Alt+M` (or switch shortcut to `f2` in `/voice settings`), and grant Microphone permission (System Settings → Privacy & Security → Microphone) to your terminal app.
- **SSH sessions**: Audio capture and playback run on the remote host where Pi runs.
- **Headphones**: Half-duplex VAD (`duplex: "half"`, default) prevents speaker echo loops; if you enable full-duplex barge-in (`duplex: "full"`), use headphones.
- **Missing `ffplay`**: Set `audio.playbackCommand` in `~/.config/pi-voice-bridge/settings.json`, e.g. `["mpv", "--no-video", "--really-quiet", "-"]`.

## Local Fast ASR (Optional, ~100ms on CPU)

For sub-200ms offline transcription with zero network latency, run the bundled `uv` + `sherpa-onnx` server (SenseVoice-Small INT8 ONNX, auto-downloads ~230 MB on first run):

```sh
cd /path/to/pi-voice-bridge
npm run local-asr
# Optional: LOCAL_ASR_MODEL=paraformer-bilingual LOCAL_ASR_THREADS=4 npm run local-asr
```

Then in Pi run `/voice settings` → `Quick switch all providers` → `local-openrouter` (or set `asr.provider` to `"local-http"` and `endpoints.localAsrBaseUrl` to `"http://127.0.0.1:8787/v1"`). Also compatible with `faster-whisper-server` / `speaches` and `whisper.cpp` `whisper-server`.

## Development & Verification

```sh
npm run quality       # typecheck && build && test && pack:check
npm run test:live     # opt-in live API smoke test (requires API keys)
```
