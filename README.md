# Pi Voice Bridge

Decoupled voice extension for [Pi Coding Agent](https://github.com/badlogic/pi-mono) — **without OpenAI Realtime**.

Pipeline:
`ffmpeg (16 kHz PCM) → Manual Toggle / Silero VAD (WASM) → Local or Cloud ASR → Pi Agent → Secret Redaction & Spoken Summary → Streaming Cloud TTS → ffplay`

## Requirements

- **Node.js `>= 22.19.0`**
- **Pi CLI** (`@earendil-works/pi-coding-agent >= 1.7.0`) in interactive TUI mode
- **`ffmpeg` and `ffplay`** on `PATH`
  - macOS: `brew install ffmpeg`
  - Debian / Ubuntu: `sudo apt install ffmpeg`
  - Fedora / openSUSE: `sudo dnf install ffmpeg` / `sudo zypper install ffmpeg`
- **At least one cloud provider API key** (for TTS and cloud ASR/summarization):
  - `DASHSCOPE_API_KEY` (default: Alibaba Cloud DashScope pay-as-you-go)
  - `QWEN_TOKEN_PLAN_API_KEY` (`sk-sp-...` for Qwen Token Plan; optional `QWEN_TOKEN_PLAN_BASE_URL`, default `https://token-plan.maas.qianwenaiapi.com`)
  - `OPENROUTER_API_KEY` (OpenRouter unified ASR / Chat / TTS)
- **Optional**: [`uv`](https://docs.astral.sh/uv/) if you want to run the bundled offline CPU ASR server (`local-asr/server.py`)

> **Security**: Never place API keys inside `settings.json`. Export them in your shell or put them in `~/.config/pi-voice-bridge/.env` (or `<repo-root>/.env`) with `chmod 600`.
> Precedence: **shell environment > `~/.config/pi-voice-bridge/.env` > `<repo-root>/.env`**.
> Keys loaded from `.env` and known API key variables are stripped before spawning `ffmpeg`/`ffplay` subprocesses.

## Install

Because `dist/` is gitignored and `package.json` exposes `./dist/extensions/voice.js`, clone the repository and build locally before registering it with Pi (do not use `pi install git:...` directly):

```bash
# 1. Clone the repository
git clone git@github.com:nakseuksa/pi-voice-bridge.git
# or HTTPS: git clone https://github.com/nakseuksa/pi-voice-bridge.git
cd pi-voice-bridge

# 2. Install dependencies and build dist/
npm install
npm run build

# 3. Register the local package directory with Pi (referenced in place, not copied)
pi install "$(pwd)"
```

### Updating on an Existing Machine

Since `pi install "$(pwd)"` references the local checkout directly, updating is just:

```bash
cd /path/to/pi-voice-bridge
git pull
npm install
npm run build
```

Then run `/reload` inside Pi (and restart `local-asr` if you run the local ASR server).

## Quick Start

1. Provide your API key (either exported in your shell or saved in `~/.config/pi-voice-bridge/.env`):

```bash
# Example 1: DashScope (default)
export DASHSCOPE_API_KEY="sk-..."

# Example 2: OpenRouter (switch via /voice settings → Quick switch all providers)
export OPENROUTER_API_KEY="sk-or-..."

# Example 3: Qwen Token Plan
export QWEN_TOKEN_PLAN_API_KEY="sk-sp-..."

# Or store in ~/.config/pi-voice-bridge/.env:
mkdir -p ~/.config/pi-voice-bridge
chmod 600 ~/.config/pi-voice-bridge/.env
```

2. Launch Pi and run self-diagnostics:

```bash
pi
```

Inside Pi TUI:
- Run **`/voice doctor`** first to verify `ffmpeg`/`ffplay`, a 350 ms live microphone capture probe, `.env`/shell keys, local ASR health (if enabled), and cloud provider connectivity.
- Press **`Alt+M`** (or run `/voice talk`) to start recording; press again to stop, transcribe, and send to Pi. Manual mode notifies you if a recording is too short, too quiet (low RMS), or filtered as non-speech.
- Press **`Esc`** while recording to cancel and discard the clip (works across legacy terminals, Kitty keyboard protocol CSI u, and xterm `modifyOtherKeys`).
- Start typing or run `/voice stop` during playback to interrupt speech immediately.
- Run **`/voice mode vad`** to switch to hands-free Silero VAD listening (defaults to `duplex: "half"` speaker-safe mode and `dispatchMode.vad: "confirm"` editor confirmation — press Enter to send and still hear the spoken reply).

## Controls

| Command / Key | Description |
| --- | --- |
| `/voice` | Open interactive voice menu |
| `/voice start` | Start voice session |
| `/voice stop` | Stop session and release all audio/VAD resources |
| `/voice talk` | Toggle manual recording (auto-starts session if inactive) |
| `/voice mode [manual\|vad]` | Switch between manual toggle and Silero VAD |
| `/voice mute` | Mute/unmute microphone and interrupt playback (also retries VAD capture after an error) |
| `/voice settings` | Open interactive settings panel |
| `/voice doctor` | Run full local + cloud diagnostic self-check |
| `Alt+M` | Default shortcut (configurable; requires a modifier such as `alt+m`/`ctrl+alt+v` or `f1`–`f12`; run `/reload` after changing) |
| `Esc` (recording only) | Cancel and discard current manual recording |

## Data Flow & Privacy

- **Recorded audio** → configured `asr.provider` (`dashscope`, `qwen-token-plan`, `openrouter`, or offline `local-http`).
- **Assistant replies**:
  - Short plain prose (`<= 120` chars without fenced code blocks, tables, or long URLs/paths) bypasses the summarizer and goes directly to TTS.
  - Longer/structured replies → configured `summarizer.provider` (`dashscope`, `qwen-token-plan`, `openrouter`, `pi` to reuse Pi's active model, or `none` for local Markdown cleaning only).
- **Final spoken text** → configured `tts.provider` (`dashscope`, `qwen-token-plan`, or `openrouter`).
- **Secret redaction** (`privacy.redactSecretsBeforeSummary: true` by default) redacts PEM private keys, Bearer tokens, JWTs, `sk-...`, Stripe `sk_live_`/`rk_live_`, Google `AIza...`, AWS `AKIA...`, GitHub `gh*_`/`github_pat_`, Slack `xox*-`/`xapp-`, URL credentials, and uppercase secret environment assignments before sending text to cloud summarizers or TTS.
- **OpenRouter privacy routing**: `privacy.openrouterDataCollection` (default `"deny"`) and `privacy.openrouterZdr` apply to the **summarizer (`/chat/completions`) only**, not OpenRouter audio ASR/TTS endpoints.
- **SSRF protection**: Signed secondary TTS audio URLs enforce `https://`, block private/loopback/link-local/NAT64/IPv4-mapped IPv6 ranges, pin validated DNS records on direct HTTPS connections, send zero `Authorization` headers, and cap downloads at 10 MB.
- **Mute / Stop behavior**: Muting, switching modes, or stopping intentionally discards in-progress audio and queued VAD frames so partial speech is never dispatched unexpectedly.

## Platform Notes

- **macOS**:
  - Grant Microphone permission (System Settings → Privacy & Security → Microphone) to your terminal app.
  - Enable **Use Option as Meta key** in Terminal / iTerm2 for `Alt+M`, or switch the shortcut to `f2` in `/voice settings` and run `/reload`.
- **Linux**: Automatically prefers PulseAudio / PipeWire when available and falls back to ALSA if PulseAudio capture exits immediately. If you see low-RMS warnings, raise microphone input gain in your system mixer.
- **SSH sessions**: Audio capture and playback run on the remote host where Pi runs, not your local machine.
- **Headphones**: Half-duplex VAD (`duplex: "half"`, default) shields the mic during playback and echo cooldown. Enable full-duplex barge-in (`duplex: "full"`) only when wearing headphones.
- **Missing `ffplay`**: Set `audio.playbackCommand` in `~/.config/pi-voice-bridge/settings.json`, e.g. `["mpv", "--no-video", "--really-quiet", "-"]`.
- **Proxy environments**: Local loopback ASR URLs (`http://127.0.0.1:...`, `localhost`, `[::1]`) use direct `node:http` transport so they automatically bypass `HTTP_PROXY` and global proxy agents.

## Local Fast ASR (Optional, ~100 ms on CPU)

For sub-200 ms offline transcription with zero network latency, run the bundled `uv` + `sherpa-onnx` server (SenseVoice-Small INT8 ONNX, auto-downloads ~230 MB on first run):

```bash
cd /path/to/pi-voice-bridge
npm run local-asr
# Or directly: ./local-asr/run.sh
```

Then in Pi run `/voice settings` → `Quick switch all providers` → `local-openrouter` (or set `asr.provider` to `"local-http"` and `endpoints.localAsrBaseUrl` to `"http://127.0.0.1:8787/v1"`). Also compatible with `faster-whisper-server` / `speaches` and `whisper.cpp` `whisper-server`.

### Local ASR Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `LOCAL_ASR_MODEL` | `sense-voice-small` | Model preset: `sense-voice-small` or `paraformer-bilingual` |
| `LOCAL_ASR_HOST` | `127.0.0.1` | Bind host (loopback only by default) |
| `LOCAL_ASR_PORT` | `8787` | Bind port |
| `LOCAL_ASR_THREADS` | `4` | ONNX Runtime CPU threads |
| `LOCAL_ASR_CACHE_DIR` | `~/.cache/pi-voice-bridge/models` | Downloaded model cache directory |
| `LOCAL_ASR_MODEL_URL` | *(GitHub Releases)* | Optional mirror URL override for the `.tar.bz2` archive |
| `LOCAL_ASR_MODEL_SHA256` | *(unset)* | Optional SHA-256 hex digest to verify the downloaded archive |
| `LOCAL_ASR_API_KEY` | *(unset)* | Optional Bearer token required on `/v1/audio/transcriptions` (also sent automatically by the extension when set; strongly recommended if binding non-loopback) |
| `LOCAL_ASR_MAX_UPLOAD_BYTES` | `26214400` (25 MB) | Maximum accepted WAV upload size (enforced before multipart spooling; returns HTTP 413 if exceeded) |
| `LOCAL_ASR_LOG_TEXT` | *(unset / off)* | Set to `1` or `true` to include transcript previews in stdout logs (disabled by default for privacy) |

> Decoding runs in a worker threadpool so `/health` remains responsive during inference. SenseVoice performs multilingual auto-detection (`zh/en/ja/ko/yue`) configured at load time; per-request `language` parameters are logged/echoed for OpenAI API compatibility.

## Development & Verification

```bash
npm run typecheck     # tsc --noEmit
npm run build         # tsc (builds dist/)
npm test              # unit + regression tests against TypeScript source
npm run test:dist     # unit + regression tests against compiled dist/
npm run quality       # typecheck && build && test && pack:check
npm run test:live     # opt-in live API smoke test (requires API keys)
```
