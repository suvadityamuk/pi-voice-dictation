# pi voice dictation

Voice dictation for [pi](https://github.com/earendil-works/pi-coding-agent) on Apple Silicon Macs, running **entirely locally** — no cloud, no API keys.

Press **`ctrl+shift+r`**, speak, press again. The transcript lands in your prompt. Open a bookmarked page on your phone (via Tailscale or LAN) and dictate to your Mac from anywhere. Nothing is submitted to the model unless you say so.

## Why not Whisper?

Open ASR has moved on. As of this writing, `openai/whisper-large-v3-turbo` sits at **8.75% avg WER** (#67) on the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), while this extension's default model —

**[cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (MLX 8-bit port)

— scores **5.77% avg WER** (#18) at **0.56 GB**, **0.7 GB peak RAM**, and **113× real-time** on an M4 Pro. Apache-2.0, 14 languages.

## Install

```bash
git clone https://github.com/suvadityamuk/pi-voice-dictation
cd pi-voice-dictation
./setup.sh   # copies files into ~/.pi/agent/extensions, creates the venv, downloads the model
```

Requirements: Apple Silicon Mac, [pi](https://github.com/earendil-works/pi-coding-agent), `ffmpeg` (`brew install ffmpeg`), [`uv`](https://docs.astral.sh/uv/) (recommended) or `python3`.

Restart pi. First press of `ctrl+shift+r` may pop the standard macOS microphone-permission dialog for your terminal app — approve it once.

## Usage

### On the Mac

- **`ctrl+shift+r`** → speak → **`ctrl+shift+r`**: transcript is appended to the prompt (never auto-sent)
- `/voice` does the same as a typed command
- `/voice-web` prints the phone capture URL

### From your phone (or any other device)

1. The extension prints capture URLs at session start, e.g.
   ```
   http://100.x.y.z:8675/?t=<token>   # Tailscale
   http://192.168.x.x:8675/?t=<token> # LAN
   ```
2. Open it once in your phone's browser and bookmark it — the token is **stable** (stored at `~/.pi/agent/extensions/voice-web-token`), so the bookmark keeps working across sessions.
3. Tap record, speak, tap stop. The transcript appears on the phone and lands in the live pi prompt.

The web path needs no macOS microphone permission at all; the browser handles its own. The server is token-gated and only listens on your machine's network interfaces.

### Spoken commands

Say one of these at the **end** of a clip (fuzzy-matched, then stripped from the text):

| You say | What happens |
|---|---|
| *(nothing)* | Appended to the prompt |
| "send it" / "send that" | Prompt submitted to the model |
| "scratch that" / "cancel" | Transcription discarded |
| "clear the prompt" | Editor wiped |
| "think up" / "think harder" | Thinking level up (`off → … → max`) |
| "think down" / "think less" | Thinking level down |
| "stop listening" | Stop recording, discard |

## Configuration

Edit the constants at the top of `voice.ts`:

| Constant | Default | Notes |
|---|---|---|
| `MIC_DEVICE` | `"2"` | avfoundation audio index. List yours: `ffmpeg -f avfoundation -list_devices true -i "" 2>&1 \| grep -A10 audio` |
| `MODEL_ID` | `cohere-transcribe-2.0-nano-8bit` | Any mlx-audio STT model, e.g. `mlx-community/Qwen3-ASR-1.7B-8bit` (6.15% WER) |
| `LANGUAGE` | `"en"` | `undefined` enables auto-detect |
| `WEB_PORT` | `8675` | Fixed so the phone bookmark survives sessions |

## How it works

```
ctrl+shift+r ──► ffmpeg (avfoundation) ─┐
                                        ├─► persistent MLX worker ──► prompt
phone browser ──► HTTP :8675 ──► ffmpeg ├─   (model stays warm)
```

- The ASR worker is a long-lived Python process (JSON lines over stdin/stdout), so the ~2 s model load happens once, not per clip.
- Recording stops via ffmpeg's `q` command so the wav trailer is written cleanly.
- Both capture paths share one transcript pipeline: spoken-command parsing (Levenshtein fuzzy match on the tail, 1–4 word window) → action or append.

## Troubleshooting

- **ffmpeg hangs when listing/recording** — the host app lacks microphone permission. Approve it in System Settings → Privacy & Security → Microphone for your terminal. Background server apps (like remote-session hosts) are *silently* blocked rather than prompted; use the web capture path from those, or grant the app manually.
- **`Voice recording failed (ffmpeg exit …)`** — wrong `MIC_DEVICE` index; list devices as shown above.
- **`Model type … not supported for stt`** — your `mlx-audio` predates the model; `setup.sh` installs from git, which has the newest model support.
- **Port already in use** — another pi session owns the web server; local `ctrl+shift+r` still works in all sessions.

## License

MIT
