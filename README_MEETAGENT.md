# MeetAgent — AI Avatar Meeting Bot

> Speak to it. It responds in your cloned voice. It creates Jira tickets, posts to Slack, joins Google Meet — hands-free.

Built on [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) + LangGraph + Groq + Kokoro TTS + Resemblyzer.

---

## Demo (browser mode)

```
Your mic → Groq Whisper STT → LLaMA 3.1 brain → Kokoro TTS (your voice) → LiteAvatar lip-sync
```

Open `https://localhost:8282` — avatar appears, mic activates. Say anything.

| Voice command | What happens |
|--------------|-------------|
| "Create a Jira ticket for the login bug" | Creates ticket, speaks confirmation |
| "Post standup summary to Slack" | Posts to Slack channel |
| "What time is it?" | Answers in your cloned voice |
| Unclear request | Routes to all agents via broadcast |

---

## Setup (5 steps)

### 1. Clone and install

```bash
git clone https://github.com/krishianjan/Meeting-Avatar-Hologram-Clone-your-voice---Join-meeting-.git
cd Meeting-Avatar-Hologram-Clone-your-voice---Join-meeting-
pip install uv
uv sync
```

### 2. Download models

```bash
bash scripts/download_models.sh
```

Downloads: Kokoro TTS (310MB), voices.json (52MB), LiteAvatar weights (176MB + 45MB INT8).

### 3. Set your API keys

```bash
cp .env.example .env
# Edit .env — only GROQ_API_KEY is required to start
```

Get a free Groq key at [console.groq.com](https://console.groq.com).

### 4. Clone your voice (optional)

```bash
python -m meetagent.voice.clone
# Records 5 seconds → saves your voice embedding
# Falls back to af_bella voice if skipped
```

### 5. Run

```bash
bash run_meetagent_demo.sh
# Open https://localhost:8282 in Chrome
# Accept the self-signed cert warning → avatar loads
```

---

## GPU vs CPU

The demo config (`config/meetagent_demo.yaml`) runs on **GPU by default** (`use_gpu: true`, `fps: 25`).

On CPU / M1 Mac, edit the config:
```yaml
LiteAvatar:
  fps: 15
  use_gpu: false
  enable_fast_mode: false
```

---

## Architecture

```
Browser mic → SileroVAD → GroqWhisperASR → ChatAgent (LLaMA 3.1 + tools) → KokoroTTS → LiteAvatar → WebRTC
                                                      ↓
                                    ┌─────────────────┼──────────────────┐
                               Jira API          Slack API         Broadcast
```

### Modules

```
meetagent/
├── brain/          LangGraph orchestrator, FAISS+SQLite memory
├── ears/           BlackHole audio capture + Groq Whisper (Meet mode)
├── eyes/           Screen capture + Gemini vision (Meet mode)
├── hands/          Jira / Slack / Calendar / Email tools
├── legs/           Playwright: join/leave Meet, browse URLs
└── voice/          Kokoro TTS server + Resemblyzer voice cloning

src/handlers/
├── asr/groq_whisper/     Groq Whisper STT handler
├── tts/kokoro/           Kokoro ONNX TTS handler
└── agent/                ChatAgent with tool registry
```

---

## Google Meet mode (join real calls)

```bash
python -m meetagent.main --meeting-url "https://meet.google.com/xxx-yyy-zzz"

# Or just listen (you joined manually):
python -m meetagent.main --meeting-id "standup_2026_06_17"
```

Requires BlackHole virtual audio device on macOS:
```bash
brew install blackhole-2ch
# System Preferences → Sound → Output → BlackHole 2ch
```

---

## Requirements

- Python 3.11+
- `uv` (`pip install uv`)
- Docker not required
- GPU: NVIDIA CUDA 11.8+ or Apple Silicon MPS (CPU fallback works)

---

## Author

Krishianjan Lanka · [GitHub](https://github.com/krishianjan)
