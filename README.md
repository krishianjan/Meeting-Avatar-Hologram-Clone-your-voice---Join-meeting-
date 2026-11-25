<div align="center">

# MeetAgent

### An open-source AI meeting agent with a real-time talking avatar

**MeetAgent can join a Google Meet, listen to meeting audio, transcribe speech, understand context, speak through an animated avatar, and carry out configured work actions in tools such as Jira and Slack.**

[Features](#what-meetagent-does) · [Architecture](#how-it-works) · [Quick start](#quick-start) · [Configuration](#integrations-and-configuration) · [Demos](#demos)

</div>

MeetAgent is a voice-first meeting assistant and digital human project. It combines live speech transcription, an agent brain, meeting controls, business-tool integrations, and a WebRTC avatar pipeline in one self-hostable project. It is designed to turn spoken meeting requests into useful follow-up actions—not just another voice chatbot.

> **Project status:** This repository is under active development. Some meeting, voice, and integration paths depend on local devices, provider credentials, and configuration. Verify each integration in your environment before using it for important work.

## What MeetAgent does

- **Joins meetings:** Can open a Google Meet URL using browser automation, or run alongside a meeting you joined yourself.
- **Listens and transcribes:** Captures meeting audio and produces speech-to-text (STT) with the configured transcription provider. The current documented path uses Groq Whisper; loopback audio capture may require a virtual audio device such as BlackHole on macOS.
- **Understands meeting context:** Routes transcripts through an agent workflow, with optional screen/slide context and persistent local memory.
- **Talks back:** Generates spoken responses and streams them to a lip-synced avatar in the browser.
- **Takes actions:** Includes tool paths for creating Jira tickets, posting Slack messages, creating GitHub issues, and creating Google Calendar events. These actions require your own credentials and permissions.
- **Controls the meeting browser:** Includes browser actions for joining/leaving a meeting, muting, and working with URLs, subject to the configured browser and platform.
- **Supports a voice-personalization path:** The repository includes experimental voice-profile/voice-cloning code. Use only a voice you own or have explicit permission to use; model and provider terms apply.

## Why MeetAgent

Most meeting assistants stop at a transcript or summary. MeetAgent is built around a voice-and-action loop:

1. Hear speech from a browser microphone or meeting audio source.
2. Transcribe it into text and combine it with available meeting context.
3. Decide whether to respond, remember information, or invoke a configured tool.
4. Speak a response through text-to-speech and the avatar pipeline.
5. Report the result of an action, such as a Jira issue link or Slack post.

This makes MeetAgent useful for voice AI, conversational agents, meeting automation, real-time speech interfaces, and embodied or avatar-based assistants.

## How it works

```text
Google Meet / browser audio ──> Audio capture ──> Speech-to-text
                                                      │
Screen capture / slide context ───────────────────────┤
                                                      ▼
                                      MeetAgent agent + meeting memory
                                         │            │
                               Spoken response     Tool actions
                                         │       Jira · Slack · GitHub
                                  Text-to-speech   Google Calendar
                                         │
                              Lip-synced avatar over WebRTC
```

The repository separates the meeting agent into modules:

| Module | Responsibility |
| --- | --- |
| `meetagent/ears/` | Audio capture and transcription |
| `meetagent/eyes/` | Screen capture and slide/context detection |
| `meetagent/brain/` | Meeting orchestration, agent decisions, and memory |
| `meetagent/hands/` | Action tools and tool execution |
| `meetagent/legs/` | Meeting controls, browser actions, and integrations |
| `meetagent/voice/` | Text-to-speech and experimental voice personalization |
| `src/handlers/` | Real-time speech, avatar, and chat pipeline handlers |

## Demos

The following hosted demos and videos show the avatar technology used in this project. They demonstrate the avatar pipeline, not necessarily every MeetAgent meeting or tool-integration feature.

### Try the hosted avatar demos

- [Hugging Face demo](https://huggingface.co/spaces/HumanAIGC-Engineering-Team/open-avatar-chat)
- [ModelScope demo](https://www.modelscope.cn/studios/HumanAIGC-Engineering/open-avatar-chat)

### Avatar videos

<table>
  <tr>
    <td align="center">
      <h3>LiteAvatar</h3>
      <video controls src="https://github.com/user-attachments/assets/e2861200-84b0-4c7a-93f0-f46268a0878b"></video>
    </td>
    <td align="center">
      <h3>LAM</h3>
      <video controls src="https://github.com/user-attachments/assets/a72a8c33-39dd-4656-a4a9-b76c5487c711"></video>
    </td>
  </tr>
</table>

## Quick start

### Requirements

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Chrome for the browser avatar and Google Meet browser automation
- A Groq API key for the documented STT/agent setup
- Optional GPU acceleration; CPU operation may work with lower performance
- For macOS meeting-audio loopback, a virtual audio device such as BlackHole may be needed

### Install

```bash
git clone https://github.com/krishianjan/Meeting-Avatar-Hologram-Clone-your-voice---Join-meeting-.git
cd Meeting-Avatar-Hologram-Clone-your-voice---Join-meeting-
uv sync
```

### Configure credentials

```bash
cp .env.example .env
```

Edit `.env` and add the credentials for the providers and integrations you intend to use. Do not commit `.env`, API keys, OAuth tokens, or voice recordings. The exact variables are documented in `.env.example` and the relevant integration code.

### Download models and run the avatar demo

```bash
bash scripts/download_models.sh
bash run_meetagent_demo.sh
```

Open `https://localhost:8282` in Chrome and follow the browser's certificate prompt if using the local development certificate.

### Join a Google Meet

```bash
python -m meetagent.main --meeting-url "https://meet.google.com/your-meeting-code"
```

If you have already joined the meeting manually and only want MeetAgent to listen to the configured audio source:

```bash
python -m meetagent.main --meeting-id "team-standup"
```

Options for testing without media capture:

```bash
python -m meetagent.main --no-audio --no-vision
```

Meeting audio capture and browser automation depend on your operating system, browser permissions, and audio routing. Test with a non-sensitive meeting before relying on them.

## Integrations and configuration

MeetAgent includes code paths for these actions:

| Integration | Example action | Configuration required |
| --- | --- | --- |
| Jira | Create an issue from a spoken request | Jira URL, account email, API token, and project key |
| Slack | Post a message or meeting follow-up | Slack bot token and channel permissions |
| GitHub | Create a repository issue | GitHub token and repository name |
| Google Calendar | Create an event | Google OAuth or service-account credentials and calendar permissions |

These are optional integrations: configure only the services you want to enable. Use least-privilege tokens, review actions before granting broad access, and follow your organization's meeting, data-retention, and automation policies.

## Privacy, consent, and security

- Tell meeting participants when an assistant is capturing, transcribing, or processing meeting audio or screen content, and obtain consent where required.
- Use voice cloning or personalization only with your own voice or explicit permission from the speaker.
- Treat transcripts, memory, credentials, and generated meeting actions as sensitive data.
- Review agent-generated actions before using them in high-impact workflows. Protect credentials with environment variables and restrict API token scopes.

## Built on open-source work

MeetAgent adds the meeting-agent modules, integrations, orchestration, and project-specific wiring in this repository. Its real-time avatar and speech foundation builds on **OpenAvatarChat** and other upstream frameworks, libraries, and models. Those components remain the work of their respective maintainers; see the repository's [`LICENSE`](LICENSE), submodule references, and the upstream projects for applicable attribution and license terms. Model weights and hosted services may have separate terms.

## Documentation

- [MeetAgent setup and feature notes](README_MEETAGENT.md)
- [MeetAgent module architecture](meetagent/README_brain_limbs.md)
- [Environment variable template](.env.example)
- [Project documentation](MEETAGENT_DOCS.md)

## Contributing

Issues, bug reports, documentation improvements, and pull requests are welcome. Please include your operating system, Python version, relevant configuration (with secrets removed), and steps to reproduce when reporting a problem. Never include meeting recordings, private transcripts, API keys, or personal voice samples in an issue.

## GitHub topics

Suggested repository topics: `ai-meeting-assistant`, `meeting-agent`, `voice-ai`, `speech-to-text`, `real-time-transcription`, `ai-avatar`, `digital-human`, `conversational-ai`, `meeting-automation`, `agentic-ai`, `jira-automation`, `slack-automation`, `text-to-speech`, `webrtc`, `open-source`.
