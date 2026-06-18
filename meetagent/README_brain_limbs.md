# MeetAgent — Brain, Ears, Eyes, Legs

## Architecture

```
BlackHole audio → Ears (Groq Whisper) → transcript_queue
                                              ↓
Screen (mss+Gemini) → Eyes ──────────→ Brain (LangGraph)
                                              ↓
                         ┌────────────────────┤
                         ↓        ↓           ↓
                       Speak    Hands        Legs
                    (TTS:8001) (Jira/GH/  (Playwright
                               Slack/Cal)   + pyautogui)
```

## Setup

### 1. BlackHole audio routing (macOS)
```bash
brew install blackhole-2ch
# System Preferences → Sound → Output → BlackHole 2ch
# OR create a Multi-Output Device in Audio MIDI Setup:
#   + Built-in Output (so you still hear audio)
#   + BlackHole 2ch (so MeetAgent captures it)
```

### 2. Add tokens to .env (in OpenAvatarChat/)
```env
# Already present from Phase 1:
GROQ_API_KEY=...
GEMINI_API_KEY=...

# Add for integrations:
JIRA_SERVER=https://yourcompany.atlassian.net
JIRA_EMAIL=you@company.com
JIRA_API_TOKEN=...
JIRA_PROJECT_KEY=ENG

GITHUB_TOKEN=ghp_...
GITHUB_REPO=owner/repo

SLACK_BOT_TOKEN=xoxb-...
SLACK_CHANNEL=#engineering

GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
```

### 3. Run
```bash
cd ~/Documents/AvatarMeet/OpenAvatarChat

# Join a meeting automatically:
python -m meetagent.main --meeting-url "https://meet.google.com/abc-defg-hij"

# Just listen (you joined manually):
python -m meetagent.main --meeting-id "standup_2026_06_11"

# No audio (test brain only):
python -m meetagent.main --no-audio --no-vision
```

## Trigger Phrases

| Say this | Agent does |
|---|---|
| "Create a Jira ticket for [description]" | Creates Jira ticket, speaks confirmation |
| "Open a GitHub issue: [title]" | Creates GitHub issue |
| "Add [title] to my calendar tomorrow" | Creates Calendar event |
| "Post the summary to Slack" | Posts running summary to Slack channel |
| "Go to [URL] and summarise it" | Playwright fetches + Gemini summarises |
| "Leave the meeting" | Playwright clicks Leave / sends Cmd+Shift+H |
| "Mute" | Toggles microphone in Meet |
| Any direct question | Agent answers in 1-2 sentences via TTS |

## Memory Query (past meetings)
```python
import asyncio
from meetagent.brain.memory_client import AgentMemory

async def demo():
    mem = AgentMemory()
    results = await mem.search("authentication bug")
    for r in results:
        print(r["timestamp"], r["text"][:80])

asyncio.run(demo())
```

## Testing Legs without a real meeting
```bash
# Test browser summarise:
python -c "
import asyncio
from meetagent.legs.browser_actions import browse_and_summarize
print(asyncio.run(browse_and_summarize('https://example.com')))
"

# Test Jira (needs token):
python -c "
from meetagent.legs.integrations import create_jira_ticket
print(create_jira_ticket('Test ticket', 'Created by MeetAgent'))
"
```

## Phase Roadmap
- **Phase 1 ✅** — Avatar + voice pipeline (OpenAvatarChat)
- **Phase 2 ✅** — Brain + Ears + Eyes + Legs (this module)
- **Phase 3** — Voice clone via DeepSeek TTS server
- **Phase 4** — OBS virtual camera integration (avatar appears in Meet)
- **Phase 5** — Multi-meeting memory, cross-meeting context
