import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# API Keys
GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY      = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")

# Integrations (fill in .env later)
JIRA_SERVER         = os.getenv("JIRA_SERVER", "")
JIRA_EMAIL          = os.getenv("JIRA_EMAIL", "")
JIRA_API_TOKEN      = os.getenv("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY    = os.getenv("JIRA_PROJECT_KEY", "")

GITHUB_TOKEN        = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO         = os.getenv("GITHUB_REPO", "")          # owner/repo

SLACK_BOT_TOKEN     = os.getenv("SLACK_BOT_TOKEN", "")
SLACK_CHANNEL       = os.getenv("SLACK_CHANNEL", "#general")

GOOGLE_CREDENTIALS  = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

# Servers (DeepSeek modules)
TTS_SERVER          = os.getenv("TTS_SERVER", "http://localhost:8001")
HANDS_SERVER        = os.getenv("HANDS_SERVER", "http://localhost:8002")

# Audio
BLACKHOLE_DEVICE    = os.getenv("BLACKHOLE_DEVICE", "BlackHole")   # substring match
AUDIO_SAMPLE_RATE   = 16000
AUDIO_CHUNK_SECS    = 3      # seconds per Whisper chunk — sweet spot for latency vs accuracy

# Brain
LLM_MODEL           = "llama-3.1-8b-instant"   # Groq fast model for decisions
WHISPER_MODEL       = "whisper-large-v3-turbo"
GEMINI_MODEL        = "gemini-2.0-flash"

# Memory
MEMORY_DB_PATH      = str(Path(__file__).parent / "data/memory/memory.db")
MEMORY_INDEX_PATH   = str(Path(__file__).parent / "data/memory/faiss.index")
EMBEDDING_MODEL     = "all-MiniLM-L6-v2"        # 384-dim, fast on CPU
MEMORY_TOP_K        = 5

# Chrome profile (reuse your logged-in Google account)
CHROME_PROFILE      = os.path.expanduser("~/Library/Application Support/Google/Chrome")
