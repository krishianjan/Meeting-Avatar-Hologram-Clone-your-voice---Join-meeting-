"""Input sanitisation and rate limiting for Legs actions."""
import re
import time
from urllib.parse import urlparse
from loguru import logger

ALLOWED_URL_SCHEMES = {"http", "https"}
BLOCKED_DOMAINS = {"localhost", "127.0.0.1", "0.0.0.0"}

# Simple per-action rate limit (action -> (max_calls, window_seconds))
_RATE_LIMITS = {
    "browse":        (10, 60),
    "jira_create":   (5,  60),
    "github_create": (5,  60),
    "slack_post":    (10, 60),
    "calendar":      (5,  60),
    "leave_meeting": (3,  300),
}
_call_log: dict[str, list[float]] = {}


def sanitize_url(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ALLOWED_URL_SCHEMES:
            logger.warning(f"Blocked URL scheme: {parsed.scheme}")
            return None
        if parsed.hostname in BLOCKED_DOMAINS:
            logger.warning(f"Blocked domain: {parsed.hostname}")
            return None
        return parsed.geturl()
    except Exception:
        return None


def sanitize_text(text: str, max_len: int = 4000) -> str:
    text = re.sub(r"[^\x20-\x7E\n\r\t]", "", text)  # printable ASCII only
    return text[:max_len].strip()


def rate_check(action: str) -> bool:
    """Returns True if allowed, False if rate-limited."""
    if action not in _RATE_LIMITS:
        return True
    max_calls, window = _RATE_LIMITS[action]
    now = time.time()
    calls = _call_log.setdefault(action, [])
    calls[:] = [t for t in calls if now - t < window]
    if len(calls) >= max_calls:
        logger.warning(f"Rate limit hit for action '{action}'")
        return False
    calls.append(now)
    return True
