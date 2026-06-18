"""
Captures screenshots of the Meet window every N seconds
and feeds them to Gemini Flash vision for description.
"""
import asyncio
import base64
import io
import subprocess
from datetime import datetime

from loguru import logger

try:
    import mss
    import mss.tools
except ImportError:
    mss = None

try:
    from PIL import Image
except ImportError:
    Image = None

from meetagent.config import GEMINI_API_KEY, GEMINI_MODEL

CAPTURE_INTERVAL = 10   # seconds between screenshots


def _get_meet_window_bounds() -> dict | None:
    """Use osascript to get Chrome window bounds containing 'meet.google.com'."""
    script = """
    tell application "System Events"
        tell process "Google Chrome"
            repeat with w in windows
                if (name of w contains "Meet") or (name of w contains "meet") then
                    set p to position of w
                    set s to size of w
                    return (item 1 of p) & "," & (item 2 of p) & "," & (item 1 of s) & "," & (item 2 of s)
                end if
            end repeat
        end tell
    end tell
    return ""
    """
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=3
        )
        raw = result.stdout.strip()
        if not raw:
            return None
        parts = [int(x.strip()) for x in raw.split(",")]
        return {"left": parts[0], "top": parts[1], "width": parts[2], "height": parts[3]}
    except Exception:
        return None


def capture_screenshot(region: dict | None = None) -> bytes | None:
    if mss is None or Image is None:
        logger.warning("mss or PIL not available — screen capture disabled")
        return None
    with mss.mss() as sct:
        monitor = region if region else sct.monitors[1]   # primary monitor fallback
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        img = img.resize((1280, 720), Image.LANCZOS)      # downscale for Gemini
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return buf.getvalue()


async def describe_screen(jpeg_bytes: bytes) -> str:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(GEMINI_MODEL)
        b64 = base64.b64encode(jpeg_bytes).decode()
        response = model.generate_content([
            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            "Describe what is on screen, focusing on any slides, shared documents, "
            "code, or meeting content. Be concise (2-3 sentences).",
        ])
        return response.text.strip()
    except Exception as e:
        logger.warning(f"Gemini vision error: {e}")
        return ""


class ScreenCapture:
    def __init__(self, visual_context_callback):
        self._callback = visual_context_callback   # called with new description string

    async def run(self):
        logger.info("Screen capture running")
        while True:
            await asyncio.sleep(CAPTURE_INTERVAL)
            bounds = _get_meet_window_bounds()
            jpeg = capture_screenshot(bounds)
            if jpeg:
                desc = await describe_screen(jpeg)
                if desc:
                    logger.info(f"[Vision] {desc[:80]}...")
                    await self._callback(desc)
