"""
Legs: join/leave Google Meet, mute, toggle camera.
Uses Playwright with your existing Chrome profile (already logged into Google).
"""
import asyncio
import subprocess
from loguru import logger

from meetagent.config import CHROME_PROFILE
from meetagent.legs.security import sanitize_url

_playwright = None
_browser = None
_meet_page = None


async def _ensure_browser():
    global _playwright, _browser
    if _browser and _browser.is_connected():
        return
    from playwright.async_api import async_playwright
    _playwright = await async_playwright().start()
    _browser = await _playwright.chromium.launch_persistent_context(
        user_data_dir=CHROME_PROFILE,
        headless=False,
        args=[
            "--no-sandbox",
            "--use-fake-ui-for-media-stream",   # auto-grant camera/mic in Playwright
            "--disable-blink-features=AutomationControlled",
        ],
        ignore_https_errors=True,
    )
    logger.info("Playwright Chrome launched with your profile")


async def join_meeting(meet_url: str) -> bool:
    safe_url = sanitize_url(meet_url)
    if not safe_url or "meet.google.com" not in safe_url:
        logger.error(f"Invalid Meet URL: {meet_url}")
        return False
    global _meet_page
    await _ensure_browser()
    _meet_page = await _browser.new_page()
    await _meet_page.goto(safe_url, timeout=30_000)
    await asyncio.sleep(3)

    # Dismiss cookie/permission dialogs if present
    for selector in ["[data-idom-class*='dismiss']", "button:has-text('Got it')", "button:has-text('Dismiss')"]:
        try:
            await _meet_page.click(selector, timeout=2000)
        except Exception:
            pass

    # Click "Join now" / "Ask to join"
    for label in ["Join now", "Ask to join", "Join meeting"]:
        try:
            await _meet_page.get_by_role("button", name=label).click(timeout=5000)
            logger.info(f"Joined meeting: {safe_url}")
            return True
        except Exception:
            pass

    logger.warning("Could not click Join button — may need manual click")
    return False


async def leave_meeting() -> bool:
    if _meet_page:
        try:
            # Try the hang-up button first
            await _meet_page.locator('[data-tooltip*="Leave"]').click(timeout=3000)
            await asyncio.sleep(1)
            logger.info("Left meeting via button")
            return True
        except Exception:
            pass
    # Fallback: macOS shortcut Cmd+Shift+H in Chrome
    subprocess.run(["osascript", "-e", """
        tell application "Google Chrome" to activate
        tell application "System Events" to key code 4 using {command down, shift down}
    """])
    logger.info("Left meeting via keyboard shortcut")
    return True


async def mute_microphone():
    subprocess.run(["osascript", "-e", """
        tell application "Google Chrome" to activate
        tell application "System Events" to key code 2 using {command down}
    """])
    logger.info("Toggled microphone mute")


async def toggle_camera():
    subprocess.run(["osascript", "-e", """
        tell application "Google Chrome" to activate
        tell application "System Events" to key code 14 using {command down}
    """])
    logger.info("Toggled camera")


async def close_browser():
    global _browser, _playwright
    if _browser:
        await _browser.close()
    if _playwright:
        await _playwright.stop()
