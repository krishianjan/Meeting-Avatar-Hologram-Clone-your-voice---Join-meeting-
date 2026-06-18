"""
Browse a URL, extract text content, summarise with Gemini.
Post meeting summary to Slack.
"""
import asyncio
from loguru import logger

import httpx
from meetagent.config import GEMINI_API_KEY, GEMINI_MODEL
from meetagent.legs.security import sanitize_url, rate_check
from meetagent.legs.integrations import post_to_slack


async def fetch_page_text(url: str) -> str:
    safe = sanitize_url(url)
    if not safe:
        return ""
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
            resp = await client.get(safe, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            # Strip HTML tags naively — good enough for summarisation
            import re
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = re.sub(r"\s+", " ", text)
            return text[:8000].strip()
    except Exception as e:
        logger.error(f"fetch_page_text error: {e}")
        return ""


async def browse_and_summarize(url: str) -> str:
    if not rate_check("browse"):
        return "Rate limit hit — try again in a moment."
    text = await fetch_page_text(url)
    if not text:
        return "Could not fetch that page."
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            f"Summarise the following web page content in 3-5 bullet points:\n\n{text}"
        )
        summary = response.text.strip()
        logger.info(f"Summarised: {url} → {summary[:80]}...")
        return summary
    except Exception as e:
        logger.error(f"Gemini summarise error: {e}")
        return text[:500]


async def post_meeting_summary(summary: str, channel: str | None = None) -> dict:
    if not rate_check("slack_post"):
        return {"error": "rate limited"}
    result = post_to_slack(f"*Meeting Summary*\n{summary}", channel)
    return result
