"""
LangGraph node functions.
Each receives AgentState, returns a partial state dict (only changed keys).
"""
import asyncio
import json
import re
from loguru import logger

import httpx
from groq import AsyncGroq

from meetagent.config import GROQ_API_KEY, TTS_SERVER, HANDS_SERVER, LLM_MODEL
from meetagent.brain.state import AgentState
from meetagent.brain.memory_client import AgentMemory
from meetagent.legs import integrations, browser_actions, meet_control
from meetagent.legs.security import rate_check, sanitize_url, sanitize_text

_groq = AsyncGroq(api_key=GROQ_API_KEY)

# Injected by orchestrator at startup
transcript_queue: asyncio.Queue | None = None
memory: AgentMemory | None = None


# ── listen ────────────────────────────────────────────────────────────────────

async def listen_node(state: AgentState) -> dict:
    """Block until a new transcript line arrives."""
    try:
        line = await asyncio.wait_for(transcript_queue.get(), timeout=30.0)
        new_transcript = (state["transcript"] + [line])[-30:]   # keep last 30 lines
        logger.debug(f"[listen] new utterance: {line[:60]}")
        return {"transcript": new_transcript}
    except asyncio.TimeoutError:
        return {}   # no new speech — graph will re-enter decide with existing state


# ── decide ────────────────────────────────────────────────────────────────────

DECIDE_SYSTEM = """You are an AI meeting agent assistant.
Given the recent meeting transcript and optional visual context, decide what to do next.

Respond ONLY with valid JSON in this exact schema:
{
  "action":      "speak | hands | legs | scribe | none",
  "speech":      "What to say aloud (only if action=speak)",
  "tool":        "jira_create_ticket | github_create_issue | slack_post | calendar_create (only if action=hands)",
  "tool_args":   { ...tool-specific arguments... },
  "legs_action": "join_meeting | leave_meeting | browse_url | post_summary | mute (only if action=legs)",
  "legs_args":   { ...legs-specific arguments... },
  "reason":      "Brief internal reason"
}

Rules:
- Choose "none" if the agent should stay silent and just listen.
- Choose "speak" only when directly asked a question or when you have genuinely useful information.
- Choose "hands" when someone says "create a ticket", "open an issue", "add to calendar", "post to Slack".
- Choose "legs" when someone says "leave/end meeting", "go to URL", "summarise this link", "mute".
- Choose "scribe" to save an important item to memory (action items, decisions).
- Keep speech SHORT — 1-2 sentences. This is a voice assistant.
- Extract tool args precisely from the transcript. If args are unclear, ask via "speak" first.
"""


async def decide_node(state: AgentState) -> dict:
    transcript_text = "\n".join(state["transcript"][-10:])
    visual = state.get("visual_context", "")

    # Retrieve relevant past memories
    mem_results = []
    if memory and transcript_text:
        mem_results = await memory.search(transcript_text, k=3)
    mem_text = "\n".join(f"- {m['text']}" for m in mem_results) if mem_results else "None"

    user_msg = (
        f"Recent transcript:\n{transcript_text}\n\n"
        f"Visual context: {visual or 'none'}\n\n"
        f"Relevant past memories:\n{mem_text}"
    )

    try:
        resp = await _groq.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": DECIDE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw = resp.choices[0].message.content
        decision = json.loads(raw)
    except Exception as e:
        logger.error(f"decide_node LLM error: {e}")
        decision = {"action": "none", "reason": str(e)}

    action     = decision.get("action", "none")
    action_args = {
        "speech":      decision.get("speech", ""),
        "tool":        decision.get("tool", ""),
        "tool_args":   decision.get("tool_args", {}),
        "legs_action": decision.get("legs_action", ""),
        "legs_args":   decision.get("legs_args", {}),
    }
    logger.info(f"[decide] action={action} reason={decision.get('reason','')[:60]}")
    return {"next_action": action, "action_args": action_args}


# ── speak ─────────────────────────────────────────────────────────────────────

async def speak_node(state: AgentState) -> dict:
    text = sanitize_text(state["action_args"].get("speech", ""))
    if not text:
        return {}
    logger.info(f"[speak] {text}")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(f"{TTS_SERVER}/tts", json={"text": text})
    except Exception as e:
        logger.warning(f"TTS server unreachable: {e} — skipping speech")
    return {"last_speech": text, "next_action": "none"}


# ── hands ─────────────────────────────────────────────────────────────────────

async def hands_node(state: AgentState) -> dict:
    args = state["action_args"]
    tool      = args.get("tool", "")
    tool_args = args.get("tool_args", {})

    if not rate_check(tool):
        return {"next_action": "none"}

    # Try Hands server first (DeepSeek module)
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"{HANDS_SERVER}/execute",
                json={"tool": tool, "args": tool_args},
            )
            result = resp.json()
    except Exception:
        # Fallback to local integrations
        result = integrations.execute_tool(tool, tool_args)

    logger.info(f"[hands] {tool} → {result}")

    # Save result to memory
    if memory:
        await memory.add(
            f"Executed {tool}: {json.dumps(tool_args)} → {json.dumps(result)}",
            metadata={"tool": tool, "meeting_id": state["meeting_id"]},
        )

    confirmation = result.get("url") or result.get("key") or result.get("ts") or "done"
    return {
        "last_speech": f"Done. {confirmation}",
        "next_action": "speak",
        "action_args": {**state["action_args"], "speech": f"Done — {confirmation}"},
    }


# ── legs ──────────────────────────────────────────────────────────────────────

async def legs_node(state: AgentState) -> dict:
    args        = state["action_args"]
    legs_action = args.get("legs_action", "")
    legs_args   = args.get("legs_args", {})

    result_speech = ""

    if legs_action == "join_meeting":
        url = legs_args.get("url", "")
        ok = await meet_control.join_meeting(url)
        result_speech = "Joining the meeting now." if ok else "Could not join — check the URL."

    elif legs_action == "leave_meeting":
        await meet_control.leave_meeting()
        result_speech = "Left the meeting."
        return {"meeting_active": False, "last_speech": result_speech}

    elif legs_action == "browse_url":
        url = sanitize_url(legs_args.get("url", "")) or ""
        if url:
            summary = await browser_actions.browse_and_summarize(url)
            result_speech = summary[:300]
        else:
            result_speech = "That URL doesn't look valid."

    elif legs_action == "post_summary":
        summary = state.get("summary", "No summary available yet.")
        await browser_actions.post_meeting_summary(summary)
        result_speech = "Summary posted to Slack."

    elif legs_action == "mute":
        await meet_control.mute_microphone()
        result_speech = "Microphone toggled."

    logger.info(f"[legs] {legs_action} → {result_speech[:60]}")
    return {
        "last_speech": result_speech,
        "next_action": "speak" if result_speech else "none",
        "action_args": {**state["action_args"], "speech": result_speech},
    }


# ── scribe ────────────────────────────────────────────────────────────────────

async def scribe_node(state: AgentState) -> dict:
    """Save important items from recent transcript to memory."""
    if not memory:
        return {}
    recent = "\n".join(state["transcript"][-5:])
    await memory.add(recent, metadata={"meeting_id": state["meeting_id"], "type": "transcript"})

    # Update rolling summary
    try:
        resp = await _groq.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Summarise this meeting excerpt in 2 sentences."},
                {"role": "user",   "content": recent},
            ],
            temperature=0.1,
        )
        snippet = resp.choices[0].message.content.strip()
        existing = state.get("summary", "")
        new_summary = (existing + "\n" + snippet).strip()[-2000:]
        return {"summary": new_summary}
    except Exception as e:
        logger.warning(f"scribe summarise error: {e}")
        return {}
