"""
MeetAgent Bridge Handler

Replaces the simple LLM handler with the meetagent Brain (LangGraph orchestrator).
Input:  HUMAN_TEXT (from GroqWhisperASR)
Output: AVATAR_TEXT (to EdgeTTS → LiteAvatar)

The Brain:
1. Maintains transcript + memory across the session
2. Decides: speak / hands / legs / scribe / none
3. Returns speech text for TTS + executes tools in background
4. Shares context across agents via memory (FAISS + SQLite)
"""
import json
import os
import re
import traceback
from typing import Dict, Optional, Set, cast
from pydantic import BaseModel, Field
from abc import ABC

from groq import Groq

from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.data_models.chat_signal_type import ChatSignalType
from chat_engine.data_models.chat_stream import StreamKey
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.data_models.chat_stream_config import ChatStreamConfig

from meetagent.legs.integrations import execute_tool, TOOL_MAP


DECIDE_SYSTEM = """You are an AI voice assistant with tool access. Given the conversation transcript and visual context, decide what to do next.

Respond ONLY with valid JSON in this exact schema:
{
  "action":      "speak | hands | legs | scribe | none",
  "speech":      "What to say aloud (only if action=speak, keep to 1-2 sentences)",
  "tool":        "jira_create_ticket | github_create_issue | slack_post | calendar_create | send_email (only if action=hands)",
  "tool_args":   { ...tool-specific arguments... },
  "legs_action": "browse_url | leave_meeting | post_summary (only if action=legs)",
  "legs_args":   { ...legs-specific arguments... },
  "reason":      "Brief internal reason"
}

Rules:
- Choose "speak" when answering questions, providing information, or initiating conversation.
- Choose "hands" when someone says "create a ticket", "open an issue", "add to calendar", "post to Slack", "send an email".
- Choose "legs" when someone says "go to URL", "summarise this link", "leave the meeting".
- Choose "scribe" to save important items to memory (action items, decisions).
- Choose "none" to stay silent.
- Keep speech SHORT — 1-2 sentences max.
- Tool args: jira_create_ticket needs "summary" (str), "description" (str, optional)
- Tool args: github_create_issue needs "title" (str), "body" (str, optional)
- Tool args: slack_post needs "channel" (str, default "general"), "text" (str)
- Tool args: calendar_create needs "title" (str), "description" (str, optional)
- Tool args: send_email needs "to" (str), "subject" (str), "body" (str)
- legs_action browse_url needs "url" (str)
"""


class MeetAgentConfig(HandlerBaseConfigModel, BaseModel):
    llm_model: str = Field(default="llama-3.1-8b-instant")
    groq_api_key: str = Field(default=os.getenv("GROQ_API_KEY", ""))
    system_prompt: str = Field(default=DECIDE_SYSTEM)
    history_length: int = Field(default=30)


class MeetAgentContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config: Optional[MeetAgentConfig] = None
        self.input_texts = ""
        self.transcript: list = []
        self.visual_context = ""
        self.last_speech = ""
        self.summary = ""
        self.memory: Optional[AgentMemory] = None
        self.groq_client: Optional[Groq] = None
        self.active_stream_keys: Set[StreamKey] = set()


class HandlerMeetAgentBridge(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(config_model=MeetAgentConfig)

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_text_entry("avatar_text"))
        inputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(type=ChatDataType.HUMAN_TEXT),
        }
        outputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs,
            outputs=outputs,
            signal_filters=[
                SignalFilterRule(ChatSignalType.STREAM_CANCEL, None, None)
            ]
        )

    def load(self, engine_config: ChatEngineConfigModel,
             handler_config: Optional[BaseModel] = None):
        if isinstance(handler_config, MeetAgentConfig):
            key = handler_config.groq_api_key or os.getenv("GROQ_API_KEY", "")
            if not key:
                logger.error("GROQ_API_KEY is required for MeetAgent bridge")
                raise ValueError("GROQ_API_KEY not configured")

    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, MeetAgentConfig):
            handler_config = MeetAgentConfig()
        ctx = MeetAgentContext(session_context.session_info.session_id)
        ctx.config = handler_config
        ctx.groq_client = Groq(api_key=handler_config.groq_api_key or os.getenv("GROQ_API_KEY"))
        try:
            from meetagent.brain.memory_client import AgentMemory
            ctx.memory = AgentMemory()
            logger.info("[meetagent] FAISS+SQLite memory initialized")
        except Exception as e:
            logger.warning(f"[meetagent] Memory not available (non-fatal): {e}")
            ctx.memory = None
        return ctx

    def start_context(self, session_context, handler_context):
        pass

    # ── Brain: decide what to do ────────────────────────────────────────────

    def _decide(self, ctx: MeetAgentContext, transcript_text: str) -> dict:
        """Call Groq LLM to decide action based on transcript + memory."""
        mem_results = []
        if ctx.memory and transcript_text:
            mem_results = ctx.memory.search_sync(transcript_text, k=3)
        mem_text = "\n".join(f"- {m['text']}" for m in mem_results) if mem_results else "None"
        visual = ctx.visual_context or "none"

        user_msg = (
            f"Recent transcript:\n{transcript_text}\n\n"
            f"Visual context: {visual}\n\n"
            f"Relevant past memories:\n{mem_text}"
        )
        try:
            resp = ctx.groq_client.chat.completions.create(
                model=ctx.config.llm_model,
                messages=[
                    {"role": "system", "content": ctx.config.system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            raw = resp.choices[0].message.content
            decision = json.loads(raw)
            logger.info(f"[meetagent] decide: action={decision.get('action','?')} "
                        f"reason={decision.get('reason','')[:60]}")
            return decision
        except Exception as e:
            logger.error(f"[meetagent] decide error: {e}")
            return {"action": "none", "speech": "", "reason": str(e)}

    # ── Brain: execute tools ───────────────────────────────────────────────

    def _execute_hands(self, tool: str, tool_args: dict) -> str:
        """Execute a hands tool and return confirmation text."""
        logger.info(f"[meetagent] hands: {tool} {json.dumps(tool_args)}")
        result = execute_tool(tool, tool_args)
        if "error" in result and result["error"]:
            logger.warning(f"[meetagent] hands error: {result['error']}")
            return f"Sorry, I couldn't do that. {result['error']}"
        confirmation = result.get("url") or result.get("key") or result.get("ts") or "done"
        return f"Done. {confirmation}"

    def _execute_legs(self, legs_action: str, legs_args: dict, ctx: MeetAgentContext) -> str:
        """Execute a legs action and return confirmation text."""
        logger.info(f"[meetagent] legs: {legs_action} {json.dumps(legs_args)}")
        if legs_action == "browse_url":
            url = legs_args.get("url", "")
            if url:
                from meetagent.legs.browser_actions import browse_and_summarize
                import asyncio
                summary = asyncio.run(browse_and_summarize(url))
                return summary[:300]
            return "That URL doesn't look valid."
        elif legs_action == "post_summary":
            summary = ctx.summary or "No summary available yet."
            result = execute_tool("slack_post", {"channel": os.getenv("SLACK_CHANNEL", "#general"), "text": summary})
            return "Summary posted to Slack." if "error" not in result else f"Could not post: {result['error']}"
        elif legs_action == "leave_meeting":
            return "Leaving the meeting."
        return f"Action {legs_action} completed."

    def _save_to_memory(self, ctx: MeetAgentContext, text: str, metadata: dict = None):
        """Save transcript to FAISS + SQLite memory."""
        if ctx.memory and text:
            try:
                ctx.memory.add_sync(text, metadata=metadata or {"type": "transcript"})
            except Exception as e:
                logger.warning(f"[meetagent] memory save error: {e}")

    # ── Main handler ───────────────────────────────────────────────────────

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_def = output_definitions.get(ChatDataType.AVATAR_TEXT).definition
        ctx = cast(MeetAgentContext, context)

        if inputs.type != ChatDataType.HUMAN_TEXT:
            return

        text = inputs.data.get_main_data()
        if text is None:
            return

        streamer = ctx.data_submitter.get_streamer(ChatDataType.AVATAR_TEXT)
        stream_key = (
            streamer.current_stream.identity.stream_key_str
            if streamer.current_stream is not None
            else None
        )
        if stream_key is None:
            stream = streamer.new_stream(
                sources=[inputs.stream_id],
                name="meetagent_bridge",
                config=ChatStreamConfig(cancelable=True),
            )
            stream_key = stream.stream_key_str

        ctx.input_texts += text
        text_end = inputs.is_last_data
        if not text_end:
            return

        chat_text = re.sub(r"<\|.*?\|>", "", ctx.input_texts)
        if len(chat_text.strip()) < 1:
            end_output = DataBundle(output_def)
            end_output.set_main_data('')
            streamer.stream_data(end_output, name="meetagent_bridge",
                                 config=ChatStreamConfig(cancelable=True), finish_stream=True)
            ctx.input_texts = ''
            return

        logger.info(f'[meetagent] input: {chat_text[:120]}')

        ctx.transcript.append(chat_text)
        if len(ctx.transcript) > 30:
            ctx.transcript = ctx.transcript[-30:]
        recent_text = "\n".join(ctx.transcript[-10:])

        decision = self._decide(ctx, recent_text)
        action = decision.get("action", "none")
        speech = decision.get("speech", "")
            
        if stream_key:
            ctx.active_stream_keys.add(stream_key)

        response_text = ""

        try:
            if action == "speak":
                response_text = speech

            elif action == "hands":
                tool = decision.get("tool", "")
                tool_args = decision.get("tool_args", {})
                if tool:
                    confirmation = self._execute_hands(tool, tool_args)
                    response_text = confirmation
                    ctx.last_speech = confirmation
                    self._save_to_memory(
                        ctx,
                        f"Executed {tool}: {json.dumps(tool_args)} -> {confirmation}",
                        metadata={"tool": tool, "action": "hands"},
                    )

            elif action == "legs":
                legs_action = decision.get("legs_action", "")
                legs_args = decision.get("legs_args", {})
                if legs_action:
                    confirmation = self._execute_legs(legs_action, legs_args, ctx)
                    response_text = confirmation
                    ctx.last_speech = confirmation
                    self._save_to_memory(
                        ctx,
                        f"Executed legs {legs_action}: {json.dumps(legs_args)} -> {confirmation}",
                        metadata={"legs_action": legs_action, "action": "legs"},
                    )

            elif action == "scribe":
                self._save_to_memory(ctx, chat_text, metadata={"type": "transcript"})
                try:
                    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
                    resp = client.chat.completions.create(
                        model=ctx.config.llm_model,
                        messages=[
                            {"role": "system", "content": "Summarise this meeting excerpt in 2 sentences."},
                            {"role": "user", "content": chat_text},
                        ],
                        temperature=0.1,
                    )
                    snippet = resp.choices[0].message.content.strip()
                    ctx.summary = (ctx.summary + "\n" + snippet).strip()[-2000:]
                except Exception as e:
                    logger.warning(f"[meetagent] scribe summarize error: {e}")
                response_text = ""

            elif action == "none":
                response_text = ""

            if not response_text and action != "none":
                response_text = speech or ""

            logger.info(f'[meetagent] response: {response_text[:120] if response_text else "(silent)"}')

            if response_text:
                output = DataBundle(output_def)
                output.set_main_data(response_text)
                streamer.stream_data(output)

            ctx.last_speech = response_text
            self._save_to_memory(ctx, chat_text, metadata={"type": "transcript", "action": action})

        except Exception as e:
            logger.error(f"[meetagent] error: {e}\n{traceback.format_exc()}")
            error_output = DataBundle(output_def)
            error_output.set_main_data(f"Error: {str(e)}")
            streamer.stream_data(error_output)

        ctx.input_texts = ''
        if stream_key:
            ctx.active_stream_keys.discard(stream_key)
        end_output = DataBundle(output_def)
        end_output.set_main_data('')
        streamer.stream_data(end_output, finish_stream=True)

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        ctx = cast(MeetAgentContext, context)
        if signal.type == ChatSignalType.STREAM_CANCEL and signal.related_stream:
            stream_key = signal.related_stream.stream_key_str
            if stream_key and stream_key in ctx.active_stream_keys:
                ctx.active_stream_keys.discard(stream_key)

    def destroy_context(self, context: HandlerContext):
        ctx = cast(MeetAgentContext, context)
        if ctx.memory:
            try:
                ctx.memory.close()
            except Exception:
                pass
            ctx.memory = None
        ctx.groq_client = None
