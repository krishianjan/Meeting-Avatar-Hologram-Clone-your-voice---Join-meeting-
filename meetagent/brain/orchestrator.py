"""
LangGraph orchestrator — wires all nodes into a continuous meeting loop.

Flow:
  listen → decide → [speak | hands | legs | scribe | (loop back to listen)]
"""
import asyncio
from loguru import logger
from langgraph.graph import StateGraph, END

from meetagent.brain.state import AgentState
from meetagent.brain import nodes
from meetagent.brain.memory_client import AgentMemory


def _router(state: AgentState) -> str:
    if not state.get("meeting_active", True):
        return END
    action = state.get("next_action", "none")
    return action if action in {"speak", "hands", "legs", "scribe"} else "listen"


def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("listen", nodes.listen_node)
    builder.add_node("decide", nodes.decide_node)
    builder.add_node("speak",  nodes.speak_node)
    builder.add_node("hands",  nodes.hands_node)
    builder.add_node("legs",   nodes.legs_node)
    builder.add_node("scribe", nodes.scribe_node)

    builder.set_entry_point("listen")
    builder.add_edge("listen", "decide")
    builder.add_conditional_edges("decide", _router, {
        "speak":  "speak",
        "hands":  "hands",
        "legs":   "legs",
        "scribe": "scribe",
        "listen": "listen",
        END:      END,
    })
    # After any action, go back to listening
    for node in ("speak", "hands", "legs", "scribe"):
        builder.add_conditional_edges(node, _router, {
            "speak":  "speak",   # hands may chain to speak for confirmation
            "listen": "listen",
            END:      END,
        })

    return builder.compile()


class MeetingOrchestrator:
    def __init__(
        self,
        transcript_queue: asyncio.Queue,
        meeting_id: str = "default",
    ):
        self._memory = AgentMemory()

        # Inject shared state into nodes module
        nodes.transcript_queue = transcript_queue
        nodes.memory           = self._memory

        self._graph = build_graph()
        self._initial_state: AgentState = {
            "meeting_id":     meeting_id,
            "transcript":     [],
            "visual_context": "",
            "pending_tasks":  [],
            "next_action":    "none",
            "action_args":    {},
            "last_speech":    "",
            "summary":        "",
            "meeting_active": True,
        }

    def update_visual_context(self, desc: str):
        self._initial_state["visual_context"] = desc

    async def run(self):
        logger.info("Orchestrator started — meeting loop running")
        state = self._initial_state
        while state.get("meeting_active", True):
            try:
                state = await self._graph.ainvoke(state)
            except Exception as e:
                logger.error(f"Orchestrator error: {e}")
                await asyncio.sleep(1)
        logger.info("Meeting ended — orchestrator stopped")
        return state
