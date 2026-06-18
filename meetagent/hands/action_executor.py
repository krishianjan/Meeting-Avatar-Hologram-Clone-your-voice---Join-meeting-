from typing import Any, Dict, Optional

from loguru import logger

from handlers.agent.tools.base_tool import ToolResult
from handlers.agent.tools.tool_registry import ToolRegistry


def execute_action(state: dict, registry: Optional[ToolRegistry] = None) -> dict:
    """LangGraph-compatible node: reads state['pending_action'] and executes tool.

    State contract:
        state['pending_action'] = {
            'tool': 'create_jira_ticket',
            'args': {'summary': '...', 'description': '...'}
        }

    Returns updated state with:
        state['action_result'] = ToolResult dict
    """
    if registry is None:
        from meetagent.hands.server import _registry as server_registry
        registry = server_registry

    pending = state.get("pending_action")
    if not pending:
        state["action_result"] = ToolResult(
            success=False, error="No pending_action in state"
        ).to_content_str()
        return state

    tool_name = pending.get("tool")
    args = pending.get("args", {})

    logger.info(f"ActionExecutor: executing tool={tool_name}")
    result = registry.execute(tool_name, args)
    state["action_result"] = result.to_content_str()
    state["pending_action"] = None
    return state
