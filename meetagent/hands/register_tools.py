"""Helper to register all business tools into the main chat engine ToolRegistry.

Call this during agent initialization to make business tools available
to the LLM via function calling.

Usage:
    from meetagent.hands.register_tools import register_business_tools
    register_business_tools(registry)
"""

from handlers.agent.tools.tool_registry import ToolRegistry
from meetagent.hands.tools import (
    CreateJiraTicket,
    CreateGitHubIssue,
    CreateCalendarEvent,
    SendSlackMessage,
    SendEmail,
)


def register_business_tools(registry: ToolRegistry) -> None:
    registry.register(CreateJiraTicket())
    registry.register(CreateGitHubIssue())
    registry.register(CreateCalendarEvent())
    registry.register(SendSlackMessage())
    registry.register(SendEmail())
