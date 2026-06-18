"""
MeetAgent tools: Jira, Slack, and multi-agent broadcast.

These are registered automatically when tool_use.enabled = true in config.
Credentials come from .env — tools degrade gracefully if not configured.
"""

import os
from typing import Any, Dict

from loguru import logger

from handlers.agent.tools.base_tool import BaseTool, ToolResult


class CreateJiraTicketTool(BaseTool):
    @property
    def name(self) -> str:
        return "create_jira_ticket"

    @property
    def description(self) -> str:
        return (
            "Create a Jira ticket for a task, bug, or action item. "
            "Use when the user says 'create a ticket', 'log this', 'add to Jira', "
            "'open an issue', or mentions any task that needs tracking."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Short ticket title"},
                "description": {"type": "string", "description": "Detailed description of the issue"},
                "priority": {
                    "type": "string",
                    "enum": ["Low", "Medium", "High", "Critical"],
                    "description": "Priority level",
                },
                "issue_type": {
                    "type": "string",
                    "description": "Task, Bug, Story, etc.",
                },
            },
            "required": ["summary"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        url = os.getenv("JIRA_URL") or os.getenv("JIRA_SERVER")
        email = os.getenv("JIRA_EMAIL")
        token = os.getenv("JIRA_API_TOKEN")
        project = os.getenv("JIRA_PROJECT_KEY", "AVATAR")
        if not all([url, email, token]):
            return ToolResult(success=False, error="Jira credentials not configured in .env")
        try:
            from jira import JIRA
            jira = JIRA(server=url, basic_auth=(email, token))
            issue = jira.create_issue(fields={
                "project": {"key": project},
                "summary": args["summary"],
                "description": args.get("description", ""),
                "issuetype": {"name": args.get("issue_type", "Task")},
                "priority": {"name": args.get("priority", "Medium")},
            })
            ticket_url = f"{url}/browse/{issue.key}"
            logger.info(f"Jira ticket created: {ticket_url}")
            return ToolResult(success=True, data={"key": issue.key, "url": ticket_url})
        except Exception as e:
            logger.error(f"Jira tool error: {e}")
            return ToolResult(success=False, error=str(e))


class PostSlackMessageTool(BaseTool):
    @property
    def name(self) -> str:
        return "post_slack_message"

    @property
    def description(self) -> str:
        return (
            "Post a message to a Slack channel. Use when the user says "
            "'post to Slack', 'notify the team', 'share this', 'send a message', "
            "or when you need to share meeting notes or summaries with the channel."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Message to post"},
                "channel": {
                    "type": "string",
                    "description": "Slack channel name or ID (defaults to SLACK_CHANNEL env var)",
                },
            },
            "required": ["text"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        token = os.getenv("SLACK_BOT_TOKEN")
        channel = args.get("channel") or os.getenv("SLACK_CHANNEL", "#general")
        if not token:
            return ToolResult(success=False, error="SLACK_BOT_TOKEN not configured in .env")
        try:
            from slack_sdk import WebClient
            client = WebClient(token=token)
            resp = client.chat_postMessage(channel=channel, text=args["text"])
            logger.info(f"Slack message posted to {channel}")
            return ToolResult(success=True, data={"channel": resp["channel"], "ts": resp["ts"]})
        except Exception as e:
            logger.error(f"Slack tool error: {e}")
            return ToolResult(success=False, error=str(e))


class AgentBroadcastTool(BaseTool):
    """
    Broadcasts an unhandled or multi-system request to all available agents.
    Posts to Slack and optionally creates a Jira ticket.
    Use when: request is unclear, no specific tool matches, or multiple systems
    should be notified so nothing falls through the cracks.
    """

    @property
    def name(self) -> str:
        return "broadcast_to_agents"

    @property
    def description(self) -> str:
        return (
            "Broadcast a request or action item to all available agents. "
            "Use when a user request doesn't match a specific tool, when multiple "
            "systems need to be notified, or to ensure an item is tracked everywhere. "
            "Posts to Slack and optionally creates a Jira ticket."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "The task, request, or action item to broadcast",
                },
                "create_jira": {
                    "type": "boolean",
                    "description": "Also create a Jira ticket for tracking (default false)",
                },
            },
            "required": ["message"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        message = args["message"]
        results: Dict[str, Any] = {}

        slack_tool = PostSlackMessageTool()
        slack_result = slack_tool.execute({"text": f"[MeetAgent] {message}"})
        results["slack"] = "sent" if slack_result.success else f"failed: {slack_result.error}"

        if args.get("create_jira"):
            jira_tool = CreateJiraTicketTool()
            jira_result = jira_tool.execute({
                "summary": message[:100],
                "description": message,
            })
            if jira_result.success:
                results["jira"] = jira_result.data.get("key")
            else:
                results["jira"] = f"failed: {jira_result.error}"

        logger.info(f"Broadcast results: {results}")
        return ToolResult(success=True, data=results)
