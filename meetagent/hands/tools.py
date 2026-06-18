import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

from handlers.agent.tools.base_tool import BaseTool, ToolResult


class CreateJiraTicket(BaseTool):
    """Create a ticket in Jira."""

    @property
    def name(self) -> str:
        return "create_jira_ticket"

    @property
    def description(self) -> str:
        return "Create a new Jira ticket/issue with summary, description, and priority."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Ticket summary/title"},
                "description": {"type": "string", "description": "Detailed ticket description"},
                "priority": {
                    "type": "string",
                    "enum": ["Low", "Medium", "High", "Critical"],
                    "description": "Issue priority",
                },
                "issue_type": {
                    "type": "string",
                    "default": "Task",
                    "description": "Issue type (Task, Bug, Story, etc.)",
                },
                "assignee": {
                    "type": "string",
                    "description": "Assignee email or account ID",
                },
            },
            "required": ["summary", "description"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        url = os.getenv("JIRA_URL")
        email = os.getenv("JIRA_EMAIL")
        token = os.getenv("JIRA_API_TOKEN")
        if not all([url, email, token]):
            return ToolResult(success=False, error="Jira credentials not configured in .env")

        try:
            from jira import JIRA

            jira = JIRA(server=url, basic_auth=(email, token))
            issue_dict = {
                "project": {"key": os.getenv("JIRA_PROJECT_KEY", "AVATAR")},
                "summary": args["summary"],
                "description": args["description"],
                "issuetype": {"name": args.get("issue_type", "Task")},
                "priority": {"name": args.get("priority", "Medium")},
            }
            if args.get("assignee"):
                issue_dict["assignee"] = {"accountId": args["assignee"]}

            issue = jira.create_issue(**issue_dict)
            return ToolResult(success=True, data={
                "issue_key": issue.key,
                "issue_url": f"{url}/browse/{issue.key}",
            })
        except Exception as e:
            logger.error(f"Jira create failed: {e}")
            return ToolResult(success=False, error=str(e))


class CreateGitHubIssue(BaseTool):
    """Create a GitHub issue."""

    @property
    def name(self) -> str:
        return "create_github_issue"

    @property
    def description(self) -> str:
        return "Create a new GitHub issue in a repository."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Issue title"},
                "body": {"type": "string", "description": "Issue body/description"},
                "repo": {"type": "string", "description": "Repository in format owner/repo (default from env GITHUB_REPO)"},
                "labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of labels to apply",
                },
                "assignees": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of usernames to assign",
                },
            },
            "required": ["title", "body"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        token = os.getenv("GITHUB_TOKEN")
        if not token:
            return ToolResult(success=False, error="GITHUB_TOKEN not configured in .env")

        try:
            from github import Github

            g = Github(token)
            repo_name = args.get("repo") or os.getenv("GITHUB_REPO", "user/repo")
            repo = g.get_repo(repo_name)
            issue = repo.create_issue(
                title=args["title"],
                body=args["body"],
                labels=args.get("labels", []),
                assignees=args.get("assignees", []),
            )
            return ToolResult(success=True, data={
                "issue_number": issue.number,
                "issue_url": issue.html_url,
            })
        except Exception as e:
            logger.error(f"GitHub issue create failed: {e}")
            return ToolResult(success=False, error=str(e))


class CreateCalendarEvent(BaseTool):
    """Create a Google Calendar event."""

    @property
    def name(self) -> str:
        return "create_calendar_event"

    @property
    def description(self) -> str:
        return "Create a new event in Google Calendar."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Event title"},
                "description": {"type": "string", "description": "Event description"},
                "start_time": {"type": "string", "description": "Start time in ISO 8601 format (e.g. 2025-01-15T10:00:00)"},
                "end_time": {"type": "string", "description": "End time in ISO 8601 format"},
                "attendees": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of attendee emails",
                },
            },
            "required": ["summary", "start_time", "end_time"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        creds_path = os.getenv("GOOGLE_CALENDAR_CREDENTIALS")
        if not creds_path or not os.path.exists(creds_path):
            return ToolResult(success=False, error="GOOGLE_CALENDAR_CREDENTIALS not configured or file not found")

        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build

            SCOPES = ["https://www.googleapis.com/auth/calendar"]
            creds = None
            token_file = os.path.join(os.path.dirname(creds_path), "token_calendar.json")
            if os.path.exists(token_file):
                creds = Credentials.from_authorized_user_file(token_file, SCOPES)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(creds_path, SCOPES)
                    creds = flow.run_local_server(port=0)
                with open(token_file, "w") as f:
                    f.write(creds.to_json())

            service = build("calendar", "v3", credentials=creds)
            event_body = {
                "summary": args["summary"],
                "description": args.get("description", ""),
                "start": {"dateTime": args["start_time"], "timeZone": "UTC"},
                "end": {"dateTime": args["end_time"], "timeZone": "UTC"},
            }
            if args.get("attendees"):
                event_body["attendees"] = [{"email": e} for e in args["attendees"]]

            event = service.events().insert(calendarId="primary", body=event_body).execute()
            return ToolResult(success=True, data={
                "event_id": event["id"],
                "event_link": event.get("htmlLink", ""),
            })
        except Exception as e:
            logger.error(f"Calendar event create failed: {e}")
            return ToolResult(success=False, error=str(e))


class SendSlackMessage(BaseTool):
    """Send a message to a Slack channel."""

    @property
    def name(self) -> str:
        return "send_slack_message"

    @property
    def description(self) -> str:
        return "Send a text message to a Slack channel."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Slack channel name or ID (e.g. #general or C12345)"},
                "text": {"type": "string", "description": "Message text to send"},
                "thread_ts": {"type": "string", "description": "Optional thread timestamp to reply in thread"},
            },
            "required": ["channel", "text"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        token = os.getenv("SLACK_BOT_TOKEN")
        if not token:
            return ToolResult(success=False, error="SLACK_BOT_TOKEN not configured in .env")

        try:
            from slack_sdk import WebClient
            from slack_sdk.errors import SlackApiError

            client = WebClient(token=token)
            kwargs = {
                "channel": args["channel"],
                "text": args["text"],
            }
            if args.get("thread_ts"):
                kwargs["thread_ts"] = args["thread_ts"]

            response = client.chat_postMessage(**kwargs)
            return ToolResult(success=True, data={
                "channel": response["channel"],
                "ts": response["ts"],
                "message": response["message"]["text"],
            })
        except Exception as e:
            logger.error(f"Slack message failed: {e}")
            return ToolResult(success=False, error=str(e))


class SendEmail(BaseTool):
    """Send an email via Gmail SMTP."""

    @property
    def name(self) -> str:
        return "send_email"

    @property
    def description(self) -> str:
        return "Send an email using Gmail SMTP."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body text"},
                "cc": {"type": "string", "description": "CC email address"},
            },
            "required": ["to", "subject", "body"],
        }

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        sender = os.getenv("GMAIL_SENDER")
        password = os.getenv("GMAIL_APP_PASSWORD")
        if not all([sender, password]):
            return ToolResult(success=False, error="Gmail credentials not configured in .env")

        try:
            import smtplib
            from email.mime.text import MIMEText

            msg = MIMEText(args["body"], "plain", "utf-8")
            msg["Subject"] = args["subject"]
            msg["From"] = sender
            msg["To"] = args["to"]
            if args.get("cc"):
                msg["Cc"] = args["cc"]

            recipients = [args["to"]]
            if args.get("cc"):
                recipients.append(args["cc"])

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(sender, password)
                server.sendmail(sender, recipients, msg.as_string())

            return ToolResult(success=True, data={"to": args["to"], "subject": args["subject"]})
        except Exception as e:
            logger.error(f"Email send failed: {e}")
            return ToolResult(success=False, error=str(e))
