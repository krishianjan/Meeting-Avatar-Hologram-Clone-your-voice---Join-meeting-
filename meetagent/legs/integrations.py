"""
Jira, GitHub, Slack, Google Calendar — all stubbed but fully wired.
Add your tokens to .env and they work immediately.
"""
import json
from datetime import datetime, timedelta
from loguru import logger

from meetagent.config import (
    JIRA_SERVER, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY,
    GITHUB_TOKEN, GITHUB_REPO,
    SLACK_BOT_TOKEN, SLACK_CHANNEL,
    GOOGLE_CREDENTIALS,
)


# ── Jira ──────────────────────────────────────────────────────────────────────

def create_jira_ticket(summary: str, description: str = "", issue_type: str = "Task") -> dict:
    if not JIRA_SERVER:
        return {"error": "JIRA_SERVER not configured"}
    try:
        from jira import JIRA
        jira = JIRA(server=JIRA_SERVER, basic_auth=(JIRA_EMAIL, JIRA_API_TOKEN))
        issue = jira.create_issue(fields={
            "project":     {"key": JIRA_PROJECT_KEY},
            "summary":     summary,
            "description": description,
            "issuetype":   {"name": issue_type},
        })
        url = f"{JIRA_SERVER}/browse/{issue.key}"
        logger.info(f"Jira ticket created: {url}")
        return {"key": issue.key, "url": url}
    except Exception as e:
        logger.error(f"Jira error: {e}")
        return {"error": str(e)}


# ── GitHub ────────────────────────────────────────────────────────────────────

def create_github_issue(title: str, body: str = "", labels: list[str] | None = None) -> dict:
    if not GITHUB_TOKEN:
        return {"error": "GITHUB_TOKEN not configured"}
    try:
        from github import Github
        g = Github(GITHUB_TOKEN)
        repo = g.get_repo(GITHUB_REPO)
        issue = repo.create_issue(
            title=title,
            body=body,
            labels=labels or [],
        )
        logger.info(f"GitHub issue created: {issue.html_url}")
        return {"number": issue.number, "url": issue.html_url}
    except Exception as e:
        logger.error(f"GitHub error: {e}")
        return {"error": str(e)}


# ── Slack ─────────────────────────────────────────────────────────────────────

def post_to_slack(text: str, channel: str | None = None) -> dict:
    if not SLACK_BOT_TOKEN:
        return {"error": "SLACK_BOT_TOKEN not configured"}
    try:
        from slack_sdk import WebClient
        client = WebClient(token=SLACK_BOT_TOKEN)
        resp = client.chat_postMessage(
            channel=channel or SLACK_CHANNEL,
            text=text,
        )
        logger.info(f"Slack message sent to {channel or SLACK_CHANNEL}")
        return {"ts": resp["ts"], "channel": resp["channel"]}
    except Exception as e:
        logger.error(f"Slack error: {e}")
        return {"error": str(e)}


# ── Google Calendar ───────────────────────────────────────────────────────────

def create_calendar_event(
    title: str,
    description: str = "",
    start_minutes_from_now: int = 60,
    duration_minutes: int = 30,
    attendees: list[str] | None = None,
) -> dict:
    if not GOOGLE_CREDENTIALS:
        return {"error": "GOOGLE_APPLICATION_CREDENTIALS not configured"}
    try:
        from googleapiclient.discovery import build
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            GOOGLE_CREDENTIALS,
            scopes=["https://www.googleapis.com/auth/calendar"],
        )
        service = build("calendar", "v3", credentials=creds)
        start = datetime.utcnow() + timedelta(minutes=start_minutes_from_now)
        end   = start + timedelta(minutes=duration_minutes)

        event = {
            "summary": title,
            "description": description,
            "start": {"dateTime": start.isoformat() + "Z"},
            "end":   {"dateTime": end.isoformat() + "Z"},
            "attendees": [{"email": e} for e in (attendees or [])],
        }
        created = service.events().insert(calendarId="primary", body=event).execute()
        logger.info(f"Calendar event created: {created.get('htmlLink')}")
        return {"id": created["id"], "url": created.get("htmlLink", "")}
    except Exception as e:
        logger.error(f"Calendar error: {e}")
        return {"error": str(e)}


# ── Dispatcher ────────────────────────────────────────────────────────────────

TOOL_MAP = {
    "jira_create_ticket":  create_jira_ticket,
    "github_create_issue": create_github_issue,
    "slack_post":          post_to_slack,
    "calendar_create":     create_calendar_event,
}


def execute_tool(tool_name: str, args: dict) -> dict:
    fn = TOOL_MAP.get(tool_name)
    if fn is None:
        return {"error": f"Unknown tool: {tool_name}"}
    return fn(**args)
