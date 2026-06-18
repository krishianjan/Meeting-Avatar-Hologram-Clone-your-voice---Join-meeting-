import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel

# Ensure src/ is on path so handlers module is resolvable when running standalone
_src = str(Path(__file__).resolve().parent.parent.parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from handlers.agent.tools.tool_registry import ToolRegistry
from handlers.agent.tools.base_tool import ToolResult
from meetagent.hands.tools import (
    CreateJiraTicket,
    CreateGitHubIssue,
    CreateCalendarEvent,
    SendSlackMessage,
    SendEmail,
)

app = FastAPI(title="MeetAgent Hands")

_registry = ToolRegistry()
_registry.register(CreateJiraTicket())
_registry.register(CreateGitHubIssue())
_registry.register(CreateCalendarEvent())
_registry.register(SendSlackMessage())
_registry.register(SendEmail())


class ExecuteRequest(BaseModel):
    tool: str
    args: Dict[str, Any] = {}


class ExecuteResponse(BaseModel):
    success: bool
    result: Any = None
    error: Optional[str] = None


@app.get("/tools")
async def list_tools():
    schemas = _registry.get_schemas()
    return {
        "tools": [
            {
                "name": s["function"]["name"],
                "description": s["function"]["description"],
                "parameters": s["function"]["parameters"],
            }
            for s in schemas
        ]
    }


@app.post("/execute", response_model=ExecuteResponse)
async def execute_tool(req: ExecuteRequest):
    logger.info(f"Hands execute: tool={req.tool}, args={req.args}")
    result = _registry.execute(req.tool, req.args)
    if not result.success:
        return ExecuteResponse(success=False, error=result.error)
    return ExecuteResponse(success=True, result=result.data)


@app.get("/health")
async def health():
    return {"status": "ok", "tools": _registry.tool_names}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("HANDS_PORT", "8766"))
    uvicorn.run(app, host="0.0.0.0", port=port)
