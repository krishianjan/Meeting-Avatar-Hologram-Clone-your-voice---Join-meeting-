from typing import TypedDict, List, Dict, Any


class AgentState(TypedDict):
    meeting_id:     str
    transcript:     List[str]       # rolling utterances (last N lines)
    visual_context: str             # latest Gemini vision description
    pending_tasks:  List[Dict]      # queued tool calls
    next_action:    str             # speak | hands | legs | scribe | none
    action_args:    Dict[str, Any]  # args for the chosen action
    last_speech:    str             # what the agent last said
    summary:        str             # running meeting summary
    meeting_active: bool
