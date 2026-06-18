"""
MeetAgent Dashboard — Gradio UI for testing all components.
Run: python -m meetagent.ui.dashboard
"""
import os, sys, json, io, wave, base64, threading, time, asyncio
from pathlib import Path
import numpy as np
import gradio as gr
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from meetagent.config import GROQ_API_KEY, TTS_SERVER, HANDS_SERVER, LLM_MODEL
from meetagent.voice.clone import VOICE_PROFILE_DIR, record_audio, extract_embedding
from meetagent.legs import integrations
from meetagent.hands.server import app as hands_app
from meetagent.hands.tools import (
    CreateJiraTicket, CreateGitHubIssue, CreateCalendarEvent,
    SendSlackMessage, SendEmail,
)
from handlers.agent.tools.tool_registry import ToolRegistry

_registry = ToolRegistry()
_registry.register(CreateJiraTicket())
_registry.register(CreateGitHubIssue())
_registry.register(CreateCalendarEvent())
_registry.register(SendSlackMessage())
_registry.register(SendEmail())

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()

def _run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()

# ── Voice ──────────────────────────────────────────────────────────────────

def list_voice_profiles():
    profiles = []
    if os.path.exists(VOICE_PROFILE_DIR):
        for name in sorted(os.listdir(VOICE_PROFILE_DIR)):
            emb = os.path.join(VOICE_PROFILE_DIR, name, "voice_embedding.npy")
            wav = os.path.join(VOICE_PROFILE_DIR, name, "voice_sample.wav")
            if os.path.exists(emb):
                profiles.append({"name": name, "embedding": emb, "sample": wav if os.path.exists(wav) else None})
    return profiles

def do_clone_voice(duration, voice_name):
    voice_dir = os.path.join(VOICE_PROFILE_DIR, voice_name)
    os.makedirs(voice_dir, exist_ok=True)
    wav_path = os.path.join(voice_dir, "voice_sample.wav")
    try:
        record_audio(wav_path, duration=duration)
    except Exception as e:
        return f"Recording failed: {e}", None, gr.update(choices=[])
    emb_path = os.path.join(voice_dir, "voice_embedding.npy")
    try:
        extract_embedding(wav_path, emb_path)
    except Exception as e:
        return f"Embedding failed: {e}", None, gr.update(choices=[])
    profiles = list_voice_profiles()
    return f"Voice '{voice_name}' ready", wav_path, gr.update(choices=[p["name"] for p in profiles])

def play_voice_sample(voice_name):
    for p in list_voice_profiles():
        if p["name"] == voice_name and p.get("sample"):
            return p["sample"]
    return None

def refresh_voices():
    return gr.update(choices=[p["name"] for p in list_voice_profiles()])

def do_tts(text, voice_name, speed):
    voice = voice_name or os.environ.get("KOKORO_VOICE", "af_bella")
    if voice in [p["name"] for p in list_voice_profiles()]:
        emb_path = os.path.join(VOICE_PROFILE_DIR, voice, "voice_embedding.npy")
        if os.path.exists(emb_path):
            voice = np.load(emb_path)
    try:
        from kokoro_onnx import Kokoro
        model_path = os.environ.get("KOKORO_MODEL_PATH", "kokoro-v0_19.onnx")
        voices_path = os.environ.get("KOKORO_VOICES_PATH", "voices.json")
        if not os.path.exists(model_path):
            model_path = str(Path.home() / ".kokoro" / "kokoro-v0_19.onnx")
        kokoro = Kokoro(model_path, voices_path)
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((samples * 32767).astype(np.int16).tobytes())
        return (sr, buf.getvalue())
    except Exception as e:
        return f"TTS error: {e}"

# ── Hands ──────────────────────────────────────────────────────────────────

def list_available_tools():
    return [t for t in _registry.tool_names]

def do_execute_tool(tool_name, args_json):
    try:
        args = json.loads(args_json) if args_json.strip() else {}
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"
    result = _registry.execute(tool_name, args)
    return json.dumps({"success": result.success, "result": result.data, "error": result.error}, indent=2)

# ── Agent ──────────────────────────────────────────────────────────────────

def do_agent_simulate(transcript_lines, llm_model):
    from meetagent.brain.memory_client import AgentMemory
    from meetagent.brain.state import AgentState
    from meetagent.brain.nodes import listen_node, decide_node, speak_node, hands_node, legs_node, scribe_node

    lines = [l.strip() for l in transcript_lines.strip().split("\n") if l.strip()]
    if not lines:
        return "No transcript lines provided.", "", "", ""

    memory = AgentMemory()
    state: AgentState = {
        "meeting_id": "sim_001",
        "transcript": [],
        "visual_context": "",
        "pending_tasks": [],
        "next_action": "none",
        "action_args": {},
        "last_speech": "",
        "summary": "",
        "meeting_active": False,
    }

    log = []
    for line in lines:
        state["transcript"] = (state["transcript"] + [line])[-30:]
        try:
            decision = _run_async(decide_node(state))
        except Exception as e:
            log.append(f"[ERROR] decide: {e}")
            continue
        action = decision.get("next_action", "none")
        state["action_args"] = decision.get("action_args", {})
        log.append(f"[DECIDE] action={action} reason={decision.get('action_args',{}).get('speech','')[:80]}")
        if action == "speak" and state["action_args"].get("speech"):
            log.append(f"[SPEAK] \"{state['action_args']['speech'][:120]}\"")
        elif action == "hands":
            tool = state["action_args"].get("tool", "")
            result = _registry.execute(tool, state["action_args"].get("tool_args", {}))
            log.append(f"[HANDS] {tool} -> success={result.success}")
            if result.data:
                log.append(f"        {json.dumps(result.data)}")
        elif action == "legs":
            log.append(f"[LEGS] {state['action_args'].get('legs_action','')}")
        elif action == "scribe":
            memory.add(f"Transcript: {line}", metadata={"meeting_id": "sim_001"})
            log.append(f"[SCRIBE] saved to memory")

    memory_summary = ""
    try:
        results = memory.search(transcript_lines[:100], k=3)
        if results:
            memory_summary = "\n".join([f"- {r['text'][:100]}" for r in results])
    except Exception:
        pass

    return "\n".join(log), state.get("summary", ""), memory_summary, json.dumps(state, indent=2, default=str)

# ── Env ────────────────────────────────────────────────────────────────────

def read_env_file():
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        return env_path.read_text()
    return ""

def save_env_file(content):
    env_path = Path(__file__).parent.parent / ".env"
    env_path.write_text(content)
    os.chdir(Path(__file__).parent.parent)
    return "Saved. Restart servers to apply."

# ── Build UI ───────────────────────────────────────────────────────────────

with gr.Blocks(title="MeetAgent Dashboard", theme=gr.themes.Soft()) as dashboard:
    gr.Markdown("# MeetAgent Dashboard")

    with gr.Tabs():
        # ── Tab 1: Voice Clone ──────────────────────────────────────────────
        with gr.Tab("Voice Clone"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Record & Clone")
                    clone_name = gr.Textbox(label="Voice name", value="my_voice")
                    clone_duration = gr.Slider(3, 15, value=5, step=1, label="Duration (s)")
                    clone_btn = gr.Button("Record & Clone", variant="primary")
                    clone_status = gr.Textbox(label="Status")
                with gr.Column(scale=1):
                    gr.Markdown("### Saved Voices")
                    voice_list = gr.Dropdown(label="Select voice", choices=[], interactive=True)
                    refresh_btn = gr.Button("Refresh")
                    play_btn = gr.Button("Play Sample")
                    play_output = gr.Audio(label="Sample", type="numpy")

            clone_btn.click(do_clone_voice, [clone_duration, clone_name], [clone_status, play_output, voice_list])
            refresh_btn.click(refresh_voices, None, voice_list)
            play_btn.click(play_voice_sample, voice_list, play_output)

        # ── Tab 2: TTS Test ─────────────────────────────────────────────────
        with gr.Tab("TTS Test"):
            with gr.Row():
                with gr.Column():
                    tts_text = gr.Textbox(label="Text to speak", lines=3, placeholder="Type something...")
                    tts_voice = gr.Dropdown(label="Voice profile", choices=[p["name"] for p in list_voice_profiles()])
                    tts_speed = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Speed")
                    tts_btn = gr.Button("Speak", variant="primary")
                with gr.Column():
                    tts_output = gr.Audio(label="Audio output", type="numpy")

            dashboard.load(refresh_voices, None, tts_voice)
            tts_btn.click(do_tts, [tts_text, tts_voice, tts_speed], tts_output)

        # ── Tab 3: Hands Tools ─────────────────────────────────────────────
        with gr.Tab("Hands Tools"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Execute Tool")
                    tool_selector = gr.Dropdown(label="Tool", choices=list_available_tools())
                    tool_args = gr.Textbox(label="Arguments (JSON)", lines=4, placeholder='{"summary": "Fix login bug", "description": "..."}')
                    exec_btn = gr.Button("Execute", variant="primary")
                with gr.Column(scale=1):
                    gr.Markdown("### Result")
                    tool_result = gr.Code(label="Output", language="json")
            exec_btn.click(do_execute_tool, [tool_selector, tool_args], tool_result)

        # ── Tab 4: Agent Simulator ─────────────────────────────────────────
        with gr.Tab("Agent Simulator"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Transcript Input")
                    sim_lines = gr.Textbox(
                        label="One utterance per line",
                        lines=8,
                        placeholder="create a GitHub issue for the login bug\nsend a slack message saying meeting starting soon\nwhats the weather like?\nleave the meeting",
                    )
                    sim_model = gr.Textbox(label="LLM model", value=LLM_MODEL)
                    sim_btn = gr.Button("Run Agent", variant="primary")
                    sim_state_json = gr.JSON(label="Final State")
                with gr.Column(scale=2):
                    sim_log = gr.Textbox(label="Agent Log", lines=15)
                    sim_summary = gr.Textbox(label="Meeting Summary")
                    sim_memory = gr.Textbox(label="Memory Search Results")
            sim_btn.click(do_agent_simulate, [sim_lines, sim_model], [sim_log, sim_summary, sim_memory, sim_state_json])

        # ── Tab 5: Avatar ──────────────────────────────────────────────────
        with gr.Tab("Avatar"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### Live Avatar (Phase 1)")
                    avatar_status = gr.Textbox(label="Server Status")
                    refresh_avatar_btn = gr.Button("Refresh")
                    gr.HTML("""
                    <div style="text-align:center;padding:20px">
                        <a href="https://localhost:8282" target="_blank" style="font-size:20px;font-weight:bold;color:#fff;background:#6366f1;padding:12px 32px;border-radius:8px;text-decoration:none;display:inline-block">
                            Open Avatar → https://localhost:8282
                        </a>
                    </div>
                    """)
                    gr.Markdown("""
                    **How it works:**
                    1. Avatar server must be running (`bash run.sh`)
                    2. Click the button above or go to **https://localhost:8282**
                    3. First time: Chrome shows SSL warning → click page & type `thisisunsafe`
                    4. Click the purple mic button → speak → avatar lip-syncs
                    """)
                    avatar_iframe = gr.HTML("""
                    <iframe src="https://localhost:8282" width="100%" height="600" style="border:1px solid #ddd;border-radius:8px"></iframe>
                    """)
                with gr.Column(scale=1):
                    gr.Markdown("### Quick Actions")
                    start_avatar_btn = gr.Button("Start Avatar Server", variant="secondary")
                    avatar_log = gr.Textbox(label="Server Log", lines=10)

            import urllib.request, ssl, subprocess, threading

            def check_avatar():
                try:
                    ctx = ssl._create_unverified_context()
                    urllib.request.urlopen("https://localhost:8282", timeout=2, context=ctx)
                    return "Online — https://localhost:8282"
                except Exception:
                    return "Offline — run with Start button below"

            def start_avatar():
                def run():
                    proc = subprocess.Popen(
                        ["bash", "run.sh"],
                        cwd=Path(__file__).parent.parent,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    )
                    for line in iter(proc.stdout.readline, b""):
                        pass
                threading.Thread(target=run, daemon=True).start()
                return "Starting... wait ~40s for model load"

            refresh_avatar_btn.click(fn=check_avatar, outputs=avatar_status)
            start_avatar_btn.click(fn=start_avatar, outputs=avatar_log)
            dashboard.load(fn=check_avatar, outputs=avatar_status)

        # ── Tab 6: Configuration ───────────────────────────────────────────
        with gr.Tab("Configuration"):
            gr.Markdown("### .env File")
            env_editor = gr.Code(label=".env", language="shell", value=read_env_file(), lines=30)
            env_save = gr.Button("Save .env")
            env_status = gr.Textbox(label="Status")
            env_save.click(save_env_file, env_editor, env_status)

    gr.Markdown("---\n*MeetAgent v0.1 — TTS :8765 | Hands :8766*")


if __name__ == "__main__":
    port = int(os.environ.get("DASHBOARD_PORT", "7860"))
    print(f"Dashboard: http://localhost:{port}")
    dashboard.launch(server_port=port, share=False, inbrowser=True)
