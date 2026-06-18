"""
MeetAgent entry point.

Usage:
    cd OpenAvatarChat
    python -m meetagent.main --meeting-url "https://meet.google.com/xxx-yyyy-zzz"
    python -m meetagent.main                    # no auto-join, just listen to BlackHole audio
"""
import asyncio
import argparse
import signal
import sys
from loguru import logger

from meetagent.ears.audio_capture import AudioCapture
from meetagent.ears.transcriber import Transcriber
from meetagent.eyes.screen_capture import ScreenCapture
from meetagent.eyes.slide_detector import SlideDetector
from meetagent.brain.orchestrator import MeetingOrchestrator
from meetagent.legs import meet_control


def parse_args():
    p = argparse.ArgumentParser(description="MeetAgent — AI meeting assistant")
    p.add_argument("--meeting-url",  default="", help="Google Meet URL to join automatically")
    p.add_argument("--meeting-id",   default="meeting_001", help="Identifier for this meeting")
    p.add_argument("--no-audio",     action="store_true", help="Disable audio capture (text-only)")
    p.add_argument("--no-vision",    action="store_true", help="Disable screen capture")
    return p.parse_args()


async def health_check():
    """Warn if DeepSeek servers aren't running — non-fatal."""
    import httpx
    from meetagent.config import TTS_SERVER, HANDS_SERVER
    for name, url in [("TTS", TTS_SERVER), ("Hands", HANDS_SERVER)]:
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                await c.get(url + "/health")
            logger.info(f"{name} server reachable at {url}")
        except Exception:
            logger.warning(f"{name} server NOT reachable at {url} — actions will use local fallback")


async def main():
    args = parse_args()

    await health_check()

    loop = asyncio.get_event_loop()
    audio_queue      = asyncio.Queue(maxsize=10)
    transcript_queue = asyncio.Queue(maxsize=100)

    # ── Ears ──────────────────────────────────────────────────────────────
    transcriber = Transcriber(audio_queue, transcript_queue)
    capture     = AudioCapture(audio_queue, loop)

    audio_started = False
    if not args.no_audio:
        audio_started = capture.start()
        if not audio_started:
            logger.warning("Audio capture disabled — running in text-only mode")

    # ── Brain ─────────────────────────────────────────────────────────────
    orchestrator = MeetingOrchestrator(transcript_queue, meeting_id=args.meeting_id)

    # ── Eyes ──────────────────────────────────────────────────────────────
    slide_detector = SlideDetector()

    async def on_visual_update(desc: str):
        if slide_detector.update(desc):
            orchestrator.update_visual_context(desc)

    screen_capture = ScreenCapture(on_visual_update)

    # ── Join meeting (optional) ───────────────────────────────────────────
    if args.meeting_url:
        logger.info(f"Joining meeting: {args.meeting_url}")
        ok = await meet_control.join_meeting(args.meeting_url)
        if not ok:
            logger.warning("Auto-join failed — continue manually in Chrome")

    # ── Graceful shutdown ─────────────────────────────────────────────────
    stop_event = asyncio.Event()

    def handle_signal():
        logger.info("Shutdown signal received")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, handle_signal)

    # ── Run all services ──────────────────────────────────────────────────
    tasks = [asyncio.create_task(orchestrator.run(), name="brain")]

    if audio_started:
        tasks.append(asyncio.create_task(transcriber.run(args.meeting_id), name="ears"))

    if not args.no_vision:
        tasks.append(asyncio.create_task(screen_capture.run(), name="eyes"))

    # Wait until meeting ends or Ctrl+C
    done, pending = await asyncio.wait(
        tasks + [asyncio.create_task(stop_event.wait(), name="stop")],
        return_when=asyncio.FIRST_COMPLETED,
    )

    # Cleanup
    for t in pending:
        t.cancel()
    capture.stop()
    await meet_control.close_browser()
    logger.info("MeetAgent shutdown complete")


if __name__ == "__main__":
    asyncio.run(main())
