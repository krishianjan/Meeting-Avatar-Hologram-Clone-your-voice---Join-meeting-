"""
Consumes audio chunks from AudioCapture, sends to Groq Whisper,
maintains a rolling transcript buffer, persists to SQLite,
and emits utterance lines into the Brain's transcript_queue.
"""
import asyncio
import io
import wave
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger
from groq import AsyncGroq

from meetagent.config import (
    GROQ_API_KEY, WHISPER_MODEL, AUDIO_SAMPLE_RATE, MEMORY_DB_PATH
)

ROLLING_WINDOW = 600   # seconds of transcript kept in memory


class Transcriber:
    def __init__(self, audio_queue: asyncio.Queue, transcript_queue: asyncio.Queue):
        self._audio_q = audio_queue
        self._transcript_q = transcript_queue
        self._client = AsyncGroq(api_key=GROQ_API_KEY)
        self._rolling: list[dict] = []          # {"ts": datetime, "text": str}
        self._db = self._init_db()

    def _init_db(self) -> sqlite3.Connection:
        Path(MEMORY_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(MEMORY_DB_PATH, check_same_thread=False)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transcripts (
                id        INTEGER PRIMARY KEY,
                meeting_id TEXT,
                text      TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        return conn

    @staticmethod
    def _to_wav_bytes(audio: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE) -> bytes:
        pcm = (audio * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    async def _transcribe_chunk(self, audio: np.ndarray) -> str | None:
        # Skip near-silent chunks (RMS < 0.005) to avoid wasting Groq quota
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.005:
            return None
        wav_bytes = self._to_wav_bytes(audio)
        try:
            result = await self._client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=("audio.wav", wav_bytes, "audio/wav"),
                language="en",
                response_format="text",
            )
            text = result.strip() if isinstance(result, str) else result.text.strip()
            return text if text else None
        except Exception as e:
            logger.warning(f"Whisper error: {e}")
            return None

    def _prune_rolling(self):
        cutoff = datetime.now().timestamp() - ROLLING_WINDOW
        self._rolling = [r for r in self._rolling if r["ts"].timestamp() > cutoff]

    def save_utterance(self, text: str, meeting_id: str = ""):
        self._db.execute(
            "INSERT INTO transcripts (meeting_id, text) VALUES (?, ?)",
            (meeting_id, text),
        )
        self._db.commit()

    def get_recent_transcript(self, n: int = 20) -> list[str]:
        return [r["text"] for r in self._rolling[-n:]]

    async def run(self, meeting_id: str = ""):
        logger.info("Transcriber running — listening for audio chunks")
        while True:
            audio = await self._audio_q.get()
            text = await self._transcribe_chunk(audio)
            if text:
                logger.info(f"[Transcript] {text}")
                entry = {"ts": datetime.now(), "text": text}
                self._rolling.append(entry)
                self._prune_rolling()
                self.save_utterance(text, meeting_id)
                await self._transcript_q.put(text)
