import base64
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

from meetagent.voice.clone import VOICE_PROFILE_DIR

app = FastAPI(title="MeetAgent TTS")

_synthesizer = None
_voice_embedding = None


def get_synthesizer():
    global _synthesizer
    if _synthesizer is None:
        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            raise RuntimeError("kokoro-onnx not installed")
        model_path = os.environ.get("KOKORO_MODEL_PATH", "kokoro-v0_19.onnx")
        voices_path = os.environ.get("KOKORO_VOICES_PATH", "voices.json")
        if not os.path.exists(model_path):
            model_path = str(Path.home() / ".kokoro" / "kokoro-v0_19.onnx")
        _synthesizer = Kokoro(model_path, voices_path)
    return _synthesizer


def get_voice_embedding():
    global _voice_embedding
    if _voice_embedding is None:
        profile = os.environ.get("VOICE_PROFILE", "my_voice")
        embedding_path = os.path.join(VOICE_PROFILE_DIR, profile, "voice_embedding.npy")
        if os.path.exists(embedding_path):
            _voice_embedding = np.load(embedding_path)
            logger.info(f"Using voice embedding: {embedding_path} ({_voice_embedding.shape})")
        else:
            fallback = os.environ.get("KOKORO_VOICE", "af_bella")
            logger.warning(f"No embedding at {embedding_path}, using fallback voice: {fallback}")
            return fallback
    return _voice_embedding


class TTSRequest(BaseModel):
    text: str
    stream: bool = False
    voice: Optional[str] = None
    speed: float = 1.0
    lang: str = "en-us"


class TTSResponse(BaseModel):
    success: bool
    duration_ms: float = 0


@app.post("/tts")
async def synthesize_speech(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    voice = req.voice or get_voice_embedding()
    start = time.time()

    samples, sample_rate = get_synthesizer().create(
        req.text, voice=voice, speed=req.speed, lang=req.lang
    )

    if isinstance(samples, np.ndarray):
        samples = samples.astype(np.float32)

    elapsed = (time.time() - start) * 1000

    if req.stream:
        pcm_bytes = (samples * 32767).astype(np.int16).tobytes()

        def generate():
            chunk_size = int(sample_rate * 0.05)
            offset = 0
            while offset < len(pcm_bytes):
                chunk = pcm_bytes[offset : offset + chunk_size]
                if chunk:
                    yield chunk
                offset += chunk_size

        return StreamingResponse(
            generate(),
            media_type="audio/L16",
            headers={
                "X-Sample-Rate": str(sample_rate),
                "X-Channels": "1",
            },
        )

    pcm_bytes = (samples * 32767).astype(np.int16).tobytes()
    return {
        "success": True,
        "audio_base64": base64.b64encode(pcm_bytes).decode(),
        "sample_rate": sample_rate,
        "duration_ms": round(elapsed, 1),
    }


@app.get("/tts/voices")
async def list_voices():
    profiles = []
    if os.path.exists(VOICE_PROFILE_DIR):
        for name in os.listdir(VOICE_PROFILE_DIR):
            emb = os.path.join(VOICE_PROFILE_DIR, name, "voice_embedding.npy")
            wav = os.path.join(VOICE_PROFILE_DIR, name, "voice_sample.wav")
            if os.path.exists(emb):
                profiles.append({
                    "name": name,
                    "embedding": emb,
                    "sample": wav if os.path.exists(wav) else None,
                })
    return {"cloned_voices": profiles, "fallback": os.environ.get("KOKORO_VOICE", "af_bella")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
