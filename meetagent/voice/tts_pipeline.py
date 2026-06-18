import asyncio
import os
import struct
from pathlib import Path
from typing import AsyncGenerator, Optional

import numpy as np
from loguru import logger


class KokoroTTS:
    """Streaming Kokoro TTS wrapper for Pipecat / real-time pipelines."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        voices_path: Optional[str] = None,
        voice_profile: str = "my_voice",
        sample_rate: int = 24000,
    ):
        from kokoro_onnx import Kokoro

        self.sample_rate = sample_rate
        model_path = model_path or os.environ.get(
            "KOKORO_MODEL_PATH",
            str(Path.home() / ".kokoro" / "kokoro-v0_19.onnx"),
        )
        voices_path = voices_path or os.environ.get(
            "KOKORO_VOICES_PATH",
            str(Path.home() / ".kokoro" / "voices.json"),
        )
        self._kokoro = Kokoro(model_path, voices_path)
        self._voice = self._resolve_voice(voice_profile)
        logger.info(f"KokoroTTS ready, voice={self._voice}")

    @staticmethod
    def _resolve_voice(profile: str):
        import numpy as np
        embedding = Path(os.environ.get(
            "VOICE_PROFILE_DIR",
            str(Path(__file__).parent.parent / "data" / "voice_profiles"),
        )) / profile / "voice_embedding.npy"
        if embedding.exists():
            logger.info(f"Loading cloned voice embedding: {embedding}")
            return np.load(str(embedding))
        fallback = os.environ.get("KOKORO_VOICE", "af_bella")
        logger.warning(f"No voice embedding at {embedding}, using fallback: {fallback}")
        return fallback

    async def synthesize_stream(
        self,
        text: str,
        speed: float = 1.0,
        lang: str = "en-us",
        chunk_duration_ms: int = 50,
    ) -> AsyncGenerator[bytes, None]:
        loop = asyncio.get_event_loop()

        def _synth():
            samples, sr = self._kokoro.create(text, voice=self._voice, speed=speed, lang=lang)
            if isinstance(samples, np.ndarray) and samples.dtype != np.float32:
                samples = samples.astype(np.float32)
            pcm = (samples * 32767).astype(np.int16).tobytes()
            return pcm, sr

        pcm_bytes, sr = await loop.run_in_executor(None, _synth)

        chunk_size = int(sr * chunk_duration_ms / 1000) * 2
        offset = 0
        while offset < len(pcm_bytes):
            chunk = pcm_bytes[offset : offset + chunk_size]
            if chunk:
                yield chunk
            offset += chunk_size

    async def synthesize(self, text: str, speed: float = 1.0, lang: str = "en-us") -> np.ndarray:
        loop = asyncio.get_event_loop()

        def _synth():
            samples, sr = self._kokoro.create(text, voice=self._voice, speed=speed, lang=lang)
            if isinstance(samples, np.ndarray) and samples.dtype != np.float32:
                samples = samples.astype(np.float32)
            return samples, sr

        samples, sr = await loop.run_in_executor(None, _synth)
        return samples, sr

    def synthesize_sync(self, text: str, speed: float = 1.0, lang: str = "en-us") -> np.ndarray:
        samples, sr = self._kokoro.create(text, voice=self._voice, speed=speed, lang=lang)
        if isinstance(samples, np.ndarray) and samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        return samples, sr
