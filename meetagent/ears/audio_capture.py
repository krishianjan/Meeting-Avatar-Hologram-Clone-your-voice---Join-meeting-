"""
Captures system audio from BlackHole loopback and feeds 3-second chunks
into an asyncio.Queue for the transcriber.

BlackHole must be set as the Mac output device (or via a multi-output device)
so the meeting audio flows through it.
"""
import asyncio
import threading
import numpy as np
from loguru import logger

try:
    import sounddevice as sd
except ImportError:
    sd = None

from meetagent.config import BLACKHOLE_DEVICE, AUDIO_SAMPLE_RATE, AUDIO_CHUNK_SECS


def find_blackhole_device() -> int | None:
    if sd is None:
        return None
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if BLACKHOLE_DEVICE.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            logger.info(f"Found BlackHole device: [{i}] {d['name']}")
            return i
    return None


class AudioCapture:
    def __init__(self, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop):
        self._queue = queue
        self._loop = loop
        self._buffer: list[np.ndarray] = []
        self._frames_per_chunk = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_SECS
        self._stream = None
        self._device_id = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status):
        if status:
            logger.warning(f"Audio status: {status}")
        self._buffer.append(indata[:, 0].copy())  # mono
        total = sum(len(b) for b in self._buffer)
        if total >= self._frames_per_chunk:
            chunk = np.concatenate(self._buffer)[:self._frames_per_chunk].astype(np.float32)
            self._buffer = []
            # Thread-safe push to asyncio queue
            asyncio.run_coroutine_threadsafe(self._queue.put(chunk), self._loop)

    def start(self) -> bool:
        if sd is None:
            logger.error("sounddevice not installed — audio capture disabled")
            return False
        self._device_id = find_blackhole_device()
        if self._device_id is None:
            logger.error(
                "BlackHole device not found. "
                "Set System Audio output to BlackHole or a Multi-Output Device."
            )
            return False
        self._stream = sd.InputStream(
            device=self._device_id,
            samplerate=AUDIO_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=1024,
            callback=self._callback,
        )
        self._stream.start()
        logger.info(f"Audio capture started on device {self._device_id}")
        return True

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            logger.info("Audio capture stopped")
