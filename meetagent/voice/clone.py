import argparse
import os
import time
import wave
from pathlib import Path

import numpy as np
from loguru import logger


VOICE_PROFILE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "voice_profiles")
os.makedirs(VOICE_PROFILE_DIR, exist_ok=True)


def record_audio(output_path: str, duration: int = 5, sample_rate: int = 16000) -> str:
    try:
        import sounddevice as sd
    except ImportError:
        logger.error("sounddevice not installed. Run: pip install sounddevice")
        raise

    logger.info(f"Recording {duration}s of audio... Speak now.")
    for i in range(3, 0, -1):
        logger.info(f"{i}...")
        time.sleep(1)

    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype=np.int16)
    sd.wait()

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(recording.tobytes())

    logger.info(f"Saved voice sample to {output_path}")
    return output_path


def extract_embedding(wav_path: str, output_embedding: str) -> str:
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
    except ImportError:
        logger.error("resemblyzer not installed. Run: pip install resemblyzer")
        raise

    logger.info(f"Extracting speaker embedding from {wav_path}...")
    encoder = VoiceEncoder()
    wav = preprocess_wav(wav_path)
    embed = encoder.embed_utterance(wav)
    voice_style = np.tile(embed, (511, 1, 1)).astype(np.float32)
    np.save(output_embedding, voice_style)
    logger.info(f"Voice embedding saved to {output_embedding} (shape: {voice_style.shape})")
    return output_embedding


def main():
    parser = argparse.ArgumentParser(description="Clone your voice using Kokoro ONNX + Resemblyzer")
    parser.add_argument("--record-duration", type=int, default=5, help="Recording duration in seconds")
    parser.add_argument("--input-wav", type=str, default=None, help="Path to existing WAV file (skip recording)")
    parser.add_argument("--output-embedding", type=str, default=None, help="Output embedding path (.npy)")
    parser.add_argument("--voice-name", type=str, default="my_voice", help="Name for this voice profile")
    args = parser.parse_args()

    voice_dir = os.path.join(VOICE_PROFILE_DIR, args.voice_name)
    os.makedirs(voice_dir, exist_ok=True)

    if args.input_wav:
        wav_path = args.input_wav
    else:
        wav_path = os.path.join(voice_dir, "voice_sample.wav")
        record_audio(wav_path, duration=args.record_duration)

    embedding_path = args.output_embedding or os.path.join(voice_dir, "voice_embedding.npy")
    extract_embedding(wav_path, embedding_path)

    logger.info(f"Voice profile ready at {voice_dir}")
    logger.info(f"  Sample: {wav_path}")
    logger.info(f"  Embedding: {embedding_path}")
    logger.info("\nTo use with TTS server:")
    logger.info(f"  export VOICE_PROFILE={args.voice_name}")
    logger.info("Then start the TTS server.")


if __name__ == "__main__":
    main()
