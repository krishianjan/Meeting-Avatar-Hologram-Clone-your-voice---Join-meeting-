import os
import time
from pathlib import Path
from typing import Dict, Optional, cast

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field
from abc import ABC

from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from engine_utils.directory_info import DirectoryInfo


class KokoroTTSConfig(HandlerBaseConfigModel, BaseModel):
    voice: str = Field(default="af_bella", description="Voice name or path to cloned embedding")
    voice_profile: str = Field(default="my_voice", description="Voice profile name in data/voice_profiles/")
    sample_rate: int = Field(default=24000)
    speed: float = Field(default=1.0, description="Speech speed multiplier")
    lang: str = Field(default="en-us", description="Language code")
    model_path: str = Field(default=None, description="Path to kokoro-v0_19.onnx")
    voices_path: str = Field(default=None, description="Path to voices.json")


class KokoroTTSContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.input_text = ""


class HandlerTTS(HandlerBase, ABC):
    def __init__(self):
        super().__init__()
        self._kokoro = None
        self._voice = None
        self.sample_rate = 24000
        self.speed = 1.0
        self.lang = "en-us"

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(config_model=KokoroTTSConfig)

    def get_handler_detail(self, session_context: SessionContext, context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, self.sample_rate))
        inputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(type=ChatDataType.AVATAR_TEXT),
        }
        outputs = {
            ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                type=ChatDataType.AVATAR_AUDIO,
                definition=definition,
            ),
        }
        return HandlerDetail(inputs=inputs, outputs=outputs)

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        config = cast(KokoroTTSConfig, handler_config)
        self.sample_rate = config.sample_rate
        self.speed = config.speed
        self.lang = config.lang
        self._voice = self._resolve_voice(config)

        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            logger.error(
                "kokoro-onnx not installed. Run: pip install kokoro-onnx"
            )
            raise

        model_path = config.model_path
        if not model_path or not os.path.exists(model_path):
            default_path = str(Path.home() / ".kokoro" / "kokoro-v0_19.onnx")
            if os.path.exists(default_path):
                model_path = default_path
            else:
                model_path = "kokoro-v0_19.onnx"

        voices_path = config.voices_path
        if not voices_path or not os.path.exists(voices_path):
            default_voices = str(Path.home() / ".kokoro" / "voices.json")
            if os.path.exists(default_voices):
                voices_path = default_voices
            else:
                voices_path = "voices.json"

        self._kokoro = Kokoro(model_path, voices_path)
        logger.info(f"Kokoro TTS loaded: voice={self._voice}, sr={self.sample_rate}")

    def _resolve_voice(self, config: KokoroTTSConfig):
        profile_name = config.voice_profile
        if profile_name:
            emb_path = Path(DirectoryInfo.get_project_dir()) / "meetagent" / "data" / "voice_profiles" / profile_name / "voice_embedding.npy"
            if emb_path.exists():
                logger.info(f"Using cloned voice embedding: {emb_path}")
                return np.load(str(emb_path))
        if config.voice and config.voice != "af_bella":
            return config.voice
        return config.voice

    def create_context(self, session_context, handler_config=None) -> HandlerContext:
        return KokoroTTSContext(session_context.session_info.session_id)

    def start_context(self, session_context, context: HandlerContext):
        pass

    def _synth(self, text: str) -> np.ndarray:
        try:
            samples, sr = self._kokoro.create(text, voice=self._voice, speed=self.speed, lang=self.lang)
            if isinstance(samples, np.ndarray) and samples.dtype != np.float32:
                samples = samples.astype(np.float32)
            return samples, sr
        except Exception as e:
            logger.error(f"Kokoro TTS error: {e}")
            return np.zeros((1,), dtype=np.float32), self.sample_rate

    def _submit_audio(self, context, output_definition, audio_data: np.ndarray, finish=False):
        if audio_data is None or len(audio_data) == 0:
            return
        if audio_data.ndim == 1:
            audio_data = audio_data[np.newaxis, ...]
        bundle = DataBundle(output_definition)
        bundle.set_main_data(audio_data)
        context.submit_data(bundle, finish_stream=finish)

    def handle(self, context: HandlerContext, inputs: ChatData, output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
        context = cast(KokoroTTSContext, context)

        if inputs.type == ChatDataType.AVATAR_TEXT:
            text = inputs.data.get_main_data()
        else:
            return

        if text is not None:
            import re
            text = re.sub(r"<\|.*?\|>", "", text)
            context.input_text += text

        text_end = inputs.data.get_meta("avatar_text_end", False)
        if not text_end:
            import re
            sentences = re.split(r'(?<=[,.!?])', context.input_text)
            if len(sentences) > 1:
                complete = sentences[:-1]
                context.input_text = sentences[-1]
                for sentence in complete:
                    if len(sentence.strip()) < 1:
                        continue
                    logger.info(f"Kokoro TTS: {sentence}")
                    samples, _ = self._synth(sentence)
                    self._submit_audio(context, output_definition, samples)
        else:
            logger.info(f"Kokoro TTS final: {context.input_text}")
            if context.input_text and len(context.input_text.strip()) > 0:
                samples, _ = self._synth(context.input_text)
                self._submit_audio(context, output_definition, samples)
            context.input_text = ""
            silence = DataBundle(output_definition)
            silence.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
            context.submit_data(silence, finish_stream=True)
            logger.info("Kokoro speech end")

    def destroy_context(self, context: HandlerContext):
        pass
