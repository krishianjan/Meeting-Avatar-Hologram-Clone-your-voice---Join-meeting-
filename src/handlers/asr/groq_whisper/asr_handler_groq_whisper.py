import io
import os
import re
import numpy as np
import soundfile as sf
from openai import OpenAI
from loguru import logger
from pydantic import BaseModel, Field
from typing import Dict, Optional, cast
from abc import ABC

from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.contexts.session_context import SessionContext
from engine_utils.general_slicer import SliceContext, slice_data


SAMPLE_RATE = 16000


class GroqWhisperConfig(HandlerBaseConfigModel, BaseModel):
    model_name: str = Field(default="whisper-large-v3-turbo")
    language: str = Field(default="en")
    # reads GROQ_API_KEY first, falls back to DASHSCOPE_API_KEY
    api_key: str = Field(default_factory=lambda: (
        os.getenv("GROQ_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or ""
    ))


class GroqWhisperContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.audio_chunks: list = []
        self.audio_slice_context = SliceContext.create_numpy_slice_context(
            slice_size=SAMPLE_RATE,
            slice_axis=0,
        )


class HandlerGroqWhisperASR(HandlerBase, ABC):
    def __init__(self):
        super().__init__()
        self.client: Optional[OpenAI] = None
        self.model_name = "whisper-large-v3-turbo"
        self.language = "en"

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="GroqWhisperASR",
            config_model=GroqWhisperConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, 24000))
        inputs = {
            ChatDataType.HUMAN_AUDIO: HandlerDataInfo(type=ChatDataType.HUMAN_AUDIO)
        }
        outputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
                definition=definition,
            )
        }
        return HandlerDetail(inputs=inputs, outputs=outputs)

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        config = cast(GroqWhisperConfig, handler_config) if isinstance(handler_config, GroqWhisperConfig) else GroqWhisperConfig()
        self.model_name = config.model_name
        self.language = config.language
        api_key = config.api_key
        if not api_key:
            raise ValueError("Groq API key not found. Set GROQ_API_KEY in .env")
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            timeout=10.0,
        )
        logger.info(f"GroqWhisperASR loaded | model={self.model_name} | language={self.language}")

    def create_context(self, session_context, handler_config=None):
        return GroqWhisperContext(session_context.session_info.session_id)

    def start_context(self, session_context, context: HandlerContext):
        pass

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
        ctx = cast(GroqWhisperContext, context)

        if inputs.type != ChatDataType.HUMAN_AUDIO:
            return

        audio = inputs.data.get_main_data()
        if audio is not None:
            audio = audio.squeeze()
            for chunk in slice_data(ctx.audio_slice_context, audio):
                if chunk is not None and chunk.shape[0] > 0:
                    ctx.audio_chunks.append(chunk)

        if not inputs.is_last_data:
            return

        # flush remainder
        remainder = ctx.audio_slice_context.flush()
        if remainder is not None and remainder.shape[0] > 0:
            ctx.audio_chunks.append(remainder)

        if not ctx.audio_chunks:
            return

        full_audio = np.concatenate(ctx.audio_chunks).astype(np.float32)
        ctx.audio_chunks.clear()

        # silence check — skip if RMS too low
        rms = float(np.sqrt(np.mean(full_audio ** 2)))
        if rms < 0.001:
            logger.info(f"GroqWhisperASR: silence detected (rms={rms:.5f}), skipping")
            return

        # convert to WAV in memory
        buf = io.BytesIO()
        sf.write(buf, full_audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buf.seek(0)

        try:
            logger.info(f"GroqWhisperASR: sending {len(full_audio)/SAMPLE_RATE:.1f}s audio to Groq...")
            result = self.client.audio.transcriptions.create(
                model=self.model_name,
                file=("audio.wav", buf, "audio/wav"),
                language=self.language,
                response_format="text",
            )
            # result is a plain string when response_format="text"
            text = str(result).strip()
            text = re.sub(r"<\|.*?\|>", "", text).strip()
            logger.info(f"GroqWhisperASR: '{text}'")

            if not text:
                return

            output = DataBundle(output_definition)
            output.set_main_data(text)
            ctx.submit_data(output, finish_stream=True)

        except Exception as e:
            logger.error(f"GroqWhisperASR error: {e}")

    def destroy_context(self, context: HandlerContext):
        ctx = cast(GroqWhisperContext, context)
        ctx.audio_chunks.clear()
