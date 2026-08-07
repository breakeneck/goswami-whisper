"""Service for multimodal transcription + formatting using Gemma-4."""

import base64
import logging
import mimetypes
import time
from typing import Callable, Optional

from flask import current_app
from openai import OpenAI


class MultimodalTranscribeService:
    """Service for multimodal transcribe+format in a single prompt using Gemma-4."""

    # Default prompt that transcribes AND formats in one pass
    DEFAULT_PROMPT = (
        "Transcribe the following speech segment in its original language (Russian). "
        "Format the output as a structured text with proper paragraphs, sentences, and punctuation. "
        "Follow these specific instructions:\n"
        "* Transcribe the speech accurately in its original language\n"
        "* Format the output with proper paragraphs (separated by blank lines)\n"
        "* Use proper punctuation and capitalization\n"
        "* When transcribing numbers, write the digits (e.g., 1.7 not one point seven)\n"
        "* Keep Sanskrit names and terms as they are spoken\n"
        "* Output only the formatted transcription, nothing else"
    )

    # Simple transcription-only prompt (no formatting)
    TRANSCRIBE_ONLY_PROMPT = (
        "Transcribe the following speech segment in its original language. "
        "Follow these specific instructions for formatting the answer:\n"
        "* Only output the transcription, with no newlines.\n"
        "* When transcribing numbers, write the digits, i.e. write 1.7 and not one point seven, "
        "and write 3 instead of three."
    )

    @staticmethod
    def _get_client():
        """Create OpenAI client pointed at the multimodal endpoint."""
        base_url = current_app.config.get("MULTIMODAL_BASE_URL", "http://192.168.88.29:8000/v1")
        model = current_app.config.get("MULTIMODAL_MODEL", "gemma-4-12B-it")
        api_key = current_app.config.get("OPENAI_API_KEY", "no-key")
        return OpenAI(api_key=api_key, base_url=base_url), model

    @staticmethod
    def _get_audio_mime(file_path: str) -> str:
        """Guess MIME type for the audio file."""
        mime, _ = mimetypes.guess_type(file_path)
        return mime or "audio/wav"

    @staticmethod
    def _get_audio_format(mime_type: str) -> str:
        """Map MIME type to OpenAI input_audio format."""
        mapping = {
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
            "audio/wav": "wav",
            "audio/x-wav": "wav",
            "audio/webm": "webm",
            "audio/ogg": "ogg",
            "audio/flac": "flac",
            "audio/mp4": "m4a",
            "audio/x-m4a": "m4a",
        }
        return mapping.get(mime_type, "wav")

    @staticmethod
    def transcribe_and_format(
        file_path: str,
        prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
        max_tokens: int = 4096,
    ) -> str:
        """
        Transcribe AND format an audio file in a single multimodal call.

        Args:
            file_path: Path to the audio file.
            prompt: Custom prompt. If None, uses DEFAULT_PROMPT (transcribe+format).
            progress_callback: Optional callback for progress updates (0-100).
            max_tokens: Maximum tokens to generate.

        Returns:
            Formatted transcription text.
        """
        client, model = MultimodalTranscribeService._get_client()
        prompt = prompt or MultimodalTranscribeService.DEFAULT_PROMPT

        if progress_callback:
            progress_callback(5.0)

        # Read and encode audio
        mime_type = MultimodalTranscribeService._get_audio_mime(file_path)
        audio_format = MultimodalTranscribeService._get_audio_format(mime_type)
        with open(file_path, "rb") as f:
            audio_data = base64.b64encode(f.read()).decode("utf-8")

        if progress_callback:
            progress_callback(15.0)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_data,
                            "format": audio_format,
                        },
                    },
                ],
            }
        ]

        try:
            logging.info(f"Starting multimodal transcribe+format for: {file_path}")
            start_time = time.time()

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
            )

            duration = time.time() - start_time
            logging.info(f"Multimodal transcribe+format completed in {duration:.1f}s")

            if progress_callback:
                progress_callback(100.0)

            return response.choices[0].message.content

        except Exception as e:
            logging.error(f"Multimodal transcribe+format error: {e}")
            raise

    @staticmethod
    def transcribe_only(
        file_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
        max_tokens: int = 4096,
    ) -> str:
        """
        Transcribe an audio file (without formatting) using the multimodal model.

        Args:
            file_path: Path to the audio file.
            progress_callback: Optional callback for progress updates (0-100).
            max_tokens: Maximum tokens to generate.

        Returns:
            Raw transcribed text.
        """
        return MultimodalTranscribeService.transcribe_and_format(
            file_path=file_path,
            prompt=MultimodalTranscribeService.TRANSCRIBE_ONLY_PROMPT,
            progress_callback=progress_callback,
            max_tokens=max_tokens,
        )

    @staticmethod
    def is_available() -> bool:
        """Check if the multimodal endpoint is reachable."""
        try:
            client, model = MultimodalTranscribeService._get_client()
            response = client.models.list()
            # Check if our model is available
            model_ids = [m.id for m in response.data]
            return model in model_ids
        except Exception:
            return False
