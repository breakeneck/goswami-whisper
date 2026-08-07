"""Service for transcribing audio/video files using various providers."""

import logging
import os
import subprocess
import threading
import time
from typing import Callable, Optional

import tqdm
import whisper
import whisper.transcribe
import yt_dlp
from openai import OpenAI

from app.services.whisper_service import WhisperService


class TqdmProgressTracker:
    """Wrapper to capture tqdm progress from Whisper's internal processing."""

    def __init__(self, callback=None):
        self.callback = callback
        self.current_progress = 0.0
        self._original_tqdm = tqdm.tqdm

    def __call__(self, *args, **kwargs):
        """Create a wrapped tqdm instance."""
        tracker = self

        class ProgressTqdm(tracker._original_tqdm):
            def update(self, n=1):
                result = super().update(n)
                if self.total and self.total > 0:
                    progress = (self.n / self.total) * 100
                    tracker.current_progress = progress
                    if tracker.callback:
                        tracker.callback(progress)
                return result

        return ProgressTqdm(*args, **kwargs)


class TranscribeService:
    """Service for transcribing audio/video files."""

    WHISPER_MODELS = ["whisper-1", "medium", "large", "large-v3"]
    FASTER_WHISPER_MODELS = ["medium", "large-v2", "large-v3", "large-v3-turbo"]
    QWEN3_ASR_MODELS = [os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")]
    CRISPERWHISPER_MODELS = [
        "nyralabs/CrisperWhisper2.0_large",
        "nyralabs/CrisperWhisper2.0_turbo",
        "nyralabs/CrisperWhisper2.0_medium",
        "nyralabs/CrisperWhisper2.0_small",
    ]

    @staticmethod
    def get_audio_duration(file_path: str) -> float:
        """Get audio duration in seconds using ffprobe."""
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    file_path,
                ],
                capture_output=True,
                text=True,
            )
            return float(result.stdout.strip())
        except Exception:
            return 0.0

    @staticmethod
    def transcribe(
        file_path: str,
        provider: str,
        model: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> str:
        """
        Transcribe an audio/video file.

        Args:
            file_path: Path to the audio/video file
            provider: Provider name (whisper, faster-whisper)
            model: Model name
            progress_callback: Optional callback for progress updates (0-100)

        Returns:
            Transcribed text
        """
        if provider == "whisper":
            return TranscribeService._transcribe_with_whisper(
                file_path, model, progress_callback
            )
        elif provider == "faster-whisper":
            return TranscribeService._transcribe_with_faster_whisper(
                file_path, model, progress_callback
            )
        elif provider == "qwen3-asr":
            return TranscribeService._transcribe_with_qwen3_asr(
                file_path, model, progress_callback
            )
        elif provider == "parakeet":
            return TranscribeService._transcribe_with_parakeet(
                file_path, model, progress_callback
            )
        elif provider == "parakeet-remote":
            return TranscribeService._transcribe_with_parakeet_remote(
                file_path, model, progress_callback
            )
        elif provider == "crisperwhisper":
            return TranscribeService._transcribe_with_crisperwhisper(
                file_path, model, progress_callback
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def _transcribe_with_whisper(
        file_path: str,
        model_name: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> str:
        """Transcribe using OpenAI Whisper (local or API)."""
        # Validate model name
        if model_name not in TranscribeService.WHISPER_MODELS:
            model_name = "medium"

        # Use OpenAI API for whisper-1 model
        if model_name == "whisper-1":
            return TranscribeService._transcribe_with_openai_api(
                file_path, progress_callback
            )

        # Get audio duration for progress tracking
        duration = TranscribeService.get_audio_duration(file_path)

        # Load local Whisper model
        print(f"Loading local Whisper model: {model_name}")
        model_load_start = time.time()
        model = whisper.load_model(model_name)
        model_load_time = time.time() - model_load_start
        print(f"Model loaded in {model_load_time:.1f}s")

        # Create progress tracker
        last_progress = [0.0]

        def on_progress(progress):
            if progress - last_progress[0] >= 2.0:
                print(f"[WHISPER PROGRESS] {progress:.1f}%")
                if progress_callback:
                    progress_callback(progress)
                last_progress[0] = progress

        progress_tracker = TqdmProgressTracker(callback=on_progress)

        # Patch tqdm to capture progress
        original_whisper_tqdm = getattr(whisper.transcribe, "tqdm", None)
        original_tqdm_tqdm = tqdm.tqdm

        try:
            print(f"Starting local Whisper transcription for: {file_path}")
            if original_whisper_tqdm is not None:
                whisper.transcribe.tqdm = progress_tracker
            tqdm.tqdm = progress_tracker

            # Use initial_prompt to guide the model toward Russian transcription
            # and condition_on_previous_text=False to prevent hallucination spreading
            initial_prompt = """Харе Кришна. Это устная лекция на русском языке.
            В речи присутствует большое количество санскритских имён,
            эпитетов и терминов гаудия-вайшнавской традиции.
            Присутствуют имена и названия, связанные с Кришной,
            Радхой, Враджем, преданными, ачарьями, лилами и шастрами.
            Текст передаётся дословно, без художественной обработки.
            """

            result = model.transcribe(
                file_path,
                verbose=False,
                language="ru",
                task="transcribe",
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,
                # temperature=0.0,
                # beam_size=5
            )
        finally:
            if original_whisper_tqdm is not None:
                whisper.transcribe.tqdm = original_whisper_tqdm
            tqdm.tqdm = original_tqdm_tqdm

        if progress_callback:
            progress_callback(100.0)

        # Free GPU memory
        del model
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        print(f"Local Whisper transcription complete")
        return result["text"]

    @staticmethod
    def _transcribe_with_openai_api(
        file_path: str, progress_callback: Optional[Callable[[float], None]] = None
    ) -> str:
        """Transcribe using OpenAI Whisper API (whisper-1 model online)."""
        from flask import current_app

        # Get API key from config
        api_key = current_app.config.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key is not configured")

        # Compress audio for API (OpenAI has 25MB limit)
        compressed_file = WhisperService.compress_audio_for_api(
            file_path, max_size_mb=24
        )

        print(f"Starting OpenAI Whisper API transcription for: {file_path}")

        if progress_callback:
            progress_callback(10.0)

        # Create OpenAI client and transcribe
        client = OpenAI(api_key=api_key)

        with open(compressed_file, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="ru",
                response_format="text",
            )

        if progress_callback:
            progress_callback(100.0)

        print(f"OpenAI Whisper API transcription complete")
        return response

    @staticmethod
    def _transcribe_with_faster_whisper(
        file_path: str,
        model_name: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> str:
        """Transcribe using Faster Whisper."""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            )

        # Validate model name
        if model_name not in TranscribeService.FASTER_WHISPER_MODELS:
            model_name = "medium"

        # Get audio duration for progress tracking
        duration = TranscribeService.get_audio_duration(file_path)

        # Load Faster Whisper model
        print(f"Loading Faster Whisper model: {model_name}")
        model_load_start = time.time()

        # Try to use CUDA if available, fallback to CPU
        try:
            model = WhisperModel(model_name, device="cuda", compute_type="int8_float16")
        except Exception:
            model = WhisperModel(model_name, device="cpu", compute_type="int8")

        model_load_time = time.time() - model_load_start
        print(f"Model loaded in {model_load_time:.1f}s")

        print(f"Starting Faster Whisper transcription for: {file_path}")

        # Use initial_prompt to guide the model toward Russian transcription
        # Same prompt as in regular Whisper for consistency
        initial_prompt = """Харе Кришна. Это устная лекция на русском языке.
        В речи присутствует большое количество санскритских имён,
        эпитетов и терминов гаудия-вайшнавской традиции.
        Присутствуют имена и названия, связанные с Кришной,
        Радхой, Враджем, преданными, ачарьями, лилами и шастрами.
        Текст передаётся дословно, без художественной обработки.
        """

        # Parameters aligned with regular Whisper defaults for similar accuracy
        # beam_size=1 uses greedy decoding (same as Whisper default)
        # temperature=0.0 with temperature_increment_on_fallback=0.2 matches Whisper's fallback behavior
        # compression_ratio_threshold, log_prob_threshold, no_speech_threshold match Whisper defaults
        segments, info = model.transcribe(
            file_path,
            beam_size=1,  # Greedy decoding like regular Whisper default
            temperature=0.0,  # Start with 0, will fallback if needed
            language="ru",
            task="transcribe",
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,  # Default in Whisper
            log_prob_threshold=-1.0,  # Default in Whisper
            no_speech_threshold=0.6,  # Default in Whisper
        )

        # Collect all segments with progress tracking
        text_parts = []
        total_duration = info.duration if hasattr(info, "duration") else duration

        for segment in segments:
            text_parts.append(segment.text)
            if progress_callback and total_duration > 0:
                progress = (segment.end / total_duration) * 100
                progress_callback(min(progress, 99.0))

        if progress_callback:
            progress_callback(100.0)

        # Free GPU memory
        del model
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        print(f"Faster Whisper transcription complete")
        return " ".join(text_parts)

    @staticmethod
    def _transcribe_with_qwen3_asr(
        file_path: str,
        model_name: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> str:
        """Transcribe using Qwen3-ASR via qwen_asr."""
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError:
            raise ImportError(
                "Qwen3-ASR requires qwen-asr and torch. Run: pip install qwen-asr torch"
            )

        if model_name not in TranscribeService.QWEN3_ASR_MODELS:
            model_name = TranscribeService.QWEN3_ASR_MODELS[0]

        use_cuda = torch.cuda.is_available()
        device_map = "cuda:0" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        attn_impl = "flash_attention_2" if use_cuda else "sdpa"

        print(f"Loading Qwen3-ASR model: {model_name}")
        model_load_start = time.time()
        model = Qwen3ASRModel.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_impl,
            max_inference_batch_size=32,
            max_new_tokens=256,
        )
        model_load_time = time.time() - model_load_start
        print(f"Model loaded in {model_load_time:.1f}s")

        if progress_callback:
            progress_callback(1.0)

        print(f"Starting Qwen3-ASR transcription for: {file_path}")
        results = model.transcribe(
            audio=file_path,
            language="Russian",
        )

        if progress_callback:
            progress_callback(100.0)

        # Free GPU memory
        del model
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        print("Qwen3-ASR transcription complete")
        if results:
            return results[0].text
        return ""

    @staticmethod
    def _transcribe_with_parakeet(
        file_path: str, model_name: str, progress_callback=None
    ) -> str:
        """Transcribe using NVIDIA Parakeet via its local OpenAI-compatible API.

        Splits long audio into chunks and sends each chunk separately,
        providing progress updates after each chunk completes.
        """
        import tempfile

        from flask import current_app

        parakeet_models = [
            "parakeet-tdt-0.6b-v3",
            "istupakov/parakeet-tdt-0.6b-v3-onnx",
            "grikdotnet/parakeet-tdt-0.6b-fp16",
        ]
        if model_name not in parakeet_models:
            model_name = "parakeet-tdt-0.6b-v3"

        # GPU port for fp16 model, CPU port for the rest
        parakeet_host = current_app.config.get("PARAKEET_HOST", "http://localhost:5092")
        if model_name == "grikdotnet/parakeet-tdt-0.6b-fp16":
            parakeet_host = current_app.config.get(
                "PARAKEET_GPU_HOST", "http://localhost:5093"
            )

        # Get audio duration to decide if we need chunking
        total_duration = TranscribeService.get_audio_duration(file_path)
        chunk_duration = (
            90  # seconds per chunk — matches parakeet server's internal chunking
        )

        print(
            f"Starting Parakeet transcription ({model_name}) for: {file_path} ({total_duration:.0f}s)"
        )

        if progress_callback:
            progress_callback(0.0)

        client = OpenAI(
            base_url=f"{parakeet_host}/v1",
            api_key="sk-no-key-required",
        )

        # If audio is short enough, send in one request
        if total_duration <= 0 or total_duration <= chunk_duration:
            with open(file_path, "rb") as audio_file:
                response = client.audio.transcriptions.create(
                    model=model_name,
                    file=audio_file,
                    response_format="text",
                )
            if progress_callback:
                progress_callback(100.0)
            print("Parakeet transcription complete (single chunk)")
            return response

        # For long audio: split into chunks with ffmpeg and transcribe each
        num_chunks = int(total_duration / chunk_duration) + (
            1 if total_duration % chunk_duration > 0 else 0
        )
        print(f"Splitting into {num_chunks} chunks for progress tracking")

        all_text = []
        tmpdir = tempfile.mkdtemp(prefix="parakeet_chunks_")
        chunk_files = []

        try:
            # Create chunk files with ffmpeg
            for i in range(num_chunks):
                start_offset = i * chunk_duration
                chunk_path = os.path.join(tmpdir, f"chunk_{i:04d}.wav")
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-ss",
                        str(start_offset),
                        "-t",
                        str(chunk_duration),
                        "-i",
                        file_path,
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        chunk_path,
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and os.path.exists(chunk_path):
                    chunk_files.append(chunk_path)
                else:
                    print(
                        f"Warning: ffmpeg failed for chunk {i + 1}/{num_chunks}: {result.stderr}"
                    )

            # Transcribe each chunk
            actual_chunks = len(chunk_files)
            for i, chunk_path in enumerate(chunk_files):
                print(f"Transcribing chunk {i + 1}/{actual_chunks}...")
                try:
                    with open(chunk_path, "rb") as audio_file:
                        chunk_text = client.audio.transcriptions.create(
                            model=model_name,
                            file=audio_file,
                            response_format="text",
                        )
                    if chunk_text:
                        all_text.append(chunk_text.strip())
                except Exception as e:
                    print(f"Warning: chunk {i + 1}/{actual_chunks} failed: {e}")

                # Report progress after each chunk
                if progress_callback:
                    progress = ((i + 1) / actual_chunks) * 100
                    progress_callback(min(progress, 99.0))

        finally:
            # Cleanup chunk files
            for cp in chunk_files:
                try:
                    os.remove(cp)
                except OSError:
                    pass
            try:
                os.rmdir(tmpdir)
            except OSError:
                pass

        if progress_callback:
            progress_callback(100.0)

        print(f"Parakeet transcription complete ({actual_chunks} chunks)")
        return " ".join(all_text)

    @staticmethod
    def _restart_parakeet_container():
        """Restart the remote parakeet Docker container to free memory."""
        try:
            subprocess.run(
                ["docker", "restart", "parakeet"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            print("Parakeet container restarted successfully")
        except Exception as e:
            print(f"Warning: failed to restart parakeet container: {e}")

    @staticmethod
    def _transcribe_with_parakeet_remote(
        file_path: str, model_name: str, progress_callback=None
    ) -> str:
        """Transcribe using remote NVIDIA Parakeet instance via direct HTTP.

        Same logic as local parakeet but connects to a remote server
        (e.g. on another machine) over the network.
        """
        import tempfile

        from flask import current_app

        parakeet_models = [
            "parakeet-tdt-0.6b-v3",
            "istupakov/parakeet-tdt-0.6b-v3-onnx",
            "grikdotnet/parakeet-tdt-0.6b-fp16",
        ]
        if model_name not in parakeet_models:
            model_name = "parakeet-tdt-0.6b-v3"

        parakeet_host = current_app.config.get(
            "PARAKEET_REMOTE_BASE_URL", "http://192.168.88.30:5092"
        )

        total_duration = TranscribeService.get_audio_duration(file_path)
        chunk_duration = 90

        print(
            f"Starting Parakeet Remote transcription ({model_name}) for: {file_path} ({total_duration:.0f}s)"
        )

        if progress_callback:
            progress_callback(0.0)

        client = OpenAI(
            base_url=f"{parakeet_host}/v1",
            api_key="sk-no-key-required",
        )

        if total_duration <= 0 or total_duration <= chunk_duration:
            with open(file_path, "rb") as audio_file:
                response = client.audio.transcriptions.create(
                    model=model_name,
                    file=audio_file,
                    response_format="text",
                )
            if progress_callback:
                progress_callback(100.0)
            print("Parakeet Remote transcription complete (single chunk)")
            TranscribeService._restart_parakeet_container()
            return response

        num_chunks = int(total_duration / chunk_duration) + (
            1 if total_duration % chunk_duration > 0 else 0
        )
        print(f"Splitting into {num_chunks} chunks for progress tracking")

        all_text = []
        tmpdir = tempfile.mkdtemp(prefix="parakeet_remote_chunks_")
        chunk_files = []

        try:
            for i in range(num_chunks):
                start_offset = i * chunk_duration
                chunk_path = os.path.join(tmpdir, f"chunk_{i:04d}.wav")
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-ss",
                        str(start_offset),
                        "-t",
                        str(chunk_duration),
                        "-i",
                        file_path,
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        chunk_path,
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and os.path.exists(chunk_path):
                    chunk_files.append(chunk_path)
                else:
                    print(
                        f"Warning: ffmpeg failed for chunk {i + 1}/{num_chunks}: {result.stderr}"
                    )

            actual_chunks = len(chunk_files)
            for i, chunk_path in enumerate(chunk_files):
                print(f"Transcribing chunk {i + 1}/{actual_chunks}...")
                try:
                    with open(chunk_path, "rb") as audio_file:
                        chunk_text = client.audio.transcriptions.create(
                            model=model_name,
                            file=audio_file,
                            response_format="text",
                        )
                    if chunk_text:
                        all_text.append(chunk_text.strip())
                except Exception as e:
                    print(f"Warning: chunk {i + 1}/{actual_chunks} failed: {e}")

                if progress_callback:
                    progress = ((i + 1) / actual_chunks) * 100
                    progress_callback(min(progress, 99.0))

        finally:
            for cp in chunk_files:
                try:
                    os.remove(cp)
                except OSError:
                    pass
            try:
                os.rmdir(tmpdir)
            except OSError:
                pass

        if progress_callback:
            progress_callback(100.0)

        print(f"Parakeet Remote transcription complete ({actual_chunks} chunks)")
        TranscribeService._restart_parakeet_container()
        return " ".join(all_text)

    @staticmethod
    def _transcribe_with_crisperwhisper(
        file_path: str,
        model_name: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> str:
        """Transcribe using CrisperWhisper2.0 (nyralabs).

        CrisperWhisper is an advanced Whisper variant with improved verbatim
        transcription, word-level timestamps, and disfluency detection.
        Uses CTranslate2 backend for fast inference on NVIDIA GPUs.

        NOTE: crisperwhisper 2.0.1's own longform (continuation) path and
        several acoustic segments return empty text in all modes. We therefore
        chunk the audio into <30s windows ourselves (proven to work) and add an
        overlap + retry fallback so a dropped segment is recovered instead of
        silently lost.
        """
        import numpy as np
        import soundfile as sf

        try:
            from crisperwhisper import CrisperWhisperModel
        except ImportError:
            raise ImportError(
                "CrisperWhisper requires the crisperwhisper package. "
                "Run: pip install 'crisperwhisper[ct2]' (NVIDIA GPU) or "
                "pip install 'crisperwhisper[transformers]' (PyTorch)"
            )

        if model_name not in TranscribeService.CRISPERWHISPER_MODELS:
            model_name = "nyralabs/CrisperWhisper2.0_large"

        print(f"Loading CrisperWhisper model: {model_name}")
        model_load_start = time.time()

        # int8 on CPU, int8_float16 on CUDA — avoids the float16-on-CPU failure
        use_cuda = False
        try:
            import torch

            use_cuda = torch.cuda.is_available()
        except Exception:
            pass
        compute_type = "int8_float16" if use_cuda else "int8"

        # Pin to GPU 1 (leaves GPU 0 for vLLM). CrisperWhisper large int8
        # needs ~1.5GB VRAM — fits in the ~4.4GB free on each GPU.
        # NOTE: CrisperWhisper does NOT support tensor parallelism (multi-GPU
        # model splitting like vLLM). It uses a single GPU, so we just pick
        # one that has headroom.
        device = "cuda" if use_cuda else "cpu"
        device_index = [1] if use_cuda else 0

        # CrisperWhisperModel accepts HuggingFace IDs directly
        model = CrisperWhisperModel(
            model_name, compute_type=compute_type, device=device, device_index=device_index
        )

        model_load_time = time.time() - model_load_start
        print(f"CrisperWhisper model loaded in {model_load_time:.1f}s")

        if progress_callback:
            progress_callback(5.0)

        # Load audio as mono 16kHz numpy (what the model expects)
        audio, sr = sf.read(file_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            # resample to 16k if needed
            try:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                sr = 16000
            except Exception:
                # fallback: simple linear resample via np.interp
                new_len = int(len(audio) * 16000 / sr)
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, new_len),
                    np.arange(len(audio)),
                    audio,
                ).astype(np.float32)
                sr = 16000

        duration = len(audio) / sr
        print(f"Starting CrisperWhisper transcription for: {file_path} ({duration:.0f}s)")

        def _transcribe_segment(seg: np.ndarray) -> str:
            """Transcribe a single <30s segment. Returns '' on empty."""
            try:
                r = model.transcribe(
                    seg.astype(np.float32),
                    sr=16000,
                    language="ru",
                    mode="intended",
                    hallucination_mitigation=False,
                    early_eot_recovery=False,
                )
                return (r.text or "").strip()
            except Exception as e:
                print(f"CrisperWhisper segment error: {e}")
                return ""

        CHUNK = 25.0  # seconds — safely below the 30s longform threshold
        STRIDE = 20.0  # 5s overlap to recover boundary drops

        # Short audio: single call, no chunking
        if duration <= CHUNK:
            text = _transcribe_segment(audio)
            if progress_callback:
                progress_callback(100.0)
            TranscribeService._crisperwhisper_cleanup(model)
            print("CrisperWhisper transcription complete")
            return text

        # Long audio: chunk with overlap + retry on empty segments
        n_chunks = max(1, int((duration + (STRIDE - CHUNK)) / STRIDE) + 1)
        parts: list[str] = []
        for i in range(n_chunks):
            start = int(i * STRIDE * sr)
            end = int(min((i * STRIDE + CHUNK) * sr, len(audio)))
            if end <= start:
                break
            seg = audio[start:end]
            txt = _transcribe_segment(seg)
            # Retry: widen the window (full stride overlap) on empty result
            if not txt and i > 0:
                wstart = int((i - 1) * STRIDE * sr)
                seg = audio[wstart:end]
                txt = _transcribe_segment(seg)
            if txt:
                parts.append(txt)
            else:
                print(f"Warning: CrisperWhisper chunk {i + 1}/{n_chunks} empty (unrecoverable)")
            if progress_callback:
                progress_callback(min((i + 1) / n_chunks * 100, 99.0))

        if progress_callback:
            progress_callback(100.0)

        TranscribeService._crisperwhisper_cleanup(model)
        print("CrisperWhisper transcription complete")
        return " ".join(parts)

    @staticmethod
    def _crisperwhisper_cleanup(model) -> None:
        """Free GPU memory after CrisperWhisper transcription."""
        del model
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def download_from_url(url: str, output_dir: str) -> str:
        """
        Download audio from a URL (supports YouTube and other platforms via yt-dlp).

        Args:
            url: URL to download from
            output_dir: Directory to save the downloaded file

        Returns:
            Path to the downloaded file
        """
        os.makedirs(output_dir, exist_ok=True)

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
            "quiet": True,
            "no_warnings": True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = ydl.prepare_filename(info)
                base_name = os.path.splitext(filename)[0]
                mp3_path = base_name + ".mp3"

                if os.path.exists(mp3_path):
                    return mp3_path
                elif os.path.exists(filename):
                    return filename
                else:
                    files = [
                        os.path.join(output_dir, f) for f in os.listdir(output_dir)
                    ]
                    if files:
                        return max(files, key=os.path.getctime)
                    raise FileNotFoundError(f"Could not find downloaded file for {url}")
        except Exception as e:
            import traceback

            tb = traceback.format_exc()
            logging.getLogger(__name__).error(
                "download_from_url FAILED: %s\n%s", str(e), tb
            )
            raise
