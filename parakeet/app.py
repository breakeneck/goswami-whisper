from __future__ import annotations

"""NVIDIA Parakeet TDT 0.6B v3 - OpenAI-compatible transcription API.

Run as a standalone FastAPI/Flask service for use with Goswami Whisper.
"""

import audioop
import datetime
import math
import os
import re
import subprocess
import sys
import uuid
import wave
from pathlib import Path
from typing import List, Optional

import flask
import numpy as np
import psutil
from flask import Flask, Response, jsonify, render_template, request
from waitress import serve
from werkzeug.utils import secure_filename

sys.stdout = sys.stderr

# ============ Configuration ============

host = "0.0.0.0"
port = 5092
CHUNK_MINUTE = 1.5
SILENCE_THRESHOLD = "-40dB"
SILENCE_MIN_DURATION = 0.5
SILENCE_SEARCH_WINDOW = 30.0
SILENCE_DETECT_TIMEOUT = 300
MIN_SPLIT_GAP = 5.0
MAX_WAITRESS_THREADS = 8
WAITRESS_CPU_DIVISOR = 2

ROOT_DIR = str(Path(os.getcwd()))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
os.environ["HF_HOME"] = MODELS_DIR
os.environ["HF_HUB_CACHE"] = MODELS_DIR
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
os.makedirs(MODELS_DIR, exist_ok=True)

if sys.platform == "win32":
    os.environ["PATH"] = ROOT_DIR + f";{ROOT_DIR}/ffmpeg;" + os.environ["PATH"]

# ============ Helpers ============


def get_env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return max(minimum, default)


def _get_available_logical_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count()
        return n if n else 1


def _physical_cpu_count() -> int:
    n = psutil.cpu_count(logical=False)
    return n if n and n > 0 else _get_available_logical_cpus()


def _detect_cpu_flags() -> set:
    flags = set()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("flags"):
                        _, value = line.split(":", 1)
                        flags.update(value.strip().lower().split())
        except OSError:
            pass
    return flags


CPU_FLAGS = _detect_cpu_flags()
CPU_OPTIMIZATION = {
    "available_logical_cpus": _get_available_logical_cpus(),
    "physical_cpus": _physical_cpu_count(),
    "avx2_available": "avx2" in CPU_FLAGS,
    "fma_available": "fma" in CPU_FLAGS,
}

default_ort_intra = min(
    CPU_OPTIMIZATION["physical_cpus"], CPU_OPTIMIZATION["available_logical_cpus"]
)
CPU_OPTIMIZATION["ort_intra_op_threads"] = get_env_int(
    "PARAKEET_ORT_INTRA_THREADS", default_ort_intra
)
CPU_OPTIMIZATION["ort_inter_op_threads"] = get_env_int("PARAKEET_ORT_INTER_THREADS", 1)
default_waitress = min(
    MAX_WAITRESS_THREADS,
    max(1, CPU_OPTIMIZATION["available_logical_cpus"] // WAITRESS_CPU_DIVISOR),
)
threads = get_env_int("PARAKEET_WAITRESS_THREADS", default_waitress)

for env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(env_var, "1")

# ============ ONNX Runtime ============

import onnx_asr
import onnxruntime as ort

available_providers = ort.get_available_providers()
providers_to_try = []
if "TensorrtExecutionProvider" in available_providers:
    providers_to_try.append("TensorrtExecutionProvider")
if "CUDAExecutionProvider" in available_providers:
    providers_to_try.append("CUDAExecutionProvider")
providers_to_try.append("CPUExecutionProvider")


def build_session_options():
    so = ort.SessionOptions()
    so.intra_op_num_threads = CPU_OPTIMIZATION["ort_intra_op_threads"]
    so.inter_op_num_threads = CPU_OPTIMIZATION["ort_inter_op_threads"]
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.add_session_config_entry("session.intra_op.allow_spinning", "1")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


MODEL_CONFIGS = {
    "parakeet-tdt-0.6b-v3": {
        "hf_id": "nemo-parakeet-tdt-0.6b-v3",
        "quantization": "int8",
        "description": "INT8 (fastest)",
    },
    "istupakov/parakeet-tdt-0.6b-v3-onnx": {
        "hf_id": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "quantization": None,
        "description": "FP32",
    },
    "grikdotnet/parakeet-tdt-0.6b-fp16": {
        "hf_id": "grikdotnet/parakeet-tdt-0.6b-fp16",
        "quantization": "fp16",
        "description": "FP16",
    },
}

model_cache = {}

print("Loading default Parakeet TDT 0.6B V3 (INT8)...")
default_cfg = MODEL_CONFIGS["parakeet-tdt-0.6b-v3"]
default_model = onnx_asr.load_model(
    default_cfg["hf_id"],
    quantization=default_cfg["quantization"],
    providers=providers_to_try,
    sess_options=build_session_options(),
).with_timestamps()
model_cache["parakeet-tdt-0.6b-v3"] = default_model
print("Default model loaded!")


def get_model(model_name):
    if model_name not in MODEL_CONFIGS:
        model_name = "parakeet-tdt-0.6b-v3"
    if model_name in model_cache:
        return model_cache[model_name]
    config = MODEL_CONFIGS[model_name]
    try:
        model = onnx_asr.load_model(
            config["hf_id"],
            quantization=config["quantization"],
            providers=providers_to_try,
            sess_options=build_session_options(),
        ).with_timestamps()
        model_cache[model_name] = model
        return model
    except Exception as e:
        print(f"Failed to load model {model_name}: {e}")
        if "parakeet-tdt-0.6b-v3" in model_cache:
            return model_cache["parakeet-tdt-0.6b-v3"]
        raise


# ============ Flask Application ============

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "temp_uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 2000 * 1024 * 1024


# ============ Audio Utilities ============


def get_audio_duration(file_path: str) -> float:
    wav_info = get_wav_info(file_path)
    if wav_info is not None:
        return wav_info["duration"]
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
            check=True,
        )
        return float(result.stdout)
    except (subprocess.CalledProcessError, ValueError):
        return 0.0


def get_wav_info(file_path: str) -> Optional[dict]:
    try:
        with wave.open(file_path, "rb") as wf:
            return {
                "duration": wf.getnframes() / wf.getframerate()
                if wf.getframerate()
                else 0.0,
                "sample_rate": wf.getframerate(),
                "channels": wf.getnchannels(),
                "sample_width": wf.getsampwidth(),
                "compression": wf.getcomptype(),
            }
    except (wave.Error, EOFError, OSError):
        return None


def load_pcm_wav_as_16k_float(file_path: str, wav_info: dict) -> Optional[np.ndarray]:
    if wav_info["compression"] != "NONE":
        return None
    sw = wav_info["sample_width"]
    ch = wav_info["channels"]
    if sw not in (1, 2, 3, 4) or ch not in (1, 2):
        return None
    try:
        with wave.open(file_path, "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
        if ch == 2:
            pcm = audioop.tomono(pcm, sw, 0.5, 0.5)
            ch = 1
        if wav_info["sample_rate"] != 16000:
            pcm, _ = audioop.ratecv(pcm, sw, ch, wav_info["sample_rate"], 16000, None)
        if sw == 1:
            return (
                np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0
            ) / 128.0
        if sw == 2:
            return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if sw == 4:
            return np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
        pcm16 = audioop.lin2lin(pcm, sw, 2)
        return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
    except Exception:
        return None


def detect_silence_points(
    file_path: str, total_duration: Optional[float] = None
) -> List[tuple]:
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                file_path,
                "-af",
                f"silencedetect=noise={SILENCE_THRESHOLD}:d={SILENCE_MIN_DURATION}",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=SILENCE_DETECT_TIMEOUT,
        )
        points = []
        start = None
        for line in result.stderr.splitlines():
            if "silence_start:" in line:
                try:
                    start = float(line.split("silence_start:")[1].split()[0])
                except (ValueError, IndexError):
                    start = None
            elif "silence_end:" in line and start is not None:
                try:
                    end = float(line.split("silence_end:")[1].split()[0])
                    points.append((start, end))
                    start = None
                except (ValueError, IndexError):
                    pass
        if start is not None and total_duration is not None:
            points.append((start, total_duration))
        return points
    except Exception:
        return []


def find_optimal_split_points(
    total_duration: float,
    target_chunk_duration: float,
    silence_points: List[tuple],
) -> List[float]:
    if not silence_points or total_duration <= target_chunk_duration:
        return []
    split_points = []
    prev = 0.0
    num_chunks = math.ceil(total_duration / target_chunk_duration)
    for i in range(1, num_chunks):
        target_time = i * target_chunk_duration
        search_start = max(0.0, target_time - SILENCE_SEARCH_WINDOW)
        search_end = min(total_duration, target_time + SILENCE_SEARCH_WINDOW)
        candidates = [
            (s, e) for (s, e) in silence_points if s <= search_end and e >= search_start
        ]
        chosen = None
        if candidates:
            for s, e in sorted(
                candidates,
                key=lambda r: abs(((r[0] + r[1]) / 2.0) - target_time),
            ):
                sp = (s + e) / 2.0
                if sp > prev + MIN_SPLIT_GAP and sp <= total_duration - MIN_SPLIT_GAP:
                    chosen = sp
                    break
        if chosen is None:
            chosen = max(
                prev + MIN_SPLIT_GAP, min(target_time, total_duration - MIN_SPLIT_GAP)
            )
            if chosen > total_duration:
                continue
        split_points.append(chosen)
        prev = chosen
    return split_points


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2581", " ").strip()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(" '", "'")
    return text


def format_srt_time(seconds: float) -> str:
    delta = datetime.timedelta(seconds=seconds)
    s = str(delta)
    if "." in s:
        parts = s.split(".")
        integer_part = parts[0]
        fractional_part = parts[1][:3]
    else:
        integer_part = s
        fractional_part = "000"
    if len(integer_part.split(":")) == 2:
        integer_part = "0:" + integer_part
    return f"{integer_part},{fractional_part}"


def segments_to_srt(segments: list) -> str:
    lines = []
    for i, seg in enumerate(segments):
        lines.append(str(i + 1))
        lines.append(
            f"{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}"
        )
        lines.append(seg["segment"].strip())
        lines.append("")
    return "\n".join(lines)


def segments_to_vtt(segments: list) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = format_srt_time(seg["start"]).replace(",", ".")
        end = format_srt_time(seg["end"]).replace(",", ".")
        lines.append(f"{start} --> {end}")
        lines.append(seg["segment"].strip())
        lines.append("")
    return "\n".join(lines)


# ============ Routes ============


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "models": list(MODEL_CONFIGS.keys()),
            "default_model": "parakeet-tdt-0.6b-v3",
            "cpu_optimization": CPU_OPTIMIZATION,
        }
    )


@app.route("/metrics")
def get_metrics():
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    return jsonify(
        {
            "cpu_percent": cpu,
            "ram_percent": mem.percent,
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
        }
    )


@app.route("/v1/audio/transcriptions", methods=["POST"])
def transcribe_audio():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected"}), 400

    model_name = request.form.get("model", "parakeet-tdt-0.6b-v3").lower()
    response_format = request.form.get("response_format", "json")

    if model_name not in MODEL_CONFIGS:
        model_name = "parakeet-tdt-0.6b-v3"

    model_to_use = get_model(model_name)
    original_filename = secure_filename(file.filename)
    unique_id = str(uuid.uuid4())

    temp_original = os.path.join(
        app.config["UPLOAD_FOLDER"], f"{unique_id}_{original_filename}"
    )
    target_wav = os.path.join(app.config["UPLOAD_FOLDER"], f"{unique_id}.wav")
    temp_files = []

    try:
        file.save(temp_original)
        temp_files.append(temp_original)

        chunk_dur = CHUNK_MINUTE * 60
        wav_info = get_wav_info(temp_original)
        direct_wf = (
            load_pcm_wav_as_16k_float(temp_original, wav_info)
            if wav_info and wav_info["duration"] <= chunk_dur
            else None
        )
        can_use_orig = (
            wav_info is not None
            and wav_info["sample_rate"] == 16000
            and wav_info["channels"] == 1
            and wav_info["compression"] == "NONE"
        )

        if can_use_orig:
            target_wav = temp_original
        elif direct_wf is None:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    temp_original,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    target_wav,
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                return jsonify(
                    {"error": "Conversion failed", "details": result.stderr}
                ), 500
            temp_files.append(target_wav)

        total_duration = (
            wav_info["duration"]
            if direct_wf is not None
            else get_audio_duration(target_wav)
        )
        if total_duration == 0:
            return jsonify({"error": "Cannot process audio with 0 duration"}), 400

        # Chunking
        split_points = []
        if total_duration > chunk_dur:
            silence_pts = detect_silence_points(
                target_wav, total_duration=total_duration
            )
            if silence_pts:
                split_points = find_optimal_split_points(
                    total_duration, chunk_dur, silence_pts
                )

        if split_points:
            boundaries = [0.0] + split_points + [total_duration]
        else:
            n = math.ceil(total_duration / chunk_dur)
            boundaries = [min(i * chunk_dur, total_duration) for i in range(n + 1)]
        num_chunks = len(boundaries) - 1

        # Prepare chunk files
        chunk_paths = []
        chunk_durations = []
        if num_chunks > 1:
            for i in range(num_chunks):
                st = boundaries[i]
                dur = boundaries[i + 1] - st
                cp = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    f"{unique_id}_chunk_{i}.wav",
                )
                chunk_paths.append(cp)
                temp_files.append(cp)
                chunk_durations.append(dur)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-ss",
                        str(st),
                        "-t",
                        str(dur),
                        "-i",
                        target_wav,
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        cp,
                    ],
                    capture_output=True,
                    text=True,
                )
        else:
            chunk_paths = [direct_wf if direct_wf is not None else target_wav]
            chunk_durations = [total_duration]

        # Transcribe
        all_segments = []
        cumulative_offset = 0.0

        for i, cp in enumerate(chunk_paths):
            print(f"Transcribing chunk {i + 1}/{num_chunks}...")
            result = model_to_use.recognize(cp)

            if result and result.text:
                ts = result.timestamps
                start_t = ts[0] if ts else 0
                end_t = ts[-1] if len(ts) > 1 else start_t + 0.1
                text = clean_text(result.text)
                all_segments.append(
                    {
                        "start": start_t + cumulative_offset,
                        "end": end_t + cumulative_offset,
                        "segment": text,
                    }
                )
            cumulative_offset += chunk_durations[i]

        full_text = " ".join(seg["segment"] for seg in all_segments)

        # Response
        if response_format == "srt":
            return Response(segments_to_srt(all_segments), mimetype="text/plain")
        elif response_format == "vtt":
            return Response(segments_to_vtt(all_segments), mimetype="text/plain")
        elif response_format == "text":
            return Response(full_text, mimetype="text/plain")
        elif response_format == "verbose_json":
            return jsonify(
                {
                    "task": "transcribe",
                    "language": "auto",
                    "duration": total_duration,
                    "text": full_text,
                    "segments": [
                        {
                            "id": idx,
                            "start": seg["start"],
                            "end": seg["end"],
                            "text": seg["segment"],
                        }
                        for idx, seg in enumerate(all_segments)
                    ],
                }
            )
        else:
            resp = jsonify({"text": full_text})
            resp.headers["X-Job-ID"] = unique_id
            return resp

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": "Internal server error", "details": str(e)}), 500
    finally:
        for fp in temp_files:
            try:
                if os.path.exists(fp):
                    os.remove(fp)
            except OSError:
                pass


if __name__ == "__main__":
    print(f"Starting Parakeet server on {host}:{port}")
    print(f"API: POST http://{host}:{port}/v1/audio/transcriptions")
    print(f"Web: http://{host}:{port}")
    serve(app, host=host, port=port, threads=threads)
