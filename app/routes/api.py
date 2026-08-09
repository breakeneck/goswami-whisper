"""API routes for managing uploads, transcriptions, and content."""

import json
import os
import threading
import time
import uuid

from flask import Blueprint, Response, current_app, jsonify, request
from werkzeug.utils import secure_filename

from app import db
from app.download_filename import buildDownloadFilename
from app.models.format_model import FormatModel
from app.models.upload import Content, Transcribe, Upload
from app.services.embedding_service import EmbeddingService
from app.services.format_model_service import FormatModelService
from app.services.format_service import FormatService
from app.services.goswami_db_service import GoswamiDBService
from app.services.hallucination_detector import HallucinationDetector
from app.services.multimodal_transcribe_service import MultimodalTranscribeService
from app.services.preferences_service import PreferencesService
from app.services.transcribe_service import TranscribeService
from app.transcribe_cleaner import clean_transcript

api_bp = Blueprint("api", __name__)


def allowed_file(filename):
    """Check if file extension is allowed."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in current_app.config["ALLOWED_EXTENSIONS"]
    )


# ============ Upload Endpoints ============


@api_bp.route("/uploads", methods=["GET"])
def list_uploads():
    """List all uploads with their nested data."""
    uploads = Upload.query.order_by(Upload.created_at.desc()).all()
    return jsonify([u.to_dict() for u in uploads])


@api_bp.route("/uploads", methods=["POST"])
def create_upload():
    """Create a new upload from file or URL."""
    try:
        file_path = None
        original_filename = None
        source_url = None

        if "file" in request.files and request.files["file"].filename:
            file = request.files["file"]

            if not allowed_file(file.filename):
                return jsonify({"error": "Invalid file type"}), 400

            original_filename = file.filename
            filename = secure_filename(file.filename)

            # Generate unique filename if needed
            if not filename or filename.startswith("."):
                original_ext = ""
                if "." in file.filename:
                    original_ext = "." + file.filename.rsplit(".", 1)[1].lower()
                filename = f"{uuid.uuid4().hex}{original_ext}"
            else:
                # Add UUID to prevent conflicts
                name, ext = os.path.splitext(filename)
                filename = f"{name}_{uuid.uuid4().hex[:8]}{ext}"

            file_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)
            file_size = os.path.getsize(file_path)

        elif request.form.get("url"):
            source_url = request.form.get("url").strip()

            # Download the file
            file_path = TranscribeService.download_from_url(
                source_url, current_app.config["UPLOAD_FOLDER"]
            )
            original_filename = os.path.basename(file_path)
            file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        else:
            return jsonify({"error": "Please provide a file or URL"}), 400

        # Get audio duration
        duration = (
            TranscribeService.get_audio_duration(file_path) if file_path else None
        )

        # Create upload record
        upload = Upload(
            filename=os.path.basename(file_path) if file_path else original_filename,
            original_filename=original_filename,
            file_path=file_path,
            source_url=source_url,
            file_size=file_size if "file_size" in dir() else None,
            duration_seconds=duration,
        )
        db.session.add(upload)
        db.session.commit()

        return jsonify(upload.to_dict()), 201

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/uploads/<int:upload_id>", methods=["DELETE"])
def delete_upload(upload_id):
    """Delete an upload and all related data."""
    upload = Upload.query.get_or_404(upload_id)

    # Remove from ChromaDB if indexed
    if upload.is_indexed:
        try:
            EmbeddingService.delete_by_upload_id(upload_id)
        except Exception as e:
            print(f"Error removing from ChromaDB: {e}")

    # Delete file from disk
    if upload.file_path and os.path.exists(upload.file_path):
        try:
            os.remove(upload.file_path)
        except Exception as e:
            print(f"Error deleting file: {e}")

    db.session.delete(upload)
    db.session.commit()

    return jsonify({"message": "Upload deleted"}), 200


@api_bp.route("/uploads/<int:upload_id>/download", methods=["GET"])
def download_upload(upload_id):
    """Stream the original uploaded file with a sanitized filename.

    Filename convention (matches the client-side buildDownloadFilename()):
      <original_title>_<created_at YYYY-MM-DD>-original.<ext>
    The browser sets its own filename from the Content-Disposition header.
    """
    from flask import send_file

    upload = Upload.query.get_or_404(upload_id)

    if not upload.file_path or not os.path.exists(upload.file_path):
        return jsonify({"error": "Original file not available on disk"}), 404

    download_name = buildDownloadFilename(
        title=upload.original_filename or upload.filename or "untitled",
        date=upload.created_at,
        kind="original",
        ext=os.path.splitext(upload.filename or "")[1].lstrip(".") or "bin",
    )
    return send_file(
        upload.file_path,
        as_attachment=True,
        download_name=download_name,
        mimetype="application/octet-stream",
    )


@api_bp.route("/uploads/by-id", methods=["POST"])
def create_upload_by_id():
    """Create a new upload from a media ID in the Goswami database.

    Looks up the media record by ID, builds the file path using
    MEDIA_ROOT_PREFIX/year/month/file_url, and creates an Upload record.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        media_id = data.get("media_id")
        if not media_id:
            return jsonify({"error": "media_id is required"}), 400

        # Look up the media record in the Goswami database
        record = GoswamiDBService.get_media_by_id(media_id)
        if not record:
            return jsonify({"error": f"Media with ID {media_id} not found"}), 404

        # Skip kirtans (category_id = 6) — they are just singing, no formatting needed
        if record.get("category_id") == 6:
            return jsonify({"error": f"Media {media_id} is a Kirtan (category 6) — skipped"}), 400

        if not record.get("file_url"):
            return jsonify({"error": f"Media {media_id} has no file_url"}), 400

        # Build the file path
        file_path = GoswamiDBService.build_file_path(record)

        if not os.path.exists(file_path):
            return jsonify({"error": f"Audio file not found at: {file_path}"}), 404

        # Get audio duration
        duration = (
            TranscribeService.get_audio_duration(file_path) if file_path else None
        )

        # Create upload record
        original_filename = os.path.basename(file_path)
        upload = Upload(
            filename=original_filename,
            original_filename=original_filename,
            file_path=file_path,
            source_url=f"goswami://media/{media_id}",
            file_size=os.path.getsize(file_path),
            duration_seconds=duration,
        )
        db.session.add(upload)
        db.session.commit()

        return jsonify(upload.to_dict()), 201

    except ConnectionError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Goswami DB Endpoints ============


@api_bp.route("/goswami/media/<int:media_id>", methods=["GET"])
def get_goswami_media(media_id):
    """Look up a media record by ID from the Goswami database."""
    try:
        record = GoswamiDBService.get_media_by_id(media_id)
        if not record:
            return jsonify({"error": f"Media with ID {media_id} not found"}), 404

        # Add computed file path info
        if record.get("file_url"):
            record["file_path"] = GoswamiDBService.build_file_path(record)
            record["file_exists"] = os.path.exists(record["file_path"])
        else:
            record["file_path"] = None
            record["file_exists"] = False

        # Format datetime for JSON
        if record.get("occurrence_date"):
            record["occurrence_date"] = record["occurrence_date"].isoformat()

        # Handle timedelta for duration field
        if record.get("duration") is not None and hasattr(
            record["duration"], "total_seconds"
        ):
            record["duration"] = record["duration"].total_seconds()

        return jsonify(record)

    except ConnectionError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/goswami/media/<int:media_id>/download", methods=["GET"])
def download_goswami_media(media_id):
    """Stream the original audio file for a Goswami media record.

    Filename convention (matches the client-side buildDownloadFilename()):
      <media.title>_<occurrence_date YYYY-MM-DD>-original.<ext>
    The browser sets its own filename from the Content-Disposition header.
    """
    from flask import send_file

    record = GoswamiDBService.get_media_by_id(media_id)
    if not record:
        return jsonify({"error": f"Media with ID {media_id} not found"}), 404

    if not record.get("file_url"):
        return jsonify({"error": "Media has no file_url"}), 400

    file_path = GoswamiDBService.build_file_path(record)
    if not os.path.exists(file_path):
        return jsonify({"error": "Audio file not found on disk"}), 404

    ext = os.path.splitext(record["file_url"])[1].lstrip(".") or "bin"
    download_name = buildDownloadFilename(
        title=record.get("title") or f"media_{media_id}",
        date=record.get("occurrence_date"),
        kind="original",
        ext=ext,
    )
    return send_file(
        file_path,
        as_attachment=True,
        download_name=download_name,
        mimetype="application/octet-stream",
    )


@api_bp.route("/goswami/search", methods=["GET"])
def search_goswami_media():
    """Search media records in the Goswami database by title or ID."""
    query = request.args.get("q", "").strip()
    limit = request.args.get("limit", 20, type=int)

    if not query:
        return jsonify({"error": 'Search query parameter "q" is required'}), 400

    try:
        results = GoswamiDBService.search_media(query, limit)

        # Format datetime for JSON
        for record in results:
            if record.get("occurrence_date"):
                record["occurrence_date"] = record["occurrence_date"].isoformat()

        return jsonify(results)

    except ConnectionError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Transcribe Endpoints ============


@api_bp.route("/transcribe", methods=["POST"])
def start_transcription():
    """Start a new transcription for an upload."""
    data = request.get_json()
    upload_id = data.get("upload_id")
    provider = data.get("provider", "whisper")
    model = data.get("model", "base")

    allowed_providers = current_app.config.get("TRANSCRIBE_PROVIDERS", {})
    if provider not in allowed_providers:
        return jsonify({"error": f"Unknown transcription provider: {provider}"}), 400
    allowed_models = allowed_providers[provider].get("models", [])
    if model not in allowed_models:
        return jsonify({"error": f"Unknown model '{model}' for transcription provider '{provider}'"}), 400

    upload = Upload.query.get_or_404(upload_id)

    # Create transcribe record
    transcribe = Transcribe(
        upload_id=upload_id, provider=provider, model=model, status="pending"
    )
    db.session.add(transcribe)
    db.session.commit()

    # Start async processing
    app = current_app._get_current_object()
    thread = threading.Thread(
        target=process_transcription_async,
        args=(app, transcribe.id, upload.file_path, provider, model),
    )
    thread.daemon = True
    thread.start()

    return jsonify(transcribe.to_dict()), 201


def process_transcription_async(app, transcribe_id, file_path, provider, model):
    """Process transcription in background thread."""
    with app.app_context():
        transcribe = Transcribe.query.get(transcribe_id)
        if not transcribe:
            return

        try:
            transcribe.status = "processing"
            transcribe.progress = 0.0
            db.session.commit()

            start_time = time.time()

            def progress_callback(progress):
                # Update progress in database
                from sqlalchemy import text

                with db.engine.connect() as conn:
                    conn.execute(
                        text(
                            "UPDATE transcribes SET progress = :progress WHERE id = :id"
                        ),
                        {"progress": progress, "id": transcribe_id},
                    )
                    conn.commit()

            text_result = TranscribeService.transcribe(
                file_path, provider, model, progress_callback=progress_callback
            )

            duration = time.time() - start_time

            transcribe.text = text_result
            transcribe.status = "completed"
            transcribe.progress = 100.0
            transcribe.duration_seconds = duration
            db.session.commit()

        except Exception as e:
            transcribe.status = "error"
            transcribe.error_message = str(e)
            db.session.commit()


@api_bp.route("/transcribe/<int:transcribe_id>/status", methods=["GET"])
def get_transcription_status(transcribe_id):
    """Get the status of a transcription."""
    db.session.expire_all()
    transcribe = Transcribe.query.get_or_404(transcribe_id)
    return jsonify(transcribe.to_dict())


@api_bp.route("/transcribe/<int:transcribe_id>", methods=["DELETE"])
def delete_transcription(transcribe_id):
    """Delete a transcription and all related content."""
    transcribe = Transcribe.query.get_or_404(transcribe_id)

    # Check if any content is indexed
    for content in transcribe.contents:
        if content.is_indexed:
            try:
                EmbeddingService.delete_by_content_id(content.id)
            except Exception as e:
                print(f"Error removing content from ChromaDB: {e}")

    db.session.delete(transcribe)
    db.session.commit()

    return jsonify({"message": "Transcription deleted"}), 200


# ============ Content (Format) Endpoints ============


@api_bp.route("/format", methods=["POST"])
def start_formatting():
    """Start formatting a transcription."""
    data = request.get_json()
    transcribe_id = data.get("transcribe_id")
    model_id = data.get("model_id")
    provider = data.get("provider", "anthropic")
    model = data.get("model", "claude-sonnet-4-20250514")
    context_length = data.get("context_length")

    transcribe = Transcribe.query.get_or_404(transcribe_id)

    if not transcribe.text:
        return jsonify({"error": "Transcription has no text to format"}), 400

    app = current_app._get_current_object()

    if model_id:
        # New model_id-based formatting
        fmt_model = FormatModel.query.get(model_id)
        if not fmt_model:
            return jsonify({"error": "Format model not found"}), 404

        model_config = FormatModelService.get_by_id(model_id)
        if not model_config:
            return jsonify({"error": "Could not load model configuration"}), 500

        model_dict = model_config.to_dict()

        content = Content(
            transcribe_id=transcribe_id,
            provider=model_dict.get("provider", ""),
            model=model_dict.get("name", ""),
            status="pending",
        )
        db.session.add(content)
        db.session.commit()

        # Only spawn background thread for non-streaming (batch/auto) mode.
        # For manual formatting the frontend immediately calls /stream, so we
        # skip the background thread here to avoid two threads racing.
        if not data.get("dry_run"):
            thread = threading.Thread(
                target=process_formatting_by_model_config,
                args=(app, content.id, transcribe.text, model_dict),
            )
            thread.daemon = True
            thread.start()

        return jsonify(content.to_dict()), 201
    else:
        # Legacy provider+model mode
        content = Content(
            transcribe_id=transcribe_id,
            provider=provider,
            model=model,
            status="pending",
        )
        db.session.add(content)
        db.session.commit()

        thread = threading.Thread(
            target=process_formatting_async,
            args=(app, content.id, transcribe.text, provider, model, context_length),
        )
        thread.daemon = True
        thread.start()

        return jsonify(content.to_dict()), 201


def process_formatting_async(
    app, content_id, raw_text, provider, model, context_length=None
):
    """Process formatting in background thread with progress tracking."""
    with app.app_context():
        content = Content.query.get(content_id)
        if not content:
            return

        try:
            content.status = "processing"
            content.progress = 0.0
            db.session.commit()

            start_time = time.time()

            # Use streaming for progress tracking (especially important for slow LM Studio)
            # Estimate expected output length based on input (formatted text is usually ~90-110% of input)
            input_length = len(raw_text)
            estimated_output_length = input_length  # conservative estimate
            received_length = [0]  # mutable container for closure
            last_progress_update = [0.0]  # throttle DB updates

            def progress_stream_callback(text_chunk):
                """Stream callback that also tracks progress."""
                received_length[0] += len(text_chunk)
                # Estimate progress: cap at 99% until done (reserve 100% for completion)
                if estimated_output_length > 0:
                    progress = min(
                        99.0, (received_length[0] / estimated_output_length) * 100
                    )
                else:
                    progress = 0.0

                # Throttle DB updates to every 2% change
                if progress - last_progress_update[0] >= 2.0:
                    last_progress_update[0] = progress
                    from sqlalchemy import text

                    with db.engine.connect() as conn:
                        conn.execute(
                            text(
                                "UPDATE contents SET progress = :progress WHERE id = :id"
                            ),
                            {"progress": progress, "id": content_id},
                        )
                        conn.commit()

            # Clean the raw transcription before sending to LLM for formatting
            cleaned_text = clean_transcript(raw_text)

            formatted_text = FormatService.format_text(
                cleaned_text,
                provider,
                model,
                stream_callback=progress_stream_callback,
                context_length=context_length,
            )
            duration = time.time() - start_time

            # Check for hallucination (repetitive patterns)
            is_halluc, pattern, count = HallucinationDetector.detect_repetition(formatted_text)

            if is_halluc:
                content.text = formatted_text
                content.status = "hallucinated"
                content.progress = 100.0
                content.duration_seconds = duration
                content.error_message = f"Repetitive hallucination detected: pattern repeated {count} times"
                content.format_stats = {
                    "avg_speed": len(formatted_text) / duration if duration > 0 else 0,
                    "format_time": duration,
                    "model": f"{provider}/{model}",
                    "hallucination": {
                        "type": "repetition",
                        "pattern": pattern,
                        "count": count,
                    },
                }
            else:
                content.text = formatted_text
                content.status = "completed"
                content.progress = 100.0
                content.duration_seconds = duration
                content.format_stats = {
                    "avg_speed": len(formatted_text) / duration if duration > 0 else 0,
                    "format_time": duration,
                    "model": f"{provider}/{model}",
                }
            db.session.commit()

        except Exception as e:
            content.status = "error"
            content.error_message = str(e)
            db.session.commit()


def process_formatting_by_model_config(app, content_id, raw_text, model_config):
    """Process formatting in background thread using a model config dict."""
    with app.app_context():
        content = Content.query.get(content_id)
        if not content:
            return

        try:
            content.status = "processing"
            content.progress = 0.0
            db.session.commit()

            start_time = time.time()

            # Use streaming for progress tracking (especially important for slow LM Studio)
            # Estimate expected output length based on input (formatted text is usually ~90-110% of input)
            input_length = len(raw_text)
            estimated_output_length = input_length  # conservative estimate
            received_length = [0]  # mutable container for closure
            last_progress_update = [0.0]  # throttle DB updates

            def progress_stream_callback(text_chunk):
                """Stream callback that also tracks progress."""
                received_length[0] += len(text_chunk)
                # Estimate progress: cap at 99% until done (reserve 100% for completion)
                if estimated_output_length > 0:
                    progress = min(
                        99.0, (received_length[0] / estimated_output_length) * 100
                    )
                else:
                    progress = 0.0

                # Throttle DB updates to every 2% change
                if progress - last_progress_update[0] >= 2.0:
                    last_progress_update[0] = progress
                    from sqlalchemy import text

                    with db.engine.connect() as conn:
                        conn.execute(
                            text(
                                "UPDATE contents SET progress = :progress WHERE id = :id"
                            ),
                            {"progress": progress, "id": content_id},
                        )
                        conn.commit()

            # Clean the raw transcription before sending to LLM for formatting
            cleaned_text = clean_transcript(raw_text)

            formatted_text = FormatService.format_text_by_model_config(
                model_config,
                cleaned_text,
                stream_callback=progress_stream_callback,
            )
            duration = time.time() - start_time

            # Check for hallucination (repetitive patterns)
            is_halluc, pattern, count = HallucinationDetector.detect_repetition(formatted_text)

            if is_halluc:
                content.text = formatted_text
                content.status = "hallucinated"
                content.progress = 100.0
                content.duration_seconds = duration
                content.error_message = f"Repetitive hallucination detected: pattern repeated {count} times"
                content.format_stats = {
                    "avg_speed": len(formatted_text) / duration if duration > 0 else 0,
                    "format_time": duration,
                    "model": f"{model_config.get('provider', '')}/{model_config.get('name', '')}",
                    "hallucination": {
                        "type": "repetition",
                        "pattern": pattern,
                        "count": count,
                    },
                }
            else:
                content.text = formatted_text
                content.status = "completed"
                content.progress = 100.0
                content.duration_seconds = duration
                content.format_stats = {
                    "avg_speed": len(formatted_text) / duration if duration > 0 else 0,
                    "format_time": duration,
                    "model": f"{model_config.get('provider', '')}/{model_config.get('name', '')}",
                }
            db.session.commit()

        except Exception as e:
            content.status = "error"
            content.error_message = str(e)
            db.session.commit()


@api_bp.route("/format/<int:content_id>/stream", methods=["POST"])
def format_with_streaming(content_id):
    """Format content with streaming response."""
    content = Content.query.get_or_404(content_id)
    transcribe = Transcribe.query.get_or_404(content.transcribe_id)

    if not transcribe.text:
        return jsonify({"error": "Transcription has no text to format"}), 400

    content.status = "processing"
    db.session.commit()

    # Load full model config for openai-compatible providers
    model_config = None
    if content.provider == "openai-compatible":
        fmt_model = FormatModel.query.filter_by(
            provider="openai-compatible", name=content.model
        ).first()
        if fmt_model:
            model_config = FormatModelService.get_by_id(fmt_model.id)

    # Shared data structures between stream_callback and the outer generator
    # stream_callback appends to output_buffer; generate() drains it in a loop.
    output_buffer = []  # list of SSE "data: ...\n\n" strings
    done_flag = [False]
    error_msg = [None]
    full_text = []
    abort_stream = [False]  # set by hallucination detector to kill the stream
    start_time = [None]

    # Hallucination detection state (initialized in generate() after raw_text is available)
    source_words = set()
    _hall_scores = []
    hallucination_info = [None]  # type: list  # stores {type, pattern, count} if repetition detected

    # Track thinking state for streaming
    in_thinking = [False]
    thinking_buffer = [""]

    def stream_callback(text_chunk):
        """Collect SSE data lines into output_buffer.  This is called by
        FormatService.format_text() in a tight loop, so we simply append
        strings — the outer generator drains output_buffer afterwards."""
        import re
        import re as _re

        full_text.append(text_chunk)
        segments = re.split(r"(</?think>)", text_chunk)

        for seg in segments:
            seg_bytes = seg.encode()
            # Check for opening tag: bytes = 3c 74 68 69 6e 6b 3e
            is_open = seg_bytes == b"\x3cthink>"
            # Check for closing tag: bytes = 3c 2f 74 68 69 6e 6b 3e
            is_close = seg_bytes == b"\x3c/think>"

            if is_open:
                if thinking_buffer[0]:
                    output_buffer.append(
                        "data: " + json.dumps({"thinking": thinking_buffer[0]}) + "\n\n"
                    )
                    thinking_buffer[0] = ""
                in_thinking[0] = True
                output_buffer.append(
                    ("data: " + json.dumps({"thinking": seg}) + "\n\n").encode()
                )
            elif is_close:
                if thinking_buffer[0]:
                    output_buffer.append(
                        "data: " + json.dumps({"thinking": thinking_buffer[0]}) + "\n\n"
                    )
                    thinking_buffer[0] = ""
                in_thinking[0] = False
                output_buffer.append(
                    ("data: " + json.dumps({"thinking": seg}) + "\n\n").encode()
                )
            elif in_thinking[0]:
                thinking_buffer[0] += seg
            else:
                # Hallucination check 1: compare output words against source words
                if not abort_stream[0] and source_words:
                    _words = _re.findall(r'\w+', seg.lower())
                    if len(_words) >= 3:
                        _overlap = sum(1 for w in _words if w in source_words) / len(_words)
                        _hall_scores.append(_overlap)
                        if len(_hall_scores) > 10:
                            _hall_scores.pop(0)
                        # Abort if 5+ consecutive segments score below 0.5 overlap
                        if (len(_hall_scores) >= 5
                                and all(s < 0.5 for s in _hall_scores[-5:])):
                            abort_stream[0] = True
                            hallucination_info[0] = {
                                "type": "divergence",
                                "pattern": None,
                                "count": None
                            }
                            output_buffer.append(
                                ("data: " + json.dumps({"hallucination":
                                    "Hallucination detected: output diverges from source text"}) + "\n\n").encode()
                            )
                            output_buffer.append(
                                ("data: " + json.dumps({"error":
                                    "Hallucination detected: output diverges from source text"}) + "\n\n").encode()
                            )
                            return

                # Hallucination check 2: detect long repetitive patterns
                if not abort_stream[0]:
                    accumulated = "".join(full_text)
                    is_halluc, pattern, count = HallucinationDetector.check_stream_buffer(accumulated)
                    if is_halluc:
                        abort_stream[0] = True
                        hallucination_info[0] = {
                            "type": "repetition",
                            "pattern": pattern,
                            "count": count
                        }
                        output_buffer.append(
                            ("data: " + json.dumps({
                                "hallucination": f"Repetitive hallucination detected: pattern '{pattern[:50]}...' repeated {count} times"
                            }) + "\n\n").encode()
                        )
                        output_buffer.append(
                            ("data: " + json.dumps({
                                "error": f"Repetitive hallucination detected"
                            }) + "\n\n").encode()
                        )
                        return

                output_buffer.append(
                    ("data: " + json.dumps({"chunk": seg}) + "\n\n").encode()
                )

    flask_app = current_app._get_current_object()

    # Capture data by value to avoid ORM session issues in background thread
    raw_text = transcribe.text
    provider = content.provider
    model_name = content.model

    def generate():
        try:
            start_time[0] = time.time()

            # Initialize hallucination detection with source text
            import re as _re
            # Populate the outer source_words set for use in stream_callback
            source_words.clear()
            source_words.update(_re.findall(r'\w+', raw_text.lower()))

            # Run formatting in a background thread while the generator loops,
            # draining output_buffer as new tokens arrive.
            import threading

            exc = [None]
            result_text = [None]

            def _run_format():
                with flask_app.app_context():
                    try:
                        ct = clean_transcript(raw_text)
                        if model_config:
                            result_text[0] = FormatService.format_text_by_model_config(
                                model_config.to_dict(),
                                ct,
                                stream_callback=stream_callback,
                            )
                        else:
                            result_text[0] = FormatService.format_text(
                                ct,
                                provider,
                                model_name,
                                stream_callback=stream_callback,
                            )
                    except Exception as e:
                        import traceback
                        current_app.logger.error(
                            f"Format error for content {content_id}: {e}\n{traceback.format_exc()}"
                        )
                        exc[0] = e

            worker = threading.Thread(target=_run_format, daemon=True)
            worker.start()

            # Send input length and model info first so frontend can calculate progress
            yield (
                "data: " + json.dumps({
                    "input_length": len(raw_text),
                    "provider": provider,
                    "model": model_name
                }) + "\n\n"
            ).encode()

            # Drain loop: yield buffered SSE data as it arrives
            while True:
                # Flush everything currently in the buffer
                while output_buffer:
                    yield output_buffer.pop(0)

                # If the worker has finished (done or error), break
                if abort_stream[0]:
                    error_msg[0] = "Formatting cancelled"
                    done_flag[0] = True
                    break
                if exc[0] is not None:
                    error_msg[0] = str(exc[0])
                    done_flag[0] = True
                    break
                if result_text[0] is not None:
                    done_flag[0] = True
                    break

                # Small sleep to avoid 100% CPU spin
                import time as _time

                _time.sleep(0.05)

            # Final flush (in case anything was appended in the last iteration)
            while output_buffer:
                yield output_buffer.pop(0)

            # Flush any remaining thinking buffer
            if thinking_buffer[0]:
                yield (
                    "data: " + json.dumps({"thinking": thinking_buffer[0]}) + "\n\n"
                ).encode()

            if error_msg[0] is not None:
                partial_text = FormatService._strip_think_tags("".join(full_text))
                with flask_app.app_context():
                    content_db = Content.query.get(content_id)
                    if abort_stream[0] and partial_text:
                        # Check if this was a hallucination detection
                        if hallucination_info[0] is not None:
                            content_db.text = partial_text
                            content_db.status = "hallucinated"
                            content_db.error_message = error_msg[0] + " (partial result saved)"
                            duration = time.time() - start_time[0]
                            content_db.format_stats = {
                                "avg_speed": len(partial_text) / duration if duration > 0 else 0,
                                "format_time": duration,
                                "model": f"{provider}/{model_name}",
                                "hallucination": hallucination_info[0],
                            }
                        else:
                            # Regular cancel (user abort, etc.)
                            content_db.text = partial_text
                            content_db.status = "error"
                            content_db.error_message = error_msg[0] + " (partial result saved)"
                    else:
                        content_db.status = "error"
                        content_db.error_message = error_msg[0]
                    db.session.commit()
                yield ("data: " + json.dumps({"error": error_msg[0]}) + "\n\n").encode()
                return

            duration = time.time() - start_time[0]

            # Save the final text (with thinking tags stripped)
            final_text = FormatService._strip_think_tags(result_text[0])
            with flask_app.app_context():
                content_db = Content.query.get(content_id)
                content_db.text = final_text
                content_db.status = "completed"
                content_db.duration_seconds = duration
                content_db.format_stats = {
                    "avg_speed": len(final_text) / duration if duration > 0 else 0,
                    "format_time": duration,
                    "model": f"{provider}/{model_name}",
                }
                db.session.commit()

            yield (
                "data: "
                + json.dumps({"done": True, "duration_seconds": duration})
                + "\n\n"
            ).encode()

        except Exception as e:
            partial_text = FormatService._strip_think_tags("".join(full_text))
            with flask_app.app_context():
                content_db = Content.query.get(content_id)
                if isinstance(e, ConnectionError) or "Cancelled" in str(e) or abort_stream[0]:
                    if partial_text:
                        content_db.text = partial_text
                    content_db.status = "error"
                    content_db.error_message = str(e) + " (partial result saved)"
                else:
                    content_db.status = "error"
                    content_db.error_message = str(e)
                db.session.commit()
            yield ("data: " + json.dumps({"error": str(e)}) + "\n\n").encode()

    response = Response(
        generate(),
        mimetype="text/event-stream",
        direct_passthrough=True,
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@api_bp.route("/format/<int:content_id>/status", methods=["GET"])
def get_format_status(content_id):
    """Get the status of a formatting job."""
    db.session.expire_all()
    content = Content.query.get_or_404(content_id)
    return jsonify(content.to_dict())


@api_bp.route("/format/<int:content_id>", methods=["DELETE"])
def delete_content(content_id):
    """Delete formatted content."""
    content = Content.query.get_or_404(content_id)

    if content.is_indexed:
        try:
            EmbeddingService.delete_by_content_id(content_id)
        except Exception as e:
            print(f"Error removing from ChromaDB: {e}")

    db.session.delete(content)
    db.session.commit()

    return jsonify({"message": "Content deleted"}), 200


# ============ Indexing Endpoints ============


@api_bp.route("/index", methods=["POST"])
def start_indexing():
    """Index formatted content to ChromaDB."""
    data = request.get_json()
    content_id = data.get("content_id")

    content = Content.query.get_or_404(content_id)
    transcribe = Transcribe.query.get_or_404(content.transcribe_id)
    upload = Upload.query.get_or_404(transcribe.upload_id)

    if not content.text:
        return jsonify({"error": "Content has no text to index"}), 400

    if upload.is_indexed:
        return jsonify({"error": "This upload is already indexed"}), 400

    try:
        start_time = time.time()

        # Index the content
        EmbeddingService.index_content(
            upload_id=upload.id,
            content_id=content.id,
            text=content.text,
            metadata={
                "filename": upload.filename,
                "transcribe_provider": transcribe.provider,
                "transcribe_model": transcribe.model,
                "format_provider": content.provider,
                "format_model": content.model,
            },
        )

        duration = time.time() - start_time

        # Mark as indexed
        content.is_indexed = True
        upload.is_indexed = True
        upload.index_duration_seconds = duration
        db.session.commit()

        return jsonify({"message": "Content indexed successfully"}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/index/<int:upload_id>", methods=["DELETE"])
def remove_index(upload_id):
    """Remove indexed content for an upload."""
    upload = Upload.query.get_or_404(upload_id)

    if not upload.is_indexed:
        return jsonify({"error": "Upload is not indexed"}), 400

    try:
        EmbeddingService.delete_by_upload_id(upload_id)

        # Update indexed flags
        upload.is_indexed = False
        for transcribe in upload.transcribes:
            for content in transcribe.contents:
                content.is_indexed = False
        db.session.commit()

        return jsonify({"message": "Index removed successfully"}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Configuration Endpoints ============


@api_bp.route("/config/providers", methods=["GET"])
def get_providers():
    """Get available providers and models."""
    config = {
        "transcribe": current_app.config.get("TRANSCRIBE_PROVIDERS", {}),
        "format": current_app.config.get("FORMAT_PROVIDERS", {}),
        "claude_models": current_app.config.get("CLAUDE_MODELS", {}),
    }

    # Try to get local provider models with info dynamically
    local_providers = ["lmstudio", "ollama", "vllm", "llama"]
    for provider in local_providers:
        try:
            models_info = FormatService.get_local_models_with_info(provider)
            if models_info:
                config["format"][provider]["models"] = [m["id"] for m in models_info]
                config["format"][provider]["models_info"] = models_info
            else:
                # Fallback to simple list
                if provider == "lmstudio":
                    models = FormatService.get_lmstudio_models()
                elif provider == "ollama":
                    models = FormatService.get_ollama_models()
                elif provider == "vllm":
                    models = FormatService.get_vllm_models()
                elif provider == "llama":
                    models = FormatService.get_llama_models()
                if models:
                    config["format"][provider]["models"] = models
        except Exception:
            pass

    return jsonify(config)


@api_bp.route("/config/preferences", methods=["GET"])
def get_preferences():
    """Get saved user preferences (last used provider/model)."""
    return jsonify(PreferencesService.get_all_preferences())


@api_bp.route("/config/preferences/transcribe", methods=["POST"])
def save_transcribe_preferences():
    """Save transcribe preferences."""
    data = request.get_json()
    provider = data.get("provider")
    model = data.get("model")
    if provider and model:
        PreferencesService.set_transcribe_preferences(provider, model)
        return jsonify({"success": True})
    return jsonify({"error": "provider and model are required"}), 400


@api_bp.route("/config/preferences/format", methods=["POST"])
def save_format_preferences():
    """Save format preferences."""
    data = request.get_json()
    model_id = data.get("model_id")
    provider = data.get("provider")
    model = data.get("model")

    if model_id:
        PreferencesService.set_format_preferences_by_model_id(model_id)
        return jsonify({"success": True})
    elif provider and model:
        PreferencesService.set_format_preferences(provider, model)
        return jsonify({"success": True})

    return jsonify({"error": "model_id or provider+model are required"}), 400


# ============ Format Model Endpoints ============


@api_bp.route("/config/format_models", methods=["GET"])
def get_format_models():
    """Return all enabled format models grouped by provider."""
    return jsonify(FormatModelService.get_enabled())


@api_bp.route("/config/openrouter/models", methods=["GET"])
def get_openrouter_model_catalog():
    """Return OpenRouter's model catalog for the model picker."""
    api_key = request.args.get("api_key") or current_app.config.get("OPENROUTER_API_KEY")
    if not api_key:
        return jsonify({"error": "OpenRouter API key is required"}), 400
    try:
        return jsonify({"models": FormatService.get_openrouter_models(api_key)})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@api_bp.route("/config/format_models/all", methods=["GET"])
def get_all_format_models():
    """Return ALL format models, including disabled ones."""
    models = FormatModel.query.all()
    return jsonify([m.to_dict() for m in models])


@api_bp.route("/config/format_models", methods=["POST"])
def create_format_model():
    """Create or update a format model."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    existing = FormatModel.query.filter_by(alias=data.get("alias")).first()
    model = FormatModelService.create_or_update(data)
    if existing:
        return jsonify(model.to_dict())
    return jsonify(model.to_dict()), 201


@api_bp.route("/config/format_models/<int:model_id>", methods=["PUT"])
def update_format_model(model_id):
    """Update a format model by ID."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    model = FormatModelService.update(model_id, data)
    if not model:
        return jsonify({"error": "Format model not found"}), 404
    return jsonify(model.to_dict())


@api_bp.route("/config/format_models/<int:model_id>", methods=["DELETE"])
def delete_format_model(model_id):
    """Delete a format model by ID."""
    if FormatModelService.delete(model_id):
        return jsonify({"success": True}), 200
    return jsonify({"error": "Format model not found"}), 404


@api_bp.route("/config/format_models/<int:model_id>/toggle", methods=["POST"])
def toggle_format_model(model_id):
    """Toggle enabled status of a format model."""
    model = FormatModelService.toggle_enabled(model_id)
    if not model:
        return jsonify({"error": "Format model not found"}), 404
    return jsonify(model.to_dict())


# ============ LM Studio Endpoints ============


@api_bp.route("/lmstudio/models", methods=["GET"])
def get_lmstudio_models():
    """Get loaded LM Studio models with info."""
    try:
        models_info = FormatService.get_lmstudio_models_with_info()
        return jsonify({"models": models_info})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/lmstudio/unload", methods=["POST"])
def unload_lmstudio_models():
    """Unload all loaded LM Studio models."""
    try:
        success = FormatService.unload_lmstudio_models()
        return jsonify({"success": success})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/lmstudio/load", methods=["POST"])
def load_lmstudio_model():
    """Load a specific LM Studio model with optional context length."""
    try:
        data = request.get_json()
        model_id = data.get("model_id")
        context_length = data.get("context_length")

        if not model_id:
            return jsonify({"error": "model_id is required"}), 400

        # Unload existing models first
        FormatService.unload_lmstudio_models()

        # Load the new model
        success = FormatService.load_lmstudio_model(model_id, context_length)
        return jsonify({"success": success})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Generic Local Provider Endpoints (Ollama, vLLM, Llama.cpp) ============


@api_bp.route("/<provider>/models", methods=["GET"])
def get_local_models(provider):
    """Get loaded models from a local provider (ollama, vllm, llama)."""
    if provider not in ["ollama", "vllm", "llama"]:
        return jsonify({"error": "Invalid provider"}), 400

    try:
        models_info = FormatService.get_local_models_with_info(provider)
        return jsonify({"models": models_info})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/<provider>/unload", methods=["POST"])
def unload_local_models(provider):
    """Unload all loaded models from a local provider."""
    if provider not in ["ollama", "vllm", "llama"]:
        return jsonify({"error": "Invalid provider"}), 400

    try:
        # For Ollama, vLLM, and Llama.cpp - models are typically server-managed
        # Just return success since they handle model loading differently
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/<provider>/load", methods=["POST"])
def load_local_model(provider):
    """Load a specific model on a local provider (informational - models are typically auto-loaded)."""
    if provider not in ["ollama", "vllm", "llama"]:
        return jsonify({"error": "Invalid provider"}), 400

    try:
        data = request.get_json()
        model_id = data.get("model_id")
        context_length = data.get("context_length")

        if not model_id:
            return jsonify({"error": "model_id is required"}), 400

        # For Ollama, vLLM, and Llama.cpp - models are typically managed by the server
        # The model will be automatically loaded when you make the first request
        # Just return success as the model should be available on the server
        return jsonify(
            {
                "success": True,
                "message": f"Model {model_id} will be loaded by {provider} server",
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Search Endpoints ============


@api_bp.route("/search", methods=["GET"])
def search():
    """Search indexed content."""
    query = request.args.get("q", "").strip()
    n_results = request.args.get("limit", 20, type=int)

    if not query:
        return jsonify([])

    try:
        results = EmbeddingService.search(query, n_results=n_results)

        # Enrich results with upload info
        enriched_results = []
        seen_uploads = set()

        for result in results:
            upload_id = result["metadata"].get("upload_id")
            if upload_id and upload_id not in seen_uploads:
                upload = Upload.query.get(upload_id)
                if upload:
                    enriched_results.append(
                        {
                            "upload": upload.to_dict(),
                            "score": result["score"],
                            "snippet": result["document"][:300] + "..."
                            if len(result["document"]) > 300
                            else result["document"],
                        }
                    )
                    seen_uploads.add(upload_id)

        return jsonify(enriched_results)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============ Settings Endpoints ============


@api_bp.route("/settings/prompt", methods=["GET"])
def get_system_prompt():
    """Get current system prompt (custom or default)."""
    custom_prompt = PreferencesService.get_system_prompt()
    default_prompt = FormatService.SYSTEM_PROMPT
    return jsonify(
        {
            "custom_prompt": custom_prompt,
            "default_prompt": default_prompt,
            "is_custom": custom_prompt is not None,
        }
    )


@api_bp.route("/settings/prompt", methods=["POST"])
def set_system_prompt():
    """Set custom system prompt."""
    data = request.get_json()
    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400

    # Save current prompt to history before updating
    current_prompt = PreferencesService.get_system_prompt()
    if current_prompt:
        PreferencesService.add_prompt_to_history(current_prompt)

    PreferencesService.set_system_prompt(prompt)
    return jsonify({"success": True, "message": "Prompt saved"})


@api_bp.route("/settings/prompt/history", methods=["GET"])
def get_prompt_history():
    """Get prompt history list."""
    history = PreferencesService.get_prompt_history()
    return jsonify({"history": history})


@api_bp.route("/settings/prompt/history/<int:index>", methods=["POST"])
def select_prompt_from_history(index):
    """Select a prompt from history and set it as current."""
    # Save current prompt to history before switching
    current_prompt = PreferencesService.get_system_prompt()
    if current_prompt:
        PreferencesService.add_prompt_to_history(current_prompt)

    prompt = PreferencesService.get_prompt_from_history(index)
    if prompt is None:
        return jsonify({"error": "Invalid history index"}), 404

    PreferencesService.set_system_prompt(prompt)
    return jsonify({"success": True, "prompt": prompt})


@api_bp.route("/settings/prompt/history/<int:index>", methods=["DELETE"])
def delete_prompt_from_history(index):
    """Delete a prompt from history."""
    success = PreferencesService.delete_prompt_from_history(index)
    if not success:
        return jsonify({"error": "Invalid history index"}), 404
    return jsonify({"success": True})


@api_bp.route("/settings/prompt", methods=["DELETE"])
def reset_system_prompt():
    """Reset to default system prompt."""
    PreferencesService.clear_system_prompt()
    return jsonify({"success": True, "message": "Prompt reset to default"})


# ============ Batch Format (Goswami DB) Endpoints ============

# In-memory worker state for batch formatting
batch_format_workers = []
batch_format_running = False
batch_format_total = 0
batch_format_completed = 0
batch_format_lock = threading.Lock()
batch_work_queue = None  # Module-level queue for worker threads
batch_format_vllm_url = ""
batch_format_model = ""
batch_format_model_config = None  # Model config dict when using model_id
batch_format_total_media_duration = 0.0  # Sum of media durations for all pending items
batch_format_completed_media_duration = (
    0.0  # Sum of media durations for completed items
)
batch_format_completed_elapsed = 0.0  # Sum of wall-clock durations for completed items
batch_format_stop_after_current = False  # When True, workers stop after finishing the current media


@api_bp.route("/batch/media", methods=["GET"])
def list_goswami_media():
    """List media from Goswami DB with pagination and filters."""
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 20, type=int)
    lang = request.args.get("lang", None)
    has_text = request.args.get("has_text", None)
    has_transcribe_txt = request.args.get("has_transcribe_txt", None)
    has_draft = request.args.get("has_draft", None)
    id_filter = request.args.get("id", None)
    title_filter = request.args.get("title", None)
    status_filter = request.args.get("status", None)
    order_by = request.args.get("order_by", "id")
    order_dir = request.args.get("order_dir", "desc")

    if has_text == "true":
        has_text = True
    elif has_text == "false":
        has_text = False
    elif has_text:
        has_text = None

    if has_transcribe_txt == "true":
        has_transcribe_txt = True
    elif has_transcribe_txt == "false":
        has_transcribe_txt = False
    elif has_transcribe_txt:
        has_transcribe_txt = None

    if has_draft == "true":
        has_draft = True
    elif has_draft == "false":
        has_draft = False
    elif has_draft:
        has_draft = None

    try:
        result = GoswamiDBService.list_media(
            page=page,
            per_page=per_page,
            lang_filter=lang,
            has_text=has_text,
            has_transcribe_txt=has_transcribe_txt,
            has_draft=has_draft,
            id_filter=id_filter,
            title_filter=title_filter,
            status_filter=status_filter,
            order_by=order_by,
            order_dir=order_dir,
        )
        return jsonify(result)
    except ConnectionError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Track batch start time for wall-clock-based ETA
batch_format_start_time = None


@api_bp.route("/batch/workers", methods=["GET"])
def get_batch_workers():
    """Get current worker states and batch progress with speed and ETA."""
    global batch_format_running, batch_format_stop_after_current
    with batch_format_lock:
        # If stop-after-current was requested and no worker is actively processing,
        # consider the batch finished and reset the flag.
        if (
            batch_format_stop_after_current
            and not any(w["status"] == "running" for w in batch_format_workers)
        ):
            batch_format_running = False
            batch_format_stop_after_current = False

        avg_speed = None
        eta_seconds = None
        if batch_format_completed_media_duration > 0 and batch_format_start_time:
            # Use wall-clock time for overall throughput (accounts for parallelism)
            wall_elapsed = time.time() - batch_format_start_time
            if wall_elapsed > 0:
                # Overall speed: how many media-seconds processed per wall-clock second
                avg_speed = batch_format_completed_media_duration / wall_elapsed
                remaining_media_duration = (
                    batch_format_total_media_duration
                    - batch_format_completed_media_duration
                )
                if avg_speed > 0 and remaining_media_duration > 0:
                    eta_seconds = remaining_media_duration / avg_speed

        response_data = {
            "running": batch_format_running,
            "workers": batch_format_workers[:],
            "total": batch_format_total,
            "completed": batch_format_completed,
            "avg_speed": round(avg_speed, 1) if avg_speed else None,
            "eta_seconds": round(eta_seconds, 0) if eta_seconds else None,
            "total_media_duration": round(batch_format_total_media_duration, 1),
            "stop_after_current": batch_format_stop_after_current,
            "completed_media_duration": round(
                batch_format_completed_media_duration, 1
            ),
        }
        
        # Log for debugging
        current_app.logger.info(
            f"[batch/workers] running={batch_format_running}, "
            f"total={batch_format_total}, completed={batch_format_completed}, "
            f"workers_count={len(batch_format_workers)}"
        )
        
        return jsonify(response_data)


@api_bp.route("/batch/start", methods=["POST"])
def start_batch_format():
    """Start batch formatting for all eligible media."""
    global \
        batch_format_running, \
        batch_format_total, \
        batch_format_completed, \
        batch_format_workers
    data = request.get_json() or {}
    num_workers = data.get("workers", 1)
    model_id = data.get("model_id")

    global \
        batch_format_total_media_duration, \
        batch_format_completed_media_duration, \
        batch_format_completed_elapsed, \
        batch_format_start_time, \
        batch_format_model_config, \
        batch_format_stop_after_current

    with batch_format_lock:
        if batch_format_running:
            return jsonify({"error": "Batch formatting already running"}), 400
        batch_format_stop_after_current = False

        # Determine model config: prefer model_id, fall back to legacy vLLM mode
        model_config = None
        legacy_model = None

        if model_id:
            fmt_model = FormatModel.query.get(model_id)
            if not fmt_model:
                return jsonify({"error": "Format model not found"}), 404

            model_config_obj = FormatModelService.get_by_id(model_id)
            if not model_config_obj:
                return jsonify({"error": "Could not load model configuration"}), 500

            model_config = model_config_obj.to_dict()
            batch_format_model_config = model_config
        else:
            batch_format_model_config = None
            # Legacy vLLM path
            vllm_url = data.get("vllm_url", "") or current_app.config.get(
                "VLLM_BASE_URL", "http://localhost:8000/v1"
            )
            legacy_model = data.get("model", "") or ""

            # If no model specified, try to get from vLLM server
            if not legacy_model:
                models = GoswamiDBService.get_vllm_models()
                if not models:
                    return jsonify({"error": "No vLLM models available"}), 503
                legacy_model = models[0]

            # Store for workers
            global batch_format_vllm_url, batch_format_model
            batch_format_vllm_url = vllm_url
            batch_format_model = legacy_model

        pending = GoswamiDBService.get_pending_formatting_media(limit=999999)
        if not pending:
            return jsonify({"message": "No media needs formatting", "count": 0})

        # Calculate total media duration for ETA estimation
        total_dur = 0.0
        for item in pending:
            d = item.get("duration")
            if d is not None:
                if hasattr(d, "total_seconds"):
                    d = d.total_seconds()
                try:
                    total_dur += float(d)
                except (TypeError, ValueError):
                    pass
        batch_format_total_media_duration = total_dur
        batch_format_completed_media_duration = 0.0
        batch_format_completed_elapsed = 0.0

        batch_format_running = True
        batch_format_start_time = time.time()
        batch_format_total = len(pending)
        batch_format_completed = 0
        batch_format_workers = [
            {
                "id": i,
                "status": "idle",
                "media_id": None,
                "title": None,
                "start_time": None,
                "end_time": None,
                "duration": None,
                "speed": None,
                "error": None,
                "progress": None,
                "media_duration": None,
                "stream_text": "",
            }
            for i in range(num_workers)
        ]

    import queue

    batch_work_queue = queue.Queue()
    for item in pending:
        batch_work_queue.put(item)

    # Capture app reference while still in request context
    flask_app = current_app._get_current_object()

    def worker_func(worker_id):
        global batch_format_completed, batch_format_running, batch_format_total, batch_format_stop_after_current
        while True:
            with batch_format_lock:
                if batch_format_stop_after_current:
                    break
            try:
                item = batch_work_queue.get(timeout=2)
            except Exception:
                break

            media_id = item["id"]
            title = item.get("title", f"Media {media_id}")
            transcribe_txt = item.get("transcribe_txt", "")
            media_duration = item.get("duration")

            # Convert timedelta to seconds if needed
            if media_duration is not None and hasattr(media_duration, "total_seconds"):
                media_duration = media_duration.total_seconds()

            with batch_format_lock:
                for w in batch_format_workers:
                    if w["id"] == worker_id:
                        w["status"] = "running"
                        w["media_id"] = media_id
                        w["title"] = title
                        w["start_time"] = time.time()
                        w["error"] = None
                        w["progress"] = 0
                        w["media_duration"] = media_duration
                        w["stream_text"] = ""
                        break

            with flask_app.app_context():
                # Atomically claim this item to prevent race with other workers
                if not GoswamiDBService.claim_media_for_formatting(media_id):
                    # Another worker already claimed this item, skip it
                    batch_work_queue.task_done()
                    continue

                start_time = time.time()

                # Use streaming callback for progress tracking (same as manual formatting)
                input_length = len(transcribe_txt)
                received_length = [0]
                last_progress_update = [0.0]

                def batch_stream_callback(text_chunk):
                    received_length[0] += len(text_chunk)
                    if input_length > 0:
                        progress = min(99.0, (received_length[0] / input_length) * 100)
                    else:
                        progress = 0.0
                    # Update worker progress (throttle to every 2%)
                    if progress - last_progress_update[0] >= 2.0:
                        last_progress_update[0] = progress
                        with batch_format_lock:
                            for w in batch_format_workers:
                                if w["id"] == worker_id:
                                    w["progress"] = round(progress, 1)
                                    break
                    # Accumulate raw streamed text for the live popup (unthrottled)
                    with batch_format_lock:
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["stream_text"] += text_chunk
                                break

                # Clean the raw transcription before sending to LLM for formatting
                cleaned_text = clean_transcript(transcribe_txt)

                try:
                    if batch_format_model_config:
                        formatted = FormatService.format_text_by_model_config(
                            batch_format_model_config,
                            cleaned_text,
                            stream_callback=batch_stream_callback,
                        )
                    else:
                        formatted = FormatService.format_text(
                            cleaned_text,
                            "vllm",
                            legacy_model,
                            stream_callback=batch_stream_callback,
                        )
                    duration = time.time() - start_time
                    speed = len(transcribe_txt) / duration if duration > 0 else 0

                    GoswamiDBService.update_draft(media_id, formatted)
                    GoswamiDBService.update_transcribe_status(
                        media_id, "finished_formatting"
                    )

                    with batch_format_lock:
                        global \
                            batch_format_completed_media_duration, \
                            batch_format_completed_elapsed
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["status"] = "idle"
                                w["end_time"] = time.time()
                                w["duration"] = round(duration, 2)
                                w["speed"] = round(speed, 1)
                                w["media_id"] = None
                                w["title"] = None
                                w["start_time"] = None
                                w["progress"] = 100
                                w["media_duration"] = None
                                batch_format_completed += 1
                                # Track for ETA: accumulate media duration and elapsed time
                                if media_duration and media_duration > 0:
                                    batch_format_completed_media_duration += (
                                        media_duration
                                    )
                                    batch_format_completed_elapsed += duration
                                break

                except Exception as e:
                    duration = time.time() - start_time
                    with batch_format_lock:
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["status"] = "error"
                                w["error"] = str(e)
                                w["end_time"] = time.time()
                                w["duration"] = round(duration, 2)
                                w["media_id"] = None
                                w["title"] = None
                                w["start_time"] = None
                                w["progress"] = None
                                w["media_duration"] = None
                                batch_format_completed += 1
                                # Still track for ETA even on error
                                if media_duration and media_duration > 0:
                                    batch_format_completed_media_duration += (
                                        media_duration
                                    )
                                    batch_format_completed_elapsed += duration
                                break
                    try:
                        GoswamiDBService.update_transcribe_status(media_id, None)
                    except Exception:
                        pass

                batch_work_queue.task_done()

    for i in range(num_workers):
        t = threading.Thread(target=worker_func, args=(i,), daemon=True)
        t.start()

    return jsonify(
        {
            "message": f"Started batch formatting with {num_workers} workers",
            "total": batch_format_total,
        }
    )


@api_bp.route("/batch/stop", methods=["POST"])
def stop_batch_format():
    """Stop the batch formatting process."""
    global batch_format_running, batch_format_workers
    with batch_format_lock:
        if not batch_format_running:
            return jsonify({"message": "No batch formatting running"})
        batch_format_running = False
        for w in batch_format_workers:
            w["status"] = "stopped"
    return jsonify({"message": "Batch formatting stopped"})


@api_bp.route("/batch/stop_after_current", methods=["POST"])
def stop_batch_after_current():
    """Stop the batch after the currently-processing media finishes."""
    global batch_format_stop_after_current
    with batch_format_lock:
        if not batch_format_running:
            return jsonify({"error": "No batch formatting running"}), 400
        batch_format_stop_after_current = True
    return jsonify({"message": "Will stop after the current media"})


@api_bp.route("/batch/worker/<int:worker_id>/stream", methods=["GET"])
def get_batch_worker_stream(worker_id):
    """Get the live streamed formatting text for a batch worker."""
    with batch_format_lock:
        if worker_id < 0 or worker_id >= len(batch_format_workers):
            return jsonify({"error": "Worker not found"}), 404
        w = batch_format_workers[worker_id]
        return jsonify(
            {
                "worker_id": worker_id,
                "media_id": w.get("media_id"),
                "title": w.get("title"),
                "status": w.get("status"),
                "text": w.get("stream_text", ""),
                "running": batch_format_running,
            }
        )


@api_bp.route("/batch/worker/add", methods=["POST"])
def add_batch_worker():
    """Add a new worker to the batch formatting pool."""
    global \
        batch_format_running, \
        batch_format_workers, \
        batch_format_completed, \
        batch_format_total
    data = request.get_json() or {}
    num_new = data.get("count", 1)

    with batch_format_lock:
        if not batch_format_running:
            return jsonify({"error": "No batch formatting running"}), 400

        new_start = len(batch_format_workers)
        for i in range(new_start, new_start + num_new):
            batch_format_workers.append(
                {
                    "id": i,
                    "status": "idle",
                    "media_id": None,
                    "title": None,
                    "start_time": None,
                    "end_time": None,
                    "duration": None,
                    "speed": None,
                    "error": None,
                    "progress": None,
                    "media_duration": None,
                    "stream_text": "",
                }
            )

    # Capture app reference while still in request context
    flask_app2 = current_app._get_current_object()

    def new_worker_func(worker_id):
        global batch_format_completed, batch_format_running, batch_format_total, batch_format_stop_after_current
        while True:
            with batch_format_lock:
                if not batch_format_running or batch_format_stop_after_current:
                    break

            with flask_app2.app_context():
                # Get fresh list of pending items and atomically claim one
                item = None
                try:
                    pending = GoswamiDBService.get_pending_formatting_media(limit=10)
                    for candidate in pending:
                        if GoswamiDBService.claim_media_for_formatting(candidate["id"]):
                            item = candidate
                            break
                except Exception:
                    time.sleep(2)
                    continue

                if not item:
                    with batch_format_lock:
                        if batch_format_completed >= batch_format_total:
                            break
                    time.sleep(2)
                    continue
                media_id = item["id"]
                title = item.get("title", f"Media {media_id}")
                transcribe_txt = item.get("transcribe_txt", "")
                media_duration = item.get("duration")

                # Convert timedelta to seconds if needed
                if media_duration is not None and hasattr(
                    media_duration, "total_seconds"
                ):
                    media_duration = media_duration.total_seconds()

                model_config_active = batch_format_model_config
                model_name = batch_format_model
                if not model_config_active and not model_name:
                    with batch_format_lock:
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["status"] = "error"
                                w["error"] = "No model configured"
                                break
                    continue

                with batch_format_lock:
                    for w in batch_format_workers:
                        if w["id"] == worker_id:
                            w["status"] = "running"
                            w["media_id"] = media_id
                            w["title"] = title
                            w["start_time"] = time.time()
                            w["error"] = None
                            w["progress"] = 0
                            w["media_duration"] = media_duration
                            w["stream_text"] = ""
                            break

                # Note: claim_media_for_formatting already set transcribe_status to 'started_formatting'

                start_time = time.time()

                # Use streaming callback for progress tracking (same as manual formatting)
                input_length = len(transcribe_txt)
                received_length = [0]
                last_progress_update = [0.0]

                def new_batch_stream_callback(text_chunk):
                    received_length[0] += len(text_chunk)
                    if input_length > 0:
                        progress = min(99.0, (received_length[0] / input_length) * 100)
                    else:
                        progress = 0.0
                    if progress - last_progress_update[0] >= 2.0:
                        last_progress_update[0] = progress
                        with batch_format_lock:
                            for w in batch_format_workers:
                                if w["id"] == worker_id:
                                    w["progress"] = round(progress, 1)
                                    break
                    # Accumulate raw streamed text for the live popup (unthrottled)
                    with batch_format_lock:
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["stream_text"] += text_chunk
                                break

                # Clean the raw transcription before sending to LLM for formatting
                cleaned_text = clean_transcript(transcribe_txt)

                try:
                    if model_config_active:
                        formatted = FormatService.format_text_by_model_config(
                            model_config_active,
                            cleaned_text,
                            stream_callback=new_batch_stream_callback,
                        )
                    else:
                        formatted = FormatService.format_text(
                            cleaned_text,
                            "vllm",
                            model_name,
                            stream_callback=new_batch_stream_callback,
                        )
                    duration = time.time() - start_time
                    speed = len(transcribe_txt) / duration if duration > 0 else 0

                    GoswamiDBService.update_draft(media_id, formatted)
                    GoswamiDBService.update_transcribe_status(
                        media_id, "finished_formatting"
                    )

                    with batch_format_lock:
                        global \
                            batch_format_completed_media_duration, \
                            batch_format_completed_elapsed
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["status"] = "idle"
                                w["end_time"] = time.time()
                                w["duration"] = round(duration, 2)
                                w["speed"] = round(speed, 1)
                                w["media_id"] = None
                                w["title"] = None
                                w["start_time"] = None
                                w["progress"] = 100
                                w["media_duration"] = None
                                batch_format_completed += 1
                                if media_duration and media_duration > 0:
                                    batch_format_completed_media_duration += (
                                        media_duration
                                    )
                                    batch_format_completed_elapsed += duration
                                break

                except Exception as e:
                    duration = time.time() - start_time
                    with batch_format_lock:
                        for w in batch_format_workers:
                            if w["id"] == worker_id:
                                w["status"] = "error"
                                w["error"] = str(e)
                                w["end_time"] = time.time()
                                w["duration"] = round(duration, 2)
                                w["media_id"] = None
                                w["title"] = None
                                w["start_time"] = None
                                w["progress"] = None
                                w["media_duration"] = None
                                batch_format_completed += 1
                                if media_duration and media_duration > 0:
                                    batch_format_completed_media_duration += (
                                        media_duration
                                    )
                                    batch_format_completed_elapsed += duration
                                break
                    try:
                        GoswamiDBService.update_transcribe_status(media_id, None)
                    except Exception:
                        pass

    for i in range(new_start, new_start + num_new):
        t = threading.Thread(target=new_worker_func, args=(i,), daemon=True)
        t.start()

    return jsonify(
        {
            "message": f"Added {num_new} workers",
            "total_workers": len(batch_format_workers),
        }
    )


@api_bp.route("/batch/worker/<int:worker_id>/stop", methods=["POST"])
def stop_single_worker(worker_id):
    """Stop a specific worker."""
    with batch_format_lock:
        for w in batch_format_workers:
            if w["id"] == worker_id:
                w["status"] = "stopped"
                return jsonify({"message": f"Worker {worker_id} stopped"})
        return jsonify({"error": f"Worker {worker_id} not found"}), 404


@api_bp.route("/batch/vllm/models", methods=["GET"])
def get_batch_vllm_models():
    """Get available vLLM models for batch formatting."""
    models = GoswamiDBService.get_vllm_models()
    return jsonify({"models": models})


# ============ Multimodal Transcribe+Format Endpoints ============


@api_bp.route("/multimodal/status", methods=["GET"])
def multimodal_status():
    """Check if the multimodal endpoint is available."""
    available = MultimodalTranscribeService.is_available()
    base_url = current_app.config.get("MULTIMODAL_BASE_URL", "")
    model = current_app.config.get("MULTIMODAL_MODEL", "")
    return jsonify({
        "available": available,
        "base_url": base_url,
        "model": model,
    })


@api_bp.route("/multimodal/transcribe", methods=["POST"])
def start_multimodal_transcription():
    """Start a multimodal transcribe+format for an upload (single prompt)."""
    data = request.get_json()
    upload_id = data.get("upload_id")
    prompt = data.get("prompt")  # Optional custom prompt
    max_tokens = data.get("max_tokens", 4096)

    upload = Upload.query.get_or_404(upload_id)

    # Create transcribe record
    transcribe = Transcribe(
        upload_id=upload_id,
        provider="multimodal",
        model=current_app.config.get("MULTIMODAL_MODEL", "gemma-4-12B-it"),
        status="pending",
    )
    db.session.add(transcribe)
    db.session.commit()

    # Start async processing
    app = current_app._get_current_object()
    thread = threading.Thread(
        target=process_multimodal_transcription_async,
        args=(app, transcribe.id, upload.file_path, prompt, max_tokens),
    )
    thread.daemon = True
    thread.start()

    return jsonify(transcribe.to_dict()), 201


def process_multimodal_transcription_async(app, transcribe_id, file_path, prompt, max_tokens):
    """Process multimodal transcription in background thread."""
    with app.app_context():
        transcribe = Transcribe.query.get(transcribe_id)
        if not transcribe:
            return

        try:
            transcribe.status = "processing"
            transcribe.progress = 0.0
            db.session.commit()

            start_time = time.time()

            def progress_callback(progress):
                from sqlalchemy import text
                with db.engine.connect() as conn:
                    conn.execute(
                        text("UPDATE transcribes SET progress = :progress WHERE id = :id"),
                        {"progress": progress, "id": transcribe_id},
                    )
                    conn.commit()

            text_result = MultimodalTranscribeService.transcribe_and_format(
                file_path,
                prompt=prompt,
                progress_callback=progress_callback,
                max_tokens=max_tokens,
            )

            duration = time.time() - start_time

            transcribe.text = text_result
            transcribe.status = "completed"
            transcribe.progress = 100.0
            transcribe.duration_seconds = duration
            db.session.commit()

        except Exception as e:
            transcribe.status = "error"
            transcribe.error_message = str(e)
            db.session.commit()


# ============ Provider Account Endpoints ============


@api_bp.route("/provider-accounts", methods=["GET"])
def list_provider_accounts():
    """List all provider accounts."""
    from app.services.provider_account_service import ProviderAccountService
    accounts = ProviderAccountService.get_all()
    return jsonify([a.to_dict() for a in accounts])


@api_bp.route("/provider-accounts", methods=["POST"])
def create_provider_account():
    """Create or update a provider account."""
    from app.services.provider_account_service import ProviderAccountService
    data = request.get_json()
    if not data or not data.get("name") or not data.get("provider") or not data.get("api_key"):
        return jsonify({"error": "name, provider, and api_key are required"}), 400
    try:
        account = ProviderAccountService.create_or_update(data)
        return jsonify(account.to_dict()), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/provider-accounts/<int:account_id>", methods=["GET"])
def get_provider_account(account_id):
    """Get a single provider account (with raw API key for authorized use)."""
    from app.services.provider_account_service import ProviderAccountService
    account = ProviderAccountService.get_by_id(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404
    return jsonify(account.to_dict_raw())


@api_bp.route("/provider-accounts/<int:account_id>", methods=["PUT"])
def update_provider_account(account_id):
    """Update a provider account."""
    from app.services.provider_account_service import ProviderAccountService
    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    try:
        account = ProviderAccountService.update(account_id, data)
        if not account:
            return jsonify({"error": "Account not found"}), 404
        return jsonify(account.to_dict())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/provider-accounts/<int:account_id>", methods=["DELETE"])
def delete_provider_account(account_id):
    """Delete a provider account."""
    from app.services.provider_account_service import ProviderAccountService
    try:
        success = ProviderAccountService.delete(account_id)
        if not success:
            return jsonify({"error": "Account not found"}), 404
        return jsonify({"message": "Account deleted"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/provider-accounts/<int:account_id>/toggle", methods=["POST"])
def toggle_provider_account(account_id):
    """Toggle enabled status of a provider account."""
    from app.services.provider_account_service import ProviderAccountService
    try:
        account = ProviderAccountService.toggle_enabled(account_id)
        if not account:
            return jsonify({"error": "Account not found"}), 404
        return jsonify(account.to_dict())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/provider-accounts/<int:account_id>/reset-cost", methods=["POST"])
def reset_provider_account_cost(account_id):
    """Reset cost tracking for a provider account."""
    from app.services.provider_account_service import ProviderAccountService
    from datetime import datetime
    account = ProviderAccountService.get_by_id(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404
    account.total_cost = 0.0
    account.total_input_tokens = 0
    account.total_output_tokens = 0
    account.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify(account.to_dict())
