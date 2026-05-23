import time
from datetime import timedelta

from flask import Blueprint, abort, make_response, render_template, request

from app.models.upload import Content, Transcribe

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Home page with uploads table and wizard controls."""
    resp = make_response(render_template("index_new.html", t=time.time()))
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@main_bp.route("/transcription/<int:id>")
def view_transcription(id):
    """View a single transcription - redirects to content view."""
    # Legacy route - try to find corresponding content
    content = Content.query.get(id)
    if content:
        return render_template("transcription.html", transcription=content)
    # Try to find transcribe
    transcribe = Transcribe.query.get(id)
    if transcribe:
        return render_template("transcription.html", transcription=transcribe)
    abort(404)


@main_bp.route("/media")
def media():
    """Media page - Goswami DB media listing with batch formatting."""
    return render_template("media.html")
