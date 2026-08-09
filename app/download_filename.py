"""Server-side helpers for download filenames.

Mirrors the JS implementation in `app/templates/_download_helpers.html` so the
backend can also produce canonical filenames (e.g. for the Content-Disposition
header on `/api/uploads/<id>/download`).

Convention (per user request, 2026-08):
  <title>_<YYYY-MM-DD>.txt            — raw transcription (no suffix)
  <title>_<YYYY-MM-DD>-formatted.txt  — formatted content
  <title>_<YYYY-MM-DD>-original.<ext> — original audio file
"""

import re
from datetime import date, datetime
from typing import Optional, Union

_FILENAME_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _to_mysql_date(value: Optional[Union[str, datetime, date]]) -> str:
    """Format a date-like value as MySQL DATE: "YYYY-MM-DD". Empty string on failure."""
    if value is None or value == "":
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", value)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        try:
            return datetime.fromisoformat(value).strftime("%Y-%m-%d")
        except ValueError:
            return ""
    return ""


def sanitize_filename(name: Optional[str]) -> str:
    """Strip path separators + Windows-reserved chars; collapse whitespace; cap length."""
    if not name:
        return "untitled"
    stem = _FILENAME_ILLEGAL_RE.sub(" ", str(name))
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"^[._\s]+|[._\s]+$", "", stem)
    if len(stem) > 200:
        stem = stem[:200]
    return stem or "untitled"


def buildDownloadFilename(
    title: Optional[str] = None,
    date: Optional[Union[str, datetime, date]] = None,
    kind: str = "transcribe",
    ext: str = "txt",
) -> str:
    """Build the canonical download filename.

    Args:
        title:  base title (will be sanitized)
        date:   date in any recognisable form
        kind:   "transcribe" | "formatted" | "original"
        ext:    extension WITHOUT the leading dot; defaults to "txt"

    Returns:
        e.g. "Лекция_о_бхакти_2026-08-09-formatted.txt"
    """
    stem = sanitize_filename(title)
    d = _to_mysql_date(date)
    date_part = f"_{d}" if d else ""
    suffix = ""
    if kind == "formatted":
        suffix = "-formatted"
    elif kind == "original":
        suffix = "-original"
    return f"{stem}{date_part}{suffix}.{ext}"