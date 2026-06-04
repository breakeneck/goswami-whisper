#!/usr/bin/env python3
"""
Telegram bot for goswami-whisper transcription pipeline.

Wizard mode:
  1. User sends audio/video file, YouTube link, or lecture ID
  2. Bot downloads (if needed), transcribes via Parakeet remote, formats via vLLM
  3. Bot returns a .txt file named after the source

Admin (ALLOWED_USER_ID) can add/remove users with /allow <id> and /deny <id>.
All user transcription requests are notified to the admin.
Unrecognized users get access denied and their details are sent to admin.

Usage:
  ./start-bot.sh

All configuration is in .env in the same directory.
"""

import os
import re
import sys
import shutil
import tempfile
import subprocess
import json
from pathlib import Path
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor
import pymysql
from openai import OpenAI
import httpx
import yt_dlp
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ── Load .env ──────────────────────────────────────────────────────────────

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

# ── Configuration (all from env) ───────────────────────────────────────────

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ADMIN_USER_ID = int(os.environ.get("ALLOWED_USER_ID", "390016459"))

PARAKEET_REMOTE_BASE_URL = os.environ.get(
    "PARAKEET_REMOTE_BASE_URL", "http://192.168.88.30:5092"
)
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://192.168.88.29:8009/v1")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "qwen3.6-27b-autoround")

GOSWAMI_DB_NAME = os.environ.get("GOSWAMI_DB_NAME", "goswami.ru")
GOSWAMI_DB_USER = os.environ.get("GOSWAMI_DB_USER", "postgres")
GOSWAMI_DB_PASSWORD = os.environ.get("GOSWAMI_DB_PASSWORD", "")
GOSWAMI_DB_HOST = os.environ.get("GOSWAMI_DB_HOST", "localhost")
GOSWAMI_DB_PORT = int(os.environ.get("GOSWAMI_DB_PORT", "5431"))

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
# ── Goswami Whisper MySQL Database (web interface) ─────────────────────────
MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "goswami")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "goswamipassword")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "goswami_whisper")

# Media files are on the HA server — we fetch them via SSH
MEDIA_SERVER_SSH = os.environ.get("MEDIA_SERVER_SSH", "ha")
MEDIA_ROOT_PREFIX = os.environ.get("MEDIA_ROOT_PREFIX", "~/hdd/media/bvgm.su")

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Allowed users (persistent JSON file) ───────────────────────────────────

ALLOWED_USERS_FILE = Path(__file__).parent / "allowed_users.json"


def load_allowed_users() -> set:
    if ALLOWED_USERS_FILE.exists():
        data = json.loads(ALLOWED_USERS_FILE.read_text())
        return {ADMIN_USER_ID} | set(data.get("users", []))
    return {ADMIN_USER_ID}


def save_allowed_users(users: set):
    others = [u for u in users if u != ADMIN_USER_ID]
    ALLOWED_USERS_FILE.write_text(json.dumps({"users": others}, indent=2))


ALLOWED_USERS = load_allowed_users()


# ── Admin notification helper ──────────────────────────────────────────────

async def notify_admin(bot, message: str):
    """Send a message to the admin."""
    try:
        await bot.send_message(chat_id=ADMIN_USER_ID, text=message)
    except Exception as e:
        print(f"Failed to notify admin: {e}")


# ── Helpers ────────────────────────────────────────────────────────────────

def sanitize_filename(name: str) -> str:
    """Replace spaces with underscores and strip dangerous chars."""
    name = re.sub(r"[<>:\"/\\|?*]", "", name)
    name = name.replace(" ", "_")
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def make_output_filename(title: str, extension: str = ".txt") -> str:
    """Create a safe output filename from a title."""
    base = sanitize_filename(title)
    if len(base) > 200:
        base = base[:200]
    return f"{base}{extension}"


def fetch_file_from_server(remote_path: str, local_dest: str) -> str:
    """
    Fetch a file from the HA server via scp.
    Returns the local path.
    """
    os.makedirs(os.path.dirname(local_dest) or ".", exist_ok=True)
    subprocess.run(
        ["scp", f"{MEDIA_SERVER_SSH}:{remote_path}", local_dest],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return local_dest


def remote_file_exists(remote_path: str) -> bool:
    """Check if a file exists on the HA server via SSH."""
    result = subprocess.run(
        ["ssh", MEDIA_SERVER_SSH, "test", "-f", remote_path],
        capture_output=True,
        timeout=15,
    )
    return result.returncode == 0


# ── YouTube download ───────────────────────────────────────────────────────

def is_youtube_url(text: str) -> bool:
    return bool(re.search(r"(youtube\.com|youtu\.be)/", text, re.IGNORECASE))


def download_youtube(url: str) -> tuple:
    """Download audio from YouTube via yt-dlp. Returns (file_path, title)."""
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(UPLOAD_DIR, "yt.%(ext)s"),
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

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "YouTube_video")

        mp3_path = os.path.join(UPLOAD_DIR, "yt.mp3")
        if os.path.exists(mp3_path):
            return mp3_path, title

        files = [
            os.path.join(UPLOAD_DIR, f)
            for f in os.listdir(UPLOAD_DIR)
            if f.startswith("yt.")
        ]
        if files:
            return max(files, key=os.path.getctime), title

    raise RuntimeError(f"Could not download audio from {url}")


# ── Goswami Whisper MySQL DB (web interface) ───────────────────────────────

def get_mysql_connection():
    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


def record_to_mysql(
    title: str,
    source: str,
    source_url: str,
    raw_text: str,
    formatted_text: str,
    tg_user_id: int,
    tg_user_name: str,
):
    """
    Record a transcription in the Goswami Whisper MySQL DB so it appears
    in the web interface (http://192.168.88.29:5003/).

    Creates:
      - uploads row
      - transcribes row (linked to upload)
      - contents row (linked to transcribe)
    """
    try:
        with get_mysql_connection() as conn:
            with conn.cursor() as cur:
                # 1. Insert upload
                cur.execute(
                    "INSERT INTO uploads "
                    "(filename, original_filename, source_url, created_at) "
                    "VALUES (%s, %s, %s, NOW())",
                    (title, title, source_url),
                )
                upload_id = cur.lastrowid

                # 2. Insert transcribe
                cur.execute(
                    "INSERT INTO transcribes "
                    "(upload_id, text, provider, model, status, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, NOW())",
                    (upload_id, raw_text, "parakeet-remote",
                     "istupakov/parakeet-tdt-0.6b-v3-onnx", "completed"),
                )
                transcribe_id = cur.lastrowid

                # 3. Insert content (formatted)
                cur.execute(
                    "INSERT INTO contents "
                    "(transcribe_id, text, provider, model, status, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, NOW())",
                    (transcribe_id, formatted_text, "vllm", VLLM_MODEL, "completed"),
                )

                conn.commit()
                print(f"MySQL record created: upload={upload_id}, "
                      f"transcribe={transcribe_id}, content={cur.lastrowid}")
    except Exception as e:
        print(f"Failed to record to MySQL: {e}")


# ── Goswami DB lookup (PostgreSQL) ─────────────────────────────────────────

def get_goswami_connection():
    return psycopg2.connect(
        dbname=GOSWAMI_DB_NAME,
        user=GOSWAMI_DB_USER,
        password=GOSWAMI_DB_PASSWORD,
        host=GOSWAMI_DB_HOST,
        port=GOSWAMI_DB_PORT,
    )


def lookup_media_by_id(media_id: int):
    """
    Look up a media record by ID.
    Returns dict with 'title', 'remote_path', 'file_exists' or None.
    """
    try:
        with get_goswami_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT id, title, file_url, occurrence_date FROM media WHERE id = %s",
                    (media_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None

                # Build remote path on the HA server
                occ = row["occurrence_date"]
                year = str(occ.year)
                month = f"{occ.month:02d}"
                remote_path = os.path.join(MEDIA_ROOT_PREFIX, year, month, row["file_url"])

                return {
                    "id": row["id"],
                    "title": row["title"],
                    "remote_path": remote_path,
                    "file_exists": remote_file_exists(remote_path),
                }
    except psycopg2.OperationalError as e:
        raise ConnectionError(f"Cannot connect to Goswami database. Error: {e}")


# ── Parakeet transcription ─────────────────────────────────────────────────

def restart_parakeet_container():
    """Restart the Parakeet container on the HA server to free VRAM."""
    try:
        subprocess.run(
            ["ssh", MEDIA_SERVER_SSH, "docker restart parakeet"],
            capture_output=True, timeout=30,
        )
        print("Parakeet container restarted on HA server")
    except Exception as e:
        print(f"Failed to restart Parakeet container: {e}")


def transcribe_with_parakeet(file_path: str) -> str:
    """
    Transcribe audio using Parakeet remote API (OpenAI-compatible).
    Handles long audio by splitting into chunks.
    Falls back to OpenAI whisper-1 API if parakeet fails.
    Restarts Parakeet container after transcription to free VRAM.
    """
    import requests

    parakeet_url = f"{PARAKEET_REMOTE_BASE_URL}/v1/audio/transcriptions"
    model = "istupakov/parakeet-tdt-0.6b-v3-onnx"

    # Get duration
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            capture_output=True, text=True, timeout=30,
        )
        duration = float(result.stdout.strip())
    except Exception:
        duration = 0

    chunk_duration = 90  # seconds per chunk

    try:
        if duration <= 0 or duration <= chunk_duration:
            with open(file_path, "rb") as f:
                resp = requests.post(
                    parakeet_url,
                    files={"file": f},
                    data={"model": model},
                    timeout=3600,
                )
            resp.raise_for_status()
            return resp.json().get("text", "")

        # Split into chunks
        num_chunks = int(duration / chunk_duration) + (
            1 if duration % chunk_duration > 0 else 0
        )
        tmpdir = tempfile.mkdtemp(prefix="parakeet_chunks_")
        all_text = []

        try:
            for i in range(num_chunks):
                start_offset = i * chunk_duration
                chunk_path = os.path.join(tmpdir, f"chunk_{i:04d}.wav")

                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                        "-ss", str(start_offset), "-t", str(chunk_duration),
                        "-i", file_path,
                        "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le",
                        chunk_path,
                    ],
                    capture_output=True, timeout=120,
                )

                with open(chunk_path, "rb") as f:
                    resp = requests.post(
                        parakeet_url,
                        files={"file": f},
                        data={"model": model},
                        timeout=3600,
                    )
                resp.raise_for_status()
                text = resp.json().get("text", "")
                all_text.append(text)

            return " ".join(all_text)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    except requests.HTTPError as e:
        print(f"Parakeet failed: {e}. Falling back to OpenAI whisper-1 API...")
        return transcribe_with_openai(file_path)
    finally:
        # Always restart Parakeet to free VRAM
        restart_parakeet_container()


def transcribe_with_openai(file_path: str) -> str:
    """
    Fallback: transcribe using OpenAI whisper-1 API.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("Parakeet failed and no OPENAI_API_KEY set in .env")

    from openai import OpenAI as OpenAIClient

    client = OpenAIClient(api_key=OPENAI_API_KEY)
    with open(file_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
        )
    return response


# ── vLLM formatting ────────────────────────────────────────────────────────

FORMAT_SYSTEM_PROMPT = """Ты — технический редактор транскрипций речи, работающий с материалами в традиции гаудия-вайшнавизма.

Текст должен остаться ДОСЛОВНЫМ ТРАНСКРИБОМ РЕЧИ.
Разрешена только техническая правка, без изменения формы высказывания.

РАЗРЕШЕНО:
- расставлять минимально необходимую пунктуацию
- разбивать текст на абзацы строго по паузам речи
- убирать явные технические повторы, вызванные ошибкой распознавания
- исправлять очевидные опечатки (двойные буквы, слитные слова)
- аккуратно отделять санскритские слова от русского текста

ЗАПРЕЩЕНО:
- перефразировать
- упрощать или «улучшать» стиль
- убирать слова-паразиты («ну», «ээ», «значит»)
- менять порядок слов
- объединять или делить предложения по смыслу
- заменять разговорную речь на литературную
- исправлять санскрит если есть хоть малейшее сомнение

Выводи только отформатированную транскрипцию, ничего больше."""


def format_with_vllm(raw_text: str) -> str:
    """Format transcribed text using vLLM (OpenAI-compatible API)."""
    client = OpenAI(
        base_url=VLLM_BASE_URL,
        api_key="not-needed",
        timeout=httpx.Timeout(
            connect=30.0,
            read=3600,
            write=300.0,
            pool=30.0,
        ),
    )

    cleaned = re.sub(r"\n{3,}", "\n\n", raw_text)
    cleaned = cleaned.strip()

    response = client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[
            {"role": "system", "content": FORMAT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Транскрипция:\n\n{cleaned}"},
        ],
        temperature=0.3,
    )

    return response.choices[0].message.content.strip()


# ── Telegram bot handlers ──────────────────────────────────────────────────

async def check_authorization(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """
    Check if the user is authorized.
    If not, deny access and notify admin with user details.
    """
    user = update.effective_user
    user_id = user.id

    if user_id in ALLOWED_USERS:
        return True

    # Not authorized — deny and notify admin
    await update.message.reply_text(
        "⛔ Доступ заборонено. Цей бот призначений тільки для уповноваженого користувача."
    )

    details = (
        f"🚨 *Несанкціонований доступ*\n\n"
        f"👤 *Ім'я:* {user.first_name} {user.last_name or ''}\n"
        f"🆔 *User ID:* `{user_id}`\n"
        f"📛 *Username:* @{user.username or 'N/A'}\n"
        f"🕐 *Час:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    await notify_admin(context.bot, details)

    return False


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await check_authorization(update, context):
        return

    await update.message.reply_text(
        "🙏 Харе Кришна!\n\n"
        "Надішліть мені:\n"
        "• Аудіо або відео файл\n"
        "• Посилання на YouTube\n"
        "• ID лекції з бази goswami.ru\n\n"
        "Я транскрибую через Parakeet і форматую через vLLM, "
        "потім надішлю готовий .txt файл."
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await check_authorization(update, context):
        return

    await update.message.reply_text(
        "📋 Як користуватися:\n\n"
        "1. Надішліть аудіо/відео файл — я використовую ім'я файлу як назву\n"
        "2. Надішліть посилання на YouTube — я беру назву відео\n"
        "3. Надішліть число (ID) — я шукаю в базі goswami.ru і беру назву лекції\n\n"
        "На виході ви отримаєте .txt файл з назвою за джерелом "
        "(пробіли замінені на _)."
    )


# ── Admin commands ─────────────────────────────────────────────────────────

async def cmd_allow(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    /allow <user_id> — add a user to the allowed list.
    Only the admin can use this.
    """
    user_id = update.effective_user.id
    if user_id != ADMIN_USER_ID:
        await update.message.reply_text("⛔ Тільки адмін може використовувати /allow.")
        return

    if not context.args or not context.args[0].isdigit():
        await update.message.reply_text(
            "📝 Використання: /allow <user_id>\n"
            "Приклад: /allow 123456789"
        )
        return

    new_id = int(context.args[0])
    ALLOWED_USERS.add(new_id)
    save_allowed_users(ALLOWED_USERS)

    await update.message.reply_text(f"✅ Користувач `{new_id}` додано до списку.")

    # Notify the new user
    try:
        await context.bot.send_message(
            chat_id=new_id,
            text=(
                "🙏 Харе Кришна!\n\n"
                "Вам надано доступ до бота для транскрипції.\n"
                "Надішліть /start щоб почати."
            ),
        )
    except Exception:
        pass  # User may not have started the bot yet


async def cmd_deny(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    /deny <user_id> — remove a user from the allowed list.
    Only the admin can use this.
    """
    user_id = update.effective_user.id
    if user_id != ADMIN_USER_ID:
        await update.message.reply_text("⛔ Тільки адмін може використовувати /deny.")
        return

    if not context.args or not context.args[0].isdigit():
        await update.message.reply_text(
            "📝 Використання: /deny <user_id>\n"
            "Приклад: /deny 123456789"
        )
        return

    target_id = int(context.args[0])
    if target_id == ADMIN_USER_ID:
        await update.message.reply_text("⛔ Не можна видалити адміна.")
        return

    if target_id not in ALLOWED_USERS:
        await update.message.reply_text(f"❌ Користувач `{target_id}` не знайдено в списку.")
        return

    ALLOWED_USERS.discard(target_id)
    save_allowed_users(ALLOWED_USERS)

    await update.message.reply_text(f"✅ Користувач `{target_id}` видалено зі списку.")


async def cmd_list_users(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    /users — list all allowed users.
    Only the admin can use this.
    """
    user_id = update.effective_user.id
    if user_id != ADMIN_USER_ID:
        await update.message.reply_text("⛔ Тільки адмін може використовувати /users.")
        return

    lines = [f"👥 *Дозволені користувачі ({len(ALLOWED_USERS)}):*\n"]
    for uid in sorted(ALLOWED_USERS):
        role = "👑 адмін" if uid == ADMIN_USER_ID else "👤 користувач"
        lines.append(f"  `{uid}` — {role}")

    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


# ── Main message handler ───────────────────────────────────────────────────

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await check_authorization(update, context):
        return

    message = update.message
    if message is None:
        return
    text = message.text or ""

    user = update.effective_user

    # ── Case 1: YouTube URL ────────────────────────────────────────────────
    # Telegram often sends "Title - YouTube\nhttps://..." — extract just the URL
    url_match = re.search(r"(https?://[\w\-\.]+\.[\w\-\.]+[\w\-./?=&%#]*)", text)
    if url_match and is_youtube_url(url_match.group(1)):
        clean_url = url_match.group(1)
        # Notify admin
        await notify_admin(
            context.bot,
            f"📹 *Транскрипція YouTube*\n"
            f"👤 {user.first_name} (ID: `{user.id}`)\n"
            f"🔗 {clean_url}",
        )
        try:
            await message.reply_text("📥 Завантажую аудіо з YouTube...")
            file_path, title = download_youtube(clean_url)
            output_name = make_output_filename(title)
            await process_and_send(message, file_path, output_name, "YouTube", source_url=clean_url)
        except Exception as e:
            import traceback
            await message.reply_text(f"❌ Помилка завантаження YouTube: {e}\n{traceback.format_exc()}")
        return

    # ── Case 2: Numeric ID (Goswami DB lookup) ─────────────────────────────
    if text.strip().isdigit():
        media_id = int(text.strip())
        # Notify admin
        await notify_admin(
            context.bot,
            f"📚 *Транскрипція за ID*\n"
            f"👤 {user.first_name} (ID: `{user.id}`)\n"
            f"🆔 Лекція ID: {media_id}",
        )
        try:
            await message.reply_text(f"🔍 Шукаю лекцію ID {media_id}...")
            record = lookup_media_by_id(media_id)

            if not record:
                await message.reply_text(
                    f"❌ Лекцію з ID {media_id} не знайдено в базі."
                )
                return

            if not record["file_exists"]:
                await message.reply_text(
                    f"❌ Файл для лекції ID {media_id} не знайдено на сервері:\n"
                    f"{record['remote_path']}"
                )
                return

            title = record["title"]
            output_name = make_output_filename(title)
            await process_and_send(
                message, record["remote_path"], output_name,
                f"Лекція ID {media_id}", is_remote=True,
                source_url=f"https://goswami.ru/lecture/{media_id}",
            )
        except ConnectionError as e:
            await message.reply_text(f"❌ Помилка підключення до бази: {e}")
        except Exception as e:
            import traceback
            await message.reply_text(f"❌ Помилка пошуку лекції: {e}\n{traceback.format_exc()}")
        return

    # ── Case 3: Audio/video file ───────────────────────────────────────────
    media_file = None
    if message.audio:
        media_file = message.audio
    elif message.video:
        media_file = message.video
    elif message.document:
        doc = message.document
        if doc.mime_type and (
            doc.mime_type.startswith("audio/")
            or doc.mime_type.startswith("video/")
            or doc.mime_type in (
                "audio/mpeg", "audio/mp3", "audio/wav", "audio/ogg",
                "audio/flac", "audio/m4a", "video/mp4", "video/webm",
                "audio/x-m4a",
            )
        ):
            media_file = doc

    if media_file:
        original_name = media_file.file_name or "unnamed"
        # Notify admin
        await notify_admin(
            context.bot,
            f"🎙️ *Транскрипція файлу*\n"
            f"👤 {user.first_name} (ID: `{user.id}`)\n"
            f"📎 {original_name}",
        )
        try:
            name_without_ext = os.path.splitext(original_name)[0]
            output_name = make_output_filename(name_without_ext)

            await message.reply_text("📥 Завантажую файл...")

            tg_file = await media_file.get_file()
            tmp_path = os.path.join(UPLOAD_DIR, f"tg_{original_name}")
            await tg_file.download_to_drive(tmp_path)

            await process_and_send(message, tmp_path, output_name, original_name,
                                   source_url=f"tg:{message.from_user.id}")
        except Exception as e:
            import traceback
            await message.reply_text(f"❌ Помилка обробки файлу: {e}\n{traceback.format_exc()}")
        return

    # ── Case 4: Unknown text ───────────────────────────────────────────────
    await message.reply_text(
        "Не зрозумів. Надішліть:\n"
        "• Аудіо або відео файл\n"
        "• Посилання на YouTube\n"
        "• ID лекції (число)\n\n"
        "Або /help для довідки."
    )


async def process_and_send(
    message, file_path: str, output_name: str, source_name: str,
    is_remote: bool = False, source_url: str = "",
):
    """
    Core pipeline: transcribe -> format -> send .txt file -> record in MySQL.
    If is_remote, fetch via scp first.
    """
    try:
        # Fetch from server if remote
        if is_remote:
            await message.reply_text("📥 Завантажую файл з сервера...")
            local_path = os.path.join(UPLOAD_DIR, "remote_" + os.path.basename(file_path))
            fetch_file_from_server(file_path, local_path)
            file_path = local_path

        # Step 1: Transcribe
        await message.reply_text("🎙️ Транскрибую через Parakeet...")
        raw_text = transcribe_with_parakeet(file_path)

        if not raw_text or len(raw_text.strip()) < 10:
            await message.reply_text("❌ Транскрипція пуста або занадто коротка.")
            return

        # Step 2: Format
        await message.reply_text(f"✍️ Форматую через vLLM ({VLLM_MODEL})...")
        formatted = format_with_vllm(raw_text)

        # Step 3: Write output file
        output_path = os.path.join(UPLOAD_DIR, output_name)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(formatted)

        # Step 4: Record in MySQL (web interface)
        title = os.path.splitext(output_name)[0]
        record_to_mysql(
            title=title,
            source=source_name,
            source_url=source_url,
            raw_text=raw_text,
            formatted_text=formatted,
            tg_user_id=message.from_user.id,
            tg_user_name=message.from_user.first_name,
        )

        # Step 5: Send as document
        with open(output_path, "rb") as f:
            await message.reply_document(
                document=f,
                caption=f"✅ {source_name}\n\n📝 {len(formatted)} символів",
                filename=output_name,
            )

    except Exception as e:
        import traceback
        await message.reply_text(f"❌ Помилка в пайплайні:\n{e}\n\n{traceback.format_exc()}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    if not GOSWAMI_DB_PASSWORD:
        print(
            "⚠️  GOSWAMI_DB_PASSWORD not set in .env. "
            "Lecture ID lookups will fail.",
            file=sys.stderr,
        )

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("allow", cmd_allow))
    app.add_handler(CommandHandler("deny", cmd_deny))
    app.add_handler(CommandHandler("users", cmd_list_users))
    app.add_handler(MessageHandler(filters.ALL, handle_message))

    print(f"Bot started. Admin: {ADMIN_USER_ID}, Allowed users: {len(ALLOWED_USERS)}")
    print(f"   Parakeet: {PARAKEET_REMOTE_BASE_URL}")
    print(f"   vLLM:     {VLLM_BASE_URL} ({VLLM_MODEL})")
    print(f"   Media:    {MEDIA_SERVER_SSH}:{MEDIA_ROOT_PREFIX}")
    app.run_polling()


if __name__ == "__main__":
    main()
