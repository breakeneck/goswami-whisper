#!/bin/bash
# Start the Telegram bot for goswami-whisper
set -e

cd "$(dirname "$0")"

# Kill any existing instance
pkill -f "python bot.py" 2>/dev/null || true
sleep 1

# Start
. ../venv/bin/activate
nohup python bot.py > /tmp/goswami-tg-bot.log 2>&1 &
echo "Started Goswami Telegram Bot (PID: $!)"
