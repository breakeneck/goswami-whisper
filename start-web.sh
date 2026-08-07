#!/bin/bash
# Start the Goswami Whisper Flask web interface
set -e

cd "$(dirname "$0")"

# Kill any existing instance
bash kill-web.sh

# Start — unset PYTHONPATH to avoid hermes-agent venv contamination
. venv/bin/activate
unset PYTHONPATH
nohup python main.py > /tmp/goswami-whisper.log 2>&1 &
echo "Started Goswami Whisper (PID: $!)"
