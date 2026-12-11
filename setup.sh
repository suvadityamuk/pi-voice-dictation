#!/usr/bin/env bash
# One-time setup for the pi voice dictation extension (Apple Silicon Macs).
set -euo pipefail

EXT_DIR="${PI_CODING_AGENT_DIR:-${HOME}/.pi/agent}/extensions"
VENV_DIR="${HOME}/.pi/agent/voice-asr-venv"
MODEL="mlx-community/cohere-transcribe-2.0-nano-8bit"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> Checking ffmpeg"
command -v ffmpeg >/dev/null || { echo "ffmpeg not found. Install with: brew install ffmpeg"; exit 1; }

echo "==> Installing extension files to ${EXT_DIR}"
mkdir -p "${EXT_DIR}"
cp "${SRC_DIR}/voice.ts" "${EXT_DIR}/"
cp "${SRC_DIR}/voice-asr-worker.py" "${EXT_DIR}/"

echo "==> Creating python env at ${VENV_DIR}"
if command -v uv >/dev/null; then
  uv venv "${VENV_DIR}" --python 3.12
  VIRTUAL_ENV="${VENV_DIR}" uv pip install "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio"
else
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio"
fi

echo "==> Downloading ASR model (${MODEL})"
"${VENV_DIR}/bin/python" -m "huggingface_hub.commands.huggingface_cli" download "${MODEL}" 2>/dev/null \
  || "${VENV_DIR}/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL}')"

echo
echo "Done. Restart pi and press ctrl+shift+r to dictate."
echo "Tip: find your mic index with: ffmpeg -f avfoundation -list_devices true -i \"\" 2>&1 | grep -A10 audio"
