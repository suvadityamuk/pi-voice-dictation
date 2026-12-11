#!/usr/bin/env python3
"""Persistent ASR worker for pi's voice extension.

Loads an MLX speech model once, then transcribes wav files sent as JSON
lines on stdin. Protocol per request:
  in:  {"path": "/abs/path/to/clip.wav"}
  out: {"ok": true, "text": "..."}   or   {"ok": false, "error": "..."}
Errors never kill the process; a bad request gets an error response.
"""
import json
import sys

from mlx_audio.stt.generate import generate_transcription
from mlx_audio.stt.utils import load_model


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else (
        "mlx-community/cohere-transcribe-2.0-nano-8bit"
    )
    try:
        model = load_model(model_id)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "fatal": str(exc)}), flush=True)
        return

    print(json.dumps({"ok": True, "ready": True}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            audio = req["path"]
            language = req.get("language")
            kwargs = {}
            if language:
                kwargs["language"] = language
            result = generate_transcription(model=model, audio=audio, **kwargs)
            text = getattr(result, "text", None) or (
                result.get("text", "") if isinstance(result, dict) else str(result)
            )
            print(json.dumps({"ok": True, "text": text.strip()}), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
