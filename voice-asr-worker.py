#!/usr/bin/env python3
"""Persistent ASR worker for pi's voice extension.

Loads an MLX speech model once, then transcribes wav files sent as JSON
lines on stdin. Protocol per request:
  in:  {"path": "/abs/path/to/clip.wav"}
  out: {"ok": true, "text": "..."}   or   {"ok": false, "error": "..."}
Errors never kill the process; a bad request gets an error response.
"""
import json
import os
import sys
import tempfile

from mlx_audio.stt.generate import generate_transcription
from mlx_audio.stt.utils import load_model

# mlx_audio always writes a transcript file next to the output; pin it to a
# temp path so it never pollutes the directory pi was launched from.
SCRATCH_OUTPUT = os.path.join(tempfile.gettempdir(), "pi-voice-transcript.txt")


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
            result = generate_transcription(
                model=model, audio=audio, output_path=SCRATCH_OUTPUT, **kwargs
            )
            # Only take the text field itself. An empty transcript must stay
            # empty — never fall back to str(result), whose repr dumps the
            # whole STTOutput debug payload (tokens, timings, segments) as if
            # it were spoken text.
            if isinstance(result, dict):
                text = result.get("text") or ""
            elif hasattr(result, "text"):
                text = result.text or ""
            else:
                text = ""
            print(json.dumps({"ok": True, "text": str(text).strip()}), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
