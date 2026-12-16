"""Child process for speech-correction stall checks.

Invoked by tests/test_stt_correction_dos.py. Exits exit code is 0 only when
correction of the supplied transcript returns. A hang is the vulnerability.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stt.dictionary import STTDictionary  # noqa: E402


def _install(dictionary, payload):
    """Apply the same dictionary mutations the assistant UI performs."""
    mode = payload["mode"]
    wrong = payload.get("wrong")
    correct = payload.get("correct")
    pattern = payload.get("pattern", "")
    replacement = payload.get("replacement", "")

    if mode == "add":
        if wrong and correct:
            dictionary.add_correction(wrong, correct, "")
        dictionary.add_pattern(pattern, replacement)
        return

    corrections = []
    if wrong and correct:
        corrections.append({"wrong": wrong, "correct": correct, "note": ""})
    patterns = []
    if pattern:
        patterns.append({"pattern": pattern, "replacement": replacement})
    dictionary.replace_all(corrections, patterns)
    if mode == "save_fail":
        dictionary.save()


def _correct(dictionary, text):
    started = time.monotonic()
    try:
        dictionary.correct(text)
    except Exception:
        # Rejecting the match, or aborting it, is success when it returns.
        pass
    return time.monotonic() - started


def _recognize(dictionary, text):
    import json as json_mod
    from unittest.mock import MagicMock, patch

    import numpy as np

    from src.stt.vosk_stt import VoskSTT

    started = time.monotonic()
    with (
        patch("src.stt.vosk_stt.SetLogLevel"),
        patch("src.stt.vosk_stt.KaldiRecognizer") as recognizer_cls,
        patch("src.stt.vosk_stt.Model"),
        patch("src.stt.vosk_stt.Path") as path_cls,
    ):
        path_cls.return_value.exists.return_value = True
        recognizer = MagicMock()
        recognizer.AcceptWaveform.return_value = True
        recognizer.FinalResult.return_value = json_mod.dumps({"text": text})
        recognizer_cls.return_value = recognizer

        stt = VoskSTT(model_path="models/unused", dictionary=dictionary)
        try:
            stt.recognize(np.zeros(1600, dtype=np.int16))
        except Exception:
            pass
    return time.monotonic() - started


def main():
    payload = json.loads(sys.argv[1])
    dictionary = STTDictionary(payload["dict_path"])
    try:
        _install(dictionary, payload)
    except (ValueError, OSError):
        # The rules were refused, or the config file could not be written.
        # Either way the in-memory rules must not stall correction afterwards.
        pass

    if payload["mode"] == "recognize":
        elapsed = _recognize(dictionary, payload["text"])
    else:
        elapsed = _correct(dictionary, payload["text"])
    print(f"elapsed={elapsed:.4f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
