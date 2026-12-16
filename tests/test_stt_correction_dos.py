"""Speech-correction must not stall the assistant on caller-supplied patterns.

The assistant UI installs exact replacements and regular expressions, then
VoskSTT.recognize applies them to non-empty transcripts. These tests fail
while a nested quantifier can keep that match running.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.stt.dictionary import STTDictionary

ROOT = Path(__file__).resolve().parents[1]
PROBE = Path(__file__).resolve().parent / "stt_correction_dos_probe.py"

# Long enough that nested quantifiers do not return on their own, short
# enough that a bounded match still finishes inside the limit below.
RUN = "a" * 32
LIMIT_SECONDS = 3


def _write_empty_dictionary(path: Path) -> None:
    path.write_text(
        yaml.dump({"corrections": [], "patterns": []}, allow_unicode=True),
        encoding="utf-8",
    )


def _run_probe(payload: dict) -> None:
    try:
        completed = subprocess.run(
            [sys.executable, str(PROBE), json.dumps(payload)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=LIMIT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "speech correction was still running after "
            f"{LIMIT_SECONDS}s; one request would stall the assistant"
        )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def _payload(tmp_path: Path, mode: str, **overrides) -> dict:
    dict_path = tmp_path / "stt_dictionary.yaml"
    _write_empty_dictionary(dict_path)
    payload = {
        "mode": mode,
        "dict_path": str(dict_path),
        "text": "a",
        "pattern": "(a+)+b",
        "replacement": "x",
        "wrong": "a",
        "correct": RUN,
    }
    payload.update(overrides)
    payload["dict_path"] = str(dict_path)
    return payload


class TestCallerPatternsCannotStallCorrection:
    """Rules installed the way the UI installs them must finish matching."""

    @pytest.mark.parametrize(
        "pattern",
        ["(a+)+b", "(?:(?:a+)+)+b"],
    )
    def test_add_pattern_nested_quantifier_cannot_stall(self, tmp_path, pattern):
        # Exact replacement turns one recognized character into a long run,
        # then the nested pattern is applied. That is the add-form path.
        _run_probe(_payload(tmp_path, "add", pattern=pattern))

    def test_direct_transcript_of_repeated_character_cannot_stall(self, tmp_path):
        # The same pattern must also finish when the transcript itself is
        # the long run, with no exact-replacement amplification.
        _run_probe(
            _payload(
                tmp_path,
                "add",
                text=RUN,
                wrong="",
                correct="",
            )
        )

    def test_table_save_nested_quantifier_cannot_stall(self, tmp_path):
        # The table-save path bulk-replaces rules and does not use add_pattern.
        _run_probe(_payload(tmp_path, "replace"))

    def test_table_save_long_nested_pattern_cannot_stall(self, tmp_path):
        # Past the add-form length limit. A trailing literal would let the
        # matcher fail immediately, so the extra groups are empty.
        pattern = "(a+)+b" + "(?:)" * 80
        _run_probe(
            _payload(
                tmp_path,
                "replace",
                pattern=pattern,
                text=RUN,
                wrong="",
                correct="",
            )
        )

    def test_failed_save_does_not_leave_rules_that_stall(self, tmp_path):
        # replace_all updates memory, then save() writes the file. When the
        # config path cannot be created, the rules that remain must not stall.
        blocker = tmp_path / "config-mount"
        blocker.write_text("not a directory", encoding="utf-8")
        dict_path = blocker / "stt_dictionary.yaml"
        _run_probe(
            {
                "mode": "save_fail",
                "dict_path": str(dict_path),
                "text": "a",
                "pattern": "(a+)+b",
                "replacement": "x",
                "wrong": "a",
                "correct": RUN,
            }
        )

    def test_recognize_applies_installed_rules_without_stalling(self, tmp_path):
        # Upload/PTT recognition corrects whatever non-empty text Vosk returns.
        _run_probe(_payload(tmp_path, "recognize"))

    def test_literal_pattern_still_corrects(self, tmp_path):
        dictionary = STTDictionary(str(tmp_path / "stt_dictionary.yaml"))
        dictionary.add_pattern("おでんわ", "お電話")
        assert dictionary.correct("おでんわ番号") == "お電話番号"
