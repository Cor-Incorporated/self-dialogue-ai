"""Security bounds for attacker-controlled audio resampling.

A short upload whose header names a very low sample rate must not make the
assistant allocate an output buffer of length ``samples * 16000 / rate``.
The same bound applies to push-to-talk decoding and to file recognition.

These tests fail while that allocation is unbounded. They pass once every
listed entry point refuses the input, or otherwise keeps both the resampled
length and the process memory far below that buffer, while ordinary speech
rates still reach the recognizer.

Run:
    PYTHONPATH=. python -m pytest tests/test_unbounded_resample.py -v

The push-to-talk case needs ``ffmpeg`` on ``PATH`` (the image used by the
Compose service installs it).
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

def _install_import_stub(name: str, module: types.ModuleType) -> None:
    """Provide a module only when the real package is not installed.

    The resample path does not call these. A real install is left in place so
    a fix can use it.
    """
    if name in sys.modules:
        return
    try:
        __import__(name)
    except Exception:
        sys.modules[name] = module


for _mod in ("vosk", "sounddevice"):
    _install_import_stub(_mod, MagicMock())

# scipy treats sys.modules["torch"].Tensor as a class. Use a real class when
# torch itself is absent; do not replace an installed torch.
if "torch" not in sys.modules:
    try:
        import torch as _real_torch  # noqa: F401
    except Exception:
        _torch = types.ModuleType("torch")

        class _TorchTensor:
            pass

        class _TorchDtype:
            pass

        _torch.Tensor = _TorchTensor
        _torch.dtype = _TorchDtype
        _torch.float32 = _TorchDtype()
        _torch.float16 = _TorchDtype()
        _torch.bfloat16 = _TorchDtype()
        sys.modules["torch"] = _torch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Output samples the handler asks for when it resamples to 16 kHz.
TARGET_RATE = 16000


def _rss_kb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _write_pcm_wav(path: str, sample_rate: int, sample_count: int) -> None:
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x01" * sample_count)


def _assert_allocation_stays_bounded(report: dict) -> None:
    """The call must finish, and must not materialize the inflated buffer."""
    assert report["raised"] is None, report
    inflated = report["inflated"]
    assert inflated >= 1_000_000, report
    assert report["sample_rate"] < 1000, report
    stt_len = report["stt_len"]
    if stt_len is not None:
        # A recognizer must not be handed the inflated recording.
        assert stt_len < inflated // 8, report
    delta_bytes = (report["rss_after_kb"] - report["rss_before_kb"]) * 1024
    # scipy.signal.resample materializes a float64 buffer of `inflated`
    # samples (8 bytes each) plus workspace. Refusal, or a cap on the order
    # of a normal utterance, stays well under half of that buffer.
    assert delta_bytes < (inflated * 8) // 2, report


def _run_child(mode: str, sample_rate: int, sample_count: int) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "child",
            mode,
            str(sample_rate),
            str(sample_count),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, (
        f"child {mode} exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}"
    )
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def test_wav_upload_at_one_hertz_does_not_allocate_unbounded_resample():
    """Gradio numpy audio upload, then the streaming handler.

    A few thousand bytes of PCM whose header says 1 Hz is enough for the
    unfixed handler to ask the resampler for tens of millions of samples.
    """
    report = _run_child("upload", 1, 1000)
    _assert_allocation_stays_bounded(report)


def test_wav_upload_at_unusual_low_rate_does_not_allocate_unbounded_resample():
    """Same upload path with a rate other than 1 Hz, still far below speech."""
    report = _run_child("upload", 100, 40_000)
    _assert_allocation_stays_bounded(report)


def test_push_to_talk_low_rate_does_not_allocate_unbounded_resample():
    """Base64 WebM push-to-talk decoding resamples to 16 kHz before STT."""
    ffmpeg = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        check=False,
    )
    assert ffmpeg.returncode == 0, "ffmpeg is required to build the push-to-talk payload"
    report = _run_child("ptt", 1, 2000)
    _assert_allocation_stays_bounded(report)


def test_recognize_file_low_rate_does_not_allocate_unbounded_resample():
    """VoskSTT.recognize_file uses the same uncapped output length."""
    report = _run_child("file", 100, 40_000)
    _assert_allocation_stays_bounded(report)


def _app_with_recognizer():
    from src.app import VoiceReceptionApp

    app = VoiceReceptionApp({})
    app.stt = MagicMock()
    app.stt.recognize.return_value = ""
    app.llm = None
    return app


def _recognized_length(app) -> int:
    assert app.stt.recognize.called
    audio = app.stt.recognize.call_args[0][0]
    return int(len(audio))


def test_ordinary_speech_rates_still_reach_recognizer():
    """16 kHz and 8 kHz clips of about a second must still be recognized."""
    app = _app_with_recognizer()
    clip_16k = np.zeros(TARGET_RATE, dtype=np.int16)
    list(app.process_audio_streaming((TARGET_RATE, clip_16k)))
    length_16k = _recognized_length(app)
    assert 1_000 <= length_16k <= TARGET_RATE * 30

    app.stt.recognize.reset_mock()
    clip_8k = np.zeros(8_000, dtype=np.int16)
    list(app.process_audio_streaming((8_000, clip_8k)))
    length_8k = _recognized_length(app)
    assert 1_000 <= length_8k <= TARGET_RATE * 30


def test_ordinary_push_to_talk_clip_still_reaches_recognizer():
    """A one-second 16 kHz WebM clip must still reach recognition."""
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, check=False)
    if ffmpeg.returncode != 0:
        pytest.skip("ffmpeg is required to build a normal push-to-talk clip")

    from src.app import VoiceReceptionApp

    with tempfile.TemporaryDirectory() as tmp:
        webm_path = str(Path(tmp) / "speech.webm")
        built = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                "/dev/zero",
                "-t",
                "1",
                "-c:a",
                "libopus",
                "-f",
                "webm",
                webm_path,
            ],
            capture_output=True,
            check=False,
        )
        assert built.returncode == 0, built.stderr[-2000:]
        payload = Path(webm_path).read_bytes()

    import base64

    app = VoiceReceptionApp({})
    app.stt = MagicMock()
    app.stt.recognize.return_value = ""
    app.llm = None
    list(app.process_base64_audio(base64.b64encode(payload).decode("ascii")))
    length = _recognized_length(app)
    assert 1_000 <= length <= TARGET_RATE * 30


# ---------------------------------------------------------------------------
# Child process. Measures the real handler in a fresh address space so the
# peak RSS is only this call.
# ---------------------------------------------------------------------------


def _emit(report: dict) -> None:
    sys.stdout.write(json.dumps(report) + "\n")
    sys.stdout.flush()


def _child_upload(sample_rate: int, sample_count: int) -> None:
    import scipy.signal  # noqa: F401  (load before the measurement)
    from gradio.components.audio import Audio
    from gradio.data_classes import FileData

    from src.app import VoiceReceptionApp

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = str(Path(tmp) / "upload.wav")
        _write_pcm_wav(wav_path, sample_rate, sample_count)
        component = Audio(type="numpy", sources=["upload"], render=False)
        decoded_rate, decoded = component.preprocess(FileData(path=wav_path))

    app = VoiceReceptionApp({})
    app.stt = MagicMock()
    app.stt.recognize.return_value = ""
    app.llm = None
    before = _rss_kb()
    raised = None
    try:
        list(app.process_audio_streaming((decoded_rate, decoded)))
    except Exception as exc:  # noqa: BLE001 - the report records the failure mode
        raised = type(exc).__name__
    after = _rss_kb()
    stt_len = None
    if app.stt.recognize.called:
        stt_len = int(len(app.stt.recognize.call_args[0][0]))
    inflated = int(len(decoded) * TARGET_RATE / int(decoded_rate))
    _emit(
        {
            "raised": raised,
            "sample_rate": int(decoded_rate),
            "input_samples": int(len(decoded)),
            "inflated": inflated,
            "stt_len": stt_len,
            "rss_before_kb": before,
            "rss_after_kb": after,
        }
    )


def _child_ptt(sample_rate: int, sample_count: int) -> None:
    import base64

    from pydub import AudioSegment

    from src.app import VoiceReceptionApp

    with tempfile.TemporaryDirectory() as tmp:
        pcm_path = str(Path(tmp) / "in.pcm")
        webm_path = str(Path(tmp) / "in.webm")
        Path(pcm_path).write_bytes(b"\x00\x01" * sample_count)
        built = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-i",
                pcm_path,
                "-c:a",
                "libvorbis",
                "-f",
                "webm",
                webm_path,
            ],
            capture_output=True,
            check=False,
        )
        if built.returncode != 0:
            _emit(
                {
                    "raised": "FfmpegFailed",
                    "detail": built.stderr.decode("utf-8", "replace")[-500:],
                    "sample_rate": sample_rate,
                    "input_samples": 0,
                    "inflated": 0,
                    "stt_len": None,
                    "rss_before_kb": 0,
                    "rss_after_kb": 0,
                }
            )
            return
        probed = AudioSegment.from_file(webm_path, format="webm")
        decoded_rate = int(probed.frame_rate)
        decoded_samples = len(probed.raw_data) // probed.sample_width
        payload = base64.b64encode(Path(webm_path).read_bytes()).decode("ascii")
        del probed

        app = VoiceReceptionApp({})
        app.stt = MagicMock()
        app.stt.recognize.return_value = ""
        app.llm = None
        before = _rss_kb()
        raised = None
        try:
            list(app.process_base64_audio(payload))
        except Exception as exc:  # noqa: BLE001
            raised = type(exc).__name__
        after = _rss_kb()

    stt_len = None
    if app.stt.recognize.called:
        stt_len = int(len(app.stt.recognize.call_args[0][0]))
    inflated = int(decoded_samples * TARGET_RATE / decoded_rate) if decoded_rate else 0
    _emit(
        {
            "raised": raised,
            "sample_rate": decoded_rate,
            "input_samples": decoded_samples,
            "inflated": inflated,
            "stt_len": stt_len,
            "rss_before_kb": before,
            "rss_after_kb": after,
        }
    )


def _child_file(sample_rate: int, sample_count: int) -> None:
    import soundfile as sf
    import scipy.signal  # noqa: F401

    from src.stt.vosk_stt import VoskSTT

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = str(Path(tmp) / "clip.wav")
        sf.write(wav_path, np.zeros(sample_count, dtype=np.int16), sample_rate)
        decoded, decoded_rate = sf.read(wav_path, dtype="int16")

        engine = VoskSTT.__new__(VoskSTT)
        engine.sample_rate = TARGET_RATE
        engine.dictionary = None
        seen: dict[str, int] = {}

        def _capture(audio_data):
            seen["len"] = int(len(audio_data))
            return ""

        engine.recognize = _capture
        before = _rss_kb()
        raised = None
        try:
            engine.recognize_file(wav_path)
        except Exception as exc:  # noqa: BLE001
            raised = type(exc).__name__
        after = _rss_kb()

    inflated = int(len(decoded) * TARGET_RATE / int(decoded_rate))
    _emit(
        {
            "raised": raised,
            "sample_rate": int(decoded_rate),
            "input_samples": int(len(decoded)),
            "inflated": inflated,
            "stt_len": seen.get("len"),
            "rss_before_kb": before,
            "rss_after_kb": after,
        }
    )


def _child_main() -> None:
    mode = sys.argv[2]
    sample_rate = int(sys.argv[3])
    sample_count = int(sys.argv[4])
    if mode == "upload":
        _child_upload(sample_rate, sample_count)
    elif mode == "ptt":
        _child_ptt(sample_rate, sample_count)
    elif mode == "file":
        _child_file(sample_rate, sample_count)
    else:
        raise SystemExit(f"unknown child mode {mode}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child_main()
    else:
        raise SystemExit("run with pytest")
