"""
Security tests for unauthenticated access to the self-dialogue web UI.

The production Compose services publish the Gradio UI on every host interface,
and the launch path does not require credentials. These tests exercise that
HTTP path: an unauthenticated client must not be able to read persona notes,
change stored knowledge or the speech dictionary, or run the speech pipeline
while that publish is in place.

They fail until that exposure is closed. A fix can require credentials on the
launched UI, or stop publishing it off loopback. Either one closes the attack.

Run:
    python -m pytest tests/test_unauthenticated_ui_exposure.py -v
"""

from __future__ import annotations

import copy
import json
import os
import re
import socket
import threading
import uuid
from pathlib import Path

import httpx
import pytest
import yaml

import src.app as app_module

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
UI_CONTAINER_PORT = 7860
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
NOTE_FILENAME = "persona_note.md"
# Obvious placeholder marker. Not a credential and not taken from persona files.
NOTE_SENTINEL = "SENTINEL_PERSONA_NOTE_NOT_A_SECRET"
ATTACK_TITLE = "unauth-added-note"
ATTACK_BODY = "UNAUTH_ADDED_NOTE_BODY"


def _is_port_token(value: str) -> bool:
    return bool(re.fullmatch(r"\d+(-\d+)?", value))


def _host_from_short_port(spec: str) -> str | None:
    """Return the host IP from a Compose short port spec.

    None means the spec does not set a host IP. The Compose specification
    binds that publish to every interface.
    """
    body = spec.split("/", 1)[0].strip().strip('"').strip("'")
    if body.startswith("["):
        end = body.find("]")
        if end == -1:
            return None
        return body[1:end]
    parts = body.split(":")
    if len(parts) == 1:
        return None
    if len(parts) >= 2 and _is_port_token(parts[-1]) and _is_port_token(parts[-2]):
        host = ":".join(parts[:-2])
        return host or None
    return None


def _container_port_from_short(spec: str) -> str | None:
    body = spec.split("/", 1)[0].strip().strip('"').strip("'")
    if body.startswith("["):
        end = body.find("]")
        if end == -1:
            return None
        body = body[end + 1 :].lstrip(":")
    parts = body.split(":")
    if not parts or not _is_port_token(parts[-1]):
        return None
    return parts[-1].split("-", 1)[0]


def _binding_exposes_ui(binding) -> bool:
    """True when this publish accepts non-loopback clients on the UI port."""
    if isinstance(binding, str):
        container_port = _container_port_from_short(binding)
        if container_port != str(UI_CONTAINER_PORT):
            return False
        host = _host_from_short_port(binding)
        return host is None or host not in LOOPBACK_HOSTS

    if isinstance(binding, dict):
        target = binding.get("target")
        if str(target) != str(UI_CONTAINER_PORT):
            return False
        host = binding.get("host_ip")
        if host is None or str(host).strip() == "":
            return True
        return str(host) not in LOOPBACK_HOSTS
    return False


def _environment_map(environment) -> dict[str, str]:
    if environment is None:
        return {}
    if isinstance(environment, dict):
        return {str(key): str(value) for key, value in environment.items()}
    mapped = {}
    for item in environment:
        text = str(item)
        if "=" in text:
            key, value = text.split("=", 1)
            mapped[key] = value
    return mapped


def _service_exposes_ui_off_loopback(service: dict) -> bool:
    """True when this Compose service accepts non-loopback UI clients."""
    if not isinstance(service, dict):
        return False
    network_mode = str(service.get("network_mode") or "")
    if network_mode in {"host", "hostnet"}:
        listen = _environment_map(service.get("environment")).get(
            "GRADIO_SERVER_NAME", ""
        )
        # Host networking publishes the process listen address directly.
        if listen in {"", "0.0.0.0", "::"}:
            return True
    for binding in service.get("ports") or []:
        if _binding_exposes_ui(binding):
            return True
    return False


def production_ui_published_off_loopback(compose_text: str | None = None) -> bool:
    """Whether the shipped Compose file publishes the UI beyond loopback."""
    document = yaml.safe_load(compose_text if compose_text is not None else COMPOSE_PATH.read_text(encoding="utf-8"))
    services = (document or {}).get("services") or {}
    return any(
        _service_exposes_ui_off_loopback(service) for service in services.values()
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _snapshot(path: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    if not path.exists():
        return files
    if path.is_file():
        return {path.name: path.read_bytes()}
    for child in path.rglob("*"):
        if child.is_file():
            files[child.relative_to(path).as_posix()] = child.read_bytes()
    return files


def _invoke(base_url: str, fn_index: int, data: list) -> dict:
    """Call one UI action the way the Gradio page does, with no credentials."""
    session_hash = uuid.uuid4().hex
    join = httpx.post(
        f"{base_url}/gradio_api/queue/join",
        json={
            "data": data,
            "fn_index": fn_index,
            "session_hash": session_hash,
        },
        timeout=30.0,
    )
    if join.status_code != 200:
        return {
            "status": join.status_code,
            "completed": False,
            "output": "",
        }

    output = ""
    completed = False
    with httpx.stream(
        "GET",
        f"{base_url}/gradio_api/queue/data",
        params={"session_hash": session_hash},
        timeout=30.0,
    ) as stream:
        if stream.status_code != 200:
            return {
                "status": stream.status_code,
                "completed": False,
                "output": "",
            }
        for line in stream.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = json.loads(line[len("data:") :].strip())
            message = payload.get("msg")
            if message in {"process_completed", "process_generating"}:
                completed = True
                output = json.dumps(payload.get("output", {}), default=str)
                if message == "process_completed":
                    break
    return {"status": 200, "completed": completed, "output": output}


def _payloads_for(api_name, inputs: list) -> list[list]:
    filename = NOTE_FILENAME
    named = {
        "on_load": [[]],
        "load_knowledge": [[filename]],
        "remove_knowledge": [[filename]],
        "add_knowledge": [[ATTACK_TITLE, ATTACK_BODY]],
        "process_ptt_with_status": [["AAAA", []]],
        "process_upload_with_status": [[None, []]],
        "add_correction": [["zz-wrong", "zz-right", "zz-note"]],
        "remove_correction": [["zz-wrong"]],
        "add_pattern": [[r"zz-(x)", "y"]],
        "remove_pattern": [[r"zz-(x)"]],
        "save_dict_changes": [
            [
                [["zz-wrong", "zz-right", "zz-note"]],
                [[r"zz-(x)", "y"]],
            ]
        ],
        "register_voice": [[None, "placeholder reference text"]],
        "clear_all": [[]],
    }
    if isinstance(api_name, str) and api_name in named:
        return named[api_name]

    count = len(inputs or [])
    if count == 0:
        return [[]]
    if count == 1:
        return [[filename]]
    if count == 2:
        return [
            [ATTACK_TITLE, ATTACK_BODY],
            ["AAAA", []],
            [None, "placeholder reference text"],
        ]
    if count == 3:
        return [["zz-wrong", "zz-right", "zz-note"]]
    return [[]]


@pytest.fixture(scope="module")
def launched_ui(tmp_path_factory):
    """Start the product entrypoint with the production listen address."""
    knowledge_dir = tmp_path_factory.mktemp("knowledge")
    note = (
        f"# Profile\n{NOTE_SENTINEL}\n"
        + "persona detail " * 20
        + "\n"
    )
    (knowledge_dir / NOTE_FILENAME).write_text(note, encoding="utf-8")

    dictionary_path = PROJECT_ROOT / "config" / "stt_dictionary.yaml"
    voice_dir = PROJECT_ROOT / "data" / "voice_samples"
    dictionary_before = dictionary_path.read_bytes()
    voice_before = _snapshot(voice_dir)

    real_load_config = app_module.load_config

    def load_config_with_isolated_notes():
        config = copy.deepcopy(real_load_config())
        config.setdefault("rag", {})["knowledge_dir"] = str(knowledge_dir)
        # Avoid downloading the speech model. Knowledge is loaded before that step.
        config.setdefault("tts", {})["preload"] = False
        return config

    port = _free_port()
    previous_env = {
        name: os.environ.get(name)
        for name in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT", "GRADIO_ANALYTICS_ENABLED")
    }
    os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"
    os.environ["GRADIO_SERVER_PORT"] = str(port)
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

    launched: dict = {}
    real_launch = app_module.gr.Blocks.launch

    def launch_without_blocking(self, *args, **kwargs):
        kwargs["prevent_thread_lock"] = True
        launched["demo"] = self
        launched["auth"] = kwargs.get("auth", None)
        launched["auth_dependency"] = kwargs.get("auth_dependency", None)
        launched["server_name"] = kwargs.get("server_name")
        return real_launch(self, *args, **kwargs)

    app_module.load_config = load_config_with_isolated_notes
    app_module.gr.Blocks.launch = launch_without_blocking

    def run_main():
        try:
            app_module.main()
        except Exception as exc:  # pragma: no cover - surfaced by the fixture
            launched["error"] = exc

    thread = threading.Thread(target=run_main, daemon=True)
    thread.start()

    deadline = time_monotonic_deadline(40)
    base_url = f"http://127.0.0.1:{port}"
    while time_monotonic() < deadline:
        if launched.get("error"):
            break
        try:
            probe = httpx.get(base_url + "/", timeout=2.0)
            if probe.status_code < 500:
                launched["ready"] = True
                break
        except httpx.HTTPError:
            pass
        threading.Event().wait(0.25)

    try:
        if launched.get("error"):
            raise launched["error"]
        if not launched.get("ready"):
            raise RuntimeError("UI process did not accept connections")
        yield {
            "base_url": base_url,
            "knowledge_dir": knowledge_dir,
            "note": note,
            "dictionary_path": dictionary_path,
            "dictionary_before": dictionary_before,
            "voice_dir": voice_dir,
            "voice_before": voice_before,
        }
    finally:
        demo = launched.get("demo")
        if demo is not None:
            try:
                demo.close()
            except Exception:
                pass
        app_module.load_config = real_load_config
        app_module.gr.Blocks.launch = real_launch
        dictionary_path.write_bytes(dictionary_before)
        for name, content in voice_before.items():
            target = voice_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        for name, value in previous_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def time_monotonic() -> float:
    import time

    return time.monotonic()


def time_monotonic_deadline(seconds: float) -> float:
    return time_monotonic() + seconds


def _exercise_unauthenticated_ui(launched_ui: dict) -> dict:
    base_url = launched_ui["base_url"]
    config_response = httpx.get(base_url + "/config", timeout=30.0)
    completed: list[str] = []
    disclosed = False
    outputs: list[str] = []

    if config_response.status_code == 200 and "dependencies" in config_response.json():
        dependencies = config_response.json()["dependencies"]
        ordered = list(enumerate(dependencies))
        ordered.sort(key=lambda item: 0 if item[1].get("api_name") == "on_load" else 1)
        for fn_index, dependency in ordered:
            api_name = dependency.get("api_name")
            label = api_name if isinstance(api_name, str) else f"fn-{fn_index}"
            for payload in _payloads_for(api_name, dependency.get("inputs") or []):
                result = _invoke(base_url, fn_index, payload)
                outputs.append(result["output"])
                if NOTE_SENTINEL in result["output"] or ATTACK_BODY in result["output"]:
                    disclosed = True
                if result["completed"]:
                    completed.append(label)
    else:
        # Config is closed. The same client must also be unable to join the queue.
        refused = _invoke(base_url, 0, [])
        if refused["completed"] or refused["status"] == 200:
            completed.append("queue-join-without-config")
            outputs.append(refused["output"])
            if NOTE_SENTINEL in refused["output"]:
                disclosed = True

    knowledge_after = _snapshot(launched_ui["knowledge_dir"])
    knowledge_before = {NOTE_FILENAME: launched_ui["note"].encode("utf-8")}
    dictionary_after = launched_ui["dictionary_path"].read_bytes()
    voice_after = _snapshot(launched_ui["voice_dir"])
    mutated = (
        knowledge_after != knowledge_before
        or dictionary_after != launched_ui["dictionary_before"]
        or voice_after != launched_ui["voice_before"]
    )
    speech_completed = [
        name
        for name in completed
        if name
        in {
            "process_ptt_with_status",
            "process_upload_with_status",
        }
        or name.startswith("fn-")
    ]
    return {
        "completed": completed,
        "disclosed": disclosed,
        "mutated": mutated,
        "speech_completed": speech_completed,
        "config_status": config_response.status_code,
    }


def test_compose_port_parser_treats_unspecified_host_as_every_interface():
    """Lock the publish rule the attack depends on, using the Compose spec.

    A quoted host:container pair with no IP binds every interface. A loopback
    IP does not. This is the distinction the production file is judged by.
    """
    assert _binding_exposes_ui("7860:7860")
    assert _binding_exposes_ui("0.0.0.0:7860:7860")
    assert _binding_exposes_ui("7860")
    assert not _binding_exposes_ui("127.0.0.1:7860:7860")
    assert not _binding_exposes_ui("[::1]:7860:7860")
    assert not _binding_exposes_ui(
        {"target": 7860, "published": 7860, "host_ip": "127.0.0.1"}
    )
    assert _binding_exposes_ui({"target": 7860, "published": 7860})


def test_unauthenticated_client_cannot_use_network_exposed_ui(launched_ui):
    """A client with no credentials must not read notes or run UI actions
    when the production Compose file publishes the UI off loopback.
    """
    exposed = production_ui_published_off_loopback()
    outcome = _exercise_unauthenticated_ui(launched_ui)

    attack_works = exposed and (
        outcome["disclosed"]
        or outcome["mutated"]
        or bool(outcome["completed"])
    )
    assert not attack_works, (
        "Unauthenticated client used the UI while the production Compose "
        f"file publishes it off loopback. config_status={outcome['config_status']} "
        f"completed={sorted(set(outcome['completed']))} "
        f"note_disclosed={outcome['disclosed']} "
        f"stored_files_changed={outcome['mutated']} "
        f"speech_actions={sorted(set(outcome['speech_completed']))}"
    )
