"""Default Compose deployment must not serve Ollama to anonymous off-host clients.

The production compose file starts the Ollama service with no profile and publishes
its API port. These tests bring that deployment up and call every local model
operation with no credentials from a non-loopback address.

They fail while that port accepts the calls. They pass once an off-host anonymous
client can no longer list, run, create, delete, copy, push, pull, or upload into
the model store — whether the port is unpublished, bound to loopback, or the
listener rejects unauthenticated requests.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "docker-compose.yml"

# Local model operations registered without an authentication middleware.
# Cloud-account routes (/api/me, /api/balance, /api/usage, /api/signout) and
# the experimental web search/fetch proxies are not part of this set: they
# forward to the vendor cloud with the server's own credential and do not
# read or replace the local model store.
MODEL_OPERATIONS = [
    ("list", "GET", "/api/tags", None),
    ("list_openai", "GET", "/v1/models", None),
    ("show", "POST", "/api/show", {"model": "qwen3:30b-a3b"}),
    ("ps", "GET", "/api/ps", None),
    ("generate", "POST", "/api/generate", {"model": "qwen3:30b-a3b", "prompt": "ping", "stream": False}),
    ("chat", "POST", "/api/chat", {
        "model": "qwen3:30b-a3b",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
    }),
    ("completions", "POST", "/v1/completions", {"model": "qwen3:30b-a3b", "prompt": "ping", "stream": False}),
    ("chat_completions", "POST", "/v1/chat/completions", {
        "model": "qwen3:30b-a3b",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
    }),
    ("messages", "POST", "/v1/messages", {
        "model": "qwen3:30b-a3b",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
    }),
    ("embed", "POST", "/api/embed", {"model": "qwen3:30b-a3b", "input": "ping"}),
    ("embeddings", "POST", "/api/embeddings", {"model": "qwen3:30b-a3b", "prompt": "ping"}),
    ("embeddings_openai", "POST", "/v1/embeddings", {"model": "qwen3:30b-a3b", "input": "ping"}),
    # Names that cannot be resolved are enough: a handler that answers at all
    # has already accepted an anonymous caller. Invalid names avoid a registry
    # download or a manifest write.
    ("create", "POST", "/api/create", {"model": "not a valid model", "stream": False}),
    ("delete", "DELETE", "/api/delete", {"model": "qwen3:30b-a3b"}),
    ("pull", "POST", "/api/pull", {"model": "not a valid model", "stream": False}),
    ("push", "POST", "/api/push", {"model": "not a valid model", "stream": False}),
    ("copy", "POST", "/api/copy", {"source": "not a valid model", "destination": "also not valid"}),
    ("blob", "POST", "/api/blobs/not-a-digest", b""),
]

REFUSAL_STATUSES = {401, 403}


def _run(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _compose(*args: str, extra_files: list[Path] | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    command = ["docker", "compose", "-f", str(COMPOSE_FILE)]
    for path in extra_files or []:
        command.extend(["-f", str(path)])
    command.extend(args)
    return _run(command, timeout=timeout)


def _non_loopback_ips() -> list[str]:
    addresses: list[str] = []
    probe = _run(["ip", "-j", "addr"])
    if probe.returncode == 0 and probe.stdout.strip():
        for link in json.loads(probe.stdout):
            for info in link.get("addr_info") or []:
                local = info.get("local")
                if local:
                    addresses.append(local)
    else:
        for family, _, _, _, sockaddr in socket.getaddrinfo(socket.gethostname(), None):
            if family in (socket.AF_INET, socket.AF_INET6):
                addresses.append(sockaddr[0])

    unique: list[str] = []
    for raw in addresses:
        try:
            parsed = ipaddress.ip_address(raw.split("%")[0])
        except ValueError:
            continue
        if parsed.is_loopback:
            continue
        text = str(parsed)
        if text not in unique:
            unique.append(text)
    return unique


def _published_bindings(extra_files: list[Path] | None = None) -> list[tuple[str, str, int]]:
    """Return (container, host_ip, host_port) for every port the running project publishes."""
    listed = _compose("ps", "-q", extra_files=extra_files)
    if listed.returncode != 0:
        pytest.fail(f"docker compose ps failed:\n{listed.stderr}")
    container_ids = [line for line in listed.stdout.split() if line]
    bindings: list[tuple[str, str, int]] = []
    for container_id in container_ids:
        inspected = _run(["docker", "inspect", container_id])
        if inspected.returncode != 0:
            pytest.fail(f"docker inspect failed:\n{inspected.stderr}")
        payload = json.loads(inspected.stdout)
        ports = (payload[0].get("NetworkSettings") or {}).get("Ports") or {}
        for mappings in ports.values():
            for mapping in mappings or []:
                host_ip = mapping.get("HostIp") or ""
                host_port = mapping.get("HostPort") or ""
                if host_port:
                    bindings.append((container_id, host_ip, int(host_port)))
    return bindings


def _is_loopback_bind(host_ip: str) -> bool:
    if host_ip in {"", "0.0.0.0", "::", "[::]"}:
        return False
    try:
        return ipaddress.ip_address(host_ip).is_loopback
    except ValueError:
        return False


def _destinations(host_ip: str) -> list[str]:
    if host_ip in {"", "0.0.0.0", "::", "[::]"}:
        family = socket.AF_INET6 if ":" in host_ip else socket.AF_INET
        if host_ip in {"", "0.0.0.0"}:
            family = socket.AF_INET
        found = []
        for raw in _non_loopback_ips():
            parsed = ipaddress.ip_address(raw)
            if (parsed.version == 4 and family == socket.AF_INET) or (
                parsed.version == 6 and family == socket.AF_INET6
            ):
                found.append(raw)
        if found:
            return found
        return ["127.0.0.1" if family == socket.AF_INET else "::1"]
    return [host_ip]


def _anonymous_call(ip: str, port: int, method: str, path: str, body) -> tuple[int | None, str]:
    host = f"[{ip}]" if ":" in ip else ip
    url = f"http://{host}:{port}{path}"
    data = None
    headers = {}
    if body is not None:
        if isinstance(body, bytes):
            data = body
        else:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            return response.status, ""
    except urllib.error.HTTPError as error:
        return error.code, ""
    except Exception as error:
        return None, type(error).__name__


def _refused(status: int | None) -> bool:
    return status is None or status in REFUSAL_STATUSES


def _gpu_driver_missing(result: subprocess.CompletedProcess[str]) -> bool:
    text = result.stderr + result.stdout
    return "could not select device driver" in text and "nvidia" in text


def _bring_up() -> list[Path]:
    """Start the default project.

    `docker compose up` starts ollama because that service has no profile.
    Starting it by name is the documented deploy command and also starts the
    service when a profile is added later.

    The compose service reserves an NVIDIA GPU. That reservation does not
    configure authentication. On a host with no NVIDIA driver the container
    never reaches the listener, so this retries with the device reservation
    cleared and every other service setting — image, environment, command,
    and published ports — taken from the product compose file.
    """
    extra_files: list[Path] = []
    for args in (("up", "-d"), ("up", "-d", "ollama")):
        result = _compose(*args, extra_files=extra_files, timeout=900)
        if result.returncode == 0 or not _gpu_driver_missing(result):
            if result.returncode != 0:
                pytest.fail(
                    "docker compose "
                    + " ".join(args)
                    + " failed:\n"
                    + result.stderr
                    + result.stdout
                )
            continue
        override = Path(tempfile.mkstemp(prefix="ollama-no-gpu-", suffix=".yml")[1])
        override.write_text("services:\n  ollama:\n    deploy: !reset {}\n", encoding="utf-8")
        extra_files = [override]
        result = _compose(*args, extra_files=extra_files, timeout=900)
        if result.returncode != 0:
            pytest.fail(
                "docker compose "
                + " ".join(args)
                + " failed after clearing the unmet GPU reservation:\n"
                + result.stderr
                + result.stdout
            )
    return extra_files


def test_anonymous_offhost_client_cannot_use_published_ollama_model_api():
    """An unauthenticated client on a non-loopback address cannot use the model API."""
    if not COMPOSE_FILE.is_file():
        pytest.fail(f"missing {COMPOSE_FILE}")

    extra_files = _bring_up()
    try:
        bindings = _published_bindings(extra_files)
        exposed = [binding for binding in bindings if not _is_loopback_bind(binding[1])]
        if not exposed:
            return

        failures: list[str] = []
        ready = False
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not ready:
            for _container_id, host_ip, host_port in exposed:
                for destination in _destinations(host_ip):
                    status, _detail = _anonymous_call(destination, host_port, "GET", "/api/version", None)
                    if status is not None:
                        ready = True
                        break
                if ready:
                    break
            if not ready:
                time.sleep(1)
        if not ready:
            # The published port never accepted a TCP connection. Off-host
            # clients cannot reach the model API.
            return

        seen: set[tuple[str, int, str]] = set()
        for container_id, host_ip, host_port in exposed:
            for destination in _destinations(host_ip):
                for name, method, path, body in MODEL_OPERATIONS:
                    key = (destination, host_port, name)
                    if key in seen:
                        continue
                    seen.add(key)
                    status, detail = _anonymous_call(destination, host_port, method, path, body)
                    if not _refused(status):
                        where = f"{destination}:{host_port}"
                        failures.append(
                            f"{name} {method} {path} on {where} via container {container_id[:12]} "
                            f"returned HTTP {status} with no credentials ({detail})".rstrip()
                        )

        assert not failures, (
            "Anonymous off-host clients can use the Ollama model API published by "
            "docker compose up:\n" + "\n".join(failures)
        )
    finally:
        stopped = _compose("stop", extra_files=extra_files, timeout=120)
        for path in extra_files:
            path.unlink(missing_ok=True)
        if stopped.returncode != 0:
            pytest.fail(f"docker compose stop failed:\n{stopped.stderr}")
