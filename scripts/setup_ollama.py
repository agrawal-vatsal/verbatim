"""Install and start Ollama, then pull every model Verbatim uses. Safe to re-run: it only does what's missing.

When OLLAMA_BASE_URL points at another machine, nothing is installed here: missing models are pulled on that server,
and setup stops if that server can't be reached.

The model list comes from verbatim.llm, so it always matches what the code calls.

Run: make models
"""

import os
import platform
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from urllib.parse import urlparse

import ollama
from dotenv import load_dotenv

from verbatim.llm import DECISION_MODEL, DEFAULT_CHAT_MODEL, EMBED_MODEL, base_url, local_model

# autotrust-jev needs this Ollama version or newer (`ollama show autotrust-jev:9b` lists it under "requires").
MIN_VERSION = (0, 40, 15)
SERVER_WAIT_S = 30
DOWNLOAD_URL = "https://ollama.com/download"


def is_this_machine(url: str) -> bool:
    """Whether the URL's host is this machine: it resolves to an address this machine can bind.

    Covers every loopback address, 0.0.0.0, and the machine's own hostname and network IPs.
    """
    try:
        addresses = socket.getaddrinfo(urlparse(url).hostname, None)
    except socket.gaierror:
        return False
    for family, _, _, _, address in addresses:
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            try:
                sock.bind((address[0], 0))
            except OSError:
                continue
            return True
    return False


def required_models() -> list[str]:
    return [local_model(os.getenv("OLLAMA_MODEL") or DEFAULT_CHAT_MODEL), EMBED_MODEL, DECISION_MODEL]


def parse_version(text: str) -> tuple[int, ...] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(part) for part in match.groups()) if match else None


def _brew_available() -> bool:
    return platform.system() == "Darwin" and shutil.which("brew") is not None


def _brew_manages_ollama() -> bool:
    return _brew_available() and subprocess.run(["brew", "list", "--formula", "ollama"], capture_output=True).returncode == 0


def ensure_installed() -> None:
    if shutil.which("ollama") is None:
        if not _brew_available():
            raise SystemExit(f"Ollama is not installed. Install it from {DOWNLOAD_URL}, then re-run `make models`.")
        print("Installing Ollama with Homebrew...")
        subprocess.run(["brew", "install", "ollama"], check=True)

    out = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
    version = parse_version(out.stdout + out.stderr)
    if version is None or version < MIN_VERSION:
        need = ".".join(map(str, MIN_VERSION))
        if not _brew_manages_ollama():
            raise SystemExit(f"Ollama {need} or newer is needed (found {version}). Update it from {DOWNLOAD_URL}.")
        print(f"Upgrading Ollama to {need} or newer with Homebrew...")
        subprocess.run(["brew", "upgrade", "ollama"], check=True)


def _server_up(client: ollama.Client) -> bool:
    try:
        client.list()
    except Exception:  # noqa: BLE001 - any failure here means "not running yet"
        return False
    return True


def ensure_running(client: ollama.Client) -> None:
    if _server_up(client):
        return
    print("Starting the Ollama server...")
    if _brew_manages_ollama():
        subprocess.run(["brew", "services", "start", "ollama"], check=True)  # also starts it after a reboot
    else:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + SERVER_WAIT_S
    while not _server_up(client):
        if time.monotonic() > deadline:
            raise SystemExit(
                f"Ollama didn't start within {SERVER_WAIT_S}s at {base_url()}. Ollama listens only on 127.0.0.1 "
                "by default: to reach it at another address of this machine, start it with OLLAMA_HOST=0.0.0.0."
            )
        time.sleep(1)


def _pull_with_cli(name: str) -> None:
    subprocess.run(["ollama", "pull", name], check=True)  # shows download progress


def pull_missing(client: ollama.Client, models: list[str], pull: Callable[[str], object] = _pull_with_cli) -> None:
    installed = {m.model for m in client.list().models}
    for name in models:
        if name in installed or f"{name}:latest" in installed:
            print(f"✓ {name}")
            continue
        print(f"Pulling {name} (one-time download)...")
        pull(name)


def set_up_remote(client: ollama.Client, models: list[str]) -> None:
    """Ollama on another machine: install nothing here, but pull missing models on that server."""
    try:
        pull_missing(client, models, pull=client.pull)
    except (ConnectionError, ollama.ResponseError) as e:
        raise SystemExit(
            f"Couldn't set up the models on the Ollama at {base_url()} ({type(e).__name__}: {e}). "
            f"Start Ollama on that machine, or run `ollama pull` there for: {', '.join(models)}"
        ) from e
    print(f"✅ The Ollama at {base_url()} has every model Verbatim uses.")


def main() -> None:
    load_dotenv()
    models = required_models()  # validates the model settings before installing anything
    client = ollama.Client(host=base_url())
    if not is_this_machine(base_url()):
        set_up_remote(client, models)
        return
    ensure_installed()
    ensure_running(client)
    pull_missing(client, models)
    print(f"✅ Ollama is running at {base_url()} with every model Verbatim uses.")


if __name__ == "__main__":
    main()
