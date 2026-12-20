"""Install and start Ollama, then pull every model Verbatim uses. Safe to re-run: it only does what's missing.

The model list comes from verbatim.llm, so it always matches what the code calls.

Run: make models
"""

import os
import platform
import re
import shutil
import subprocess
import time
from urllib.parse import urlparse

import ollama
from dotenv import load_dotenv

from verbatim.llm import DECISION_MODEL, DEFAULT_CHAT_MODEL, EMBED_MODEL, base_url, local_model

# autotrust-jev needs this Ollama version or newer (`ollama show autotrust-jev:9b` lists it under "requires").
MIN_VERSION = (0, 40, 15)
SERVER_WAIT_S = 30
DOWNLOAD_URL = "https://ollama.com/download"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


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
            raise SystemExit(f"Ollama didn't start within {SERVER_WAIT_S}s at {base_url()}.")
        time.sleep(1)


def pull_missing(client: ollama.Client, models: list[str]) -> None:
    installed = {m.model for m in client.list().models}
    for name in models:
        if name in installed or f"{name}:latest" in installed:
            print(f"✓ {name}")
            continue
        print(f"Pulling {name} (one-time download)...")
        subprocess.run(["ollama", "pull", name], check=True)


def main() -> None:
    load_dotenv()
    models = required_models()  # validates the model settings before installing anything
    if urlparse(base_url()).hostname not in LOCAL_HOSTS:
        raise SystemExit(
            f"OLLAMA_BASE_URL is {base_url()}, not this machine. `make models` installs Ollama here; "
            f"on that server, pull these models instead: {', '.join(models)}"
        )
    ensure_installed()
    client = ollama.Client(host=base_url())
    ensure_running(client)
    pull_missing(client, models)
    print(f"✅ Ollama is running at {base_url()} with every model Verbatim uses.")


if __name__ == "__main__":
    main()
