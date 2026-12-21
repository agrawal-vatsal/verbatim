"""scripts.setup_ollama with every external command and the Ollama client faked: nothing is installed or pulled."""

import socket
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import setup_ollama
from tests.conftest import run_main

ALL_MODELS = ["gemma4:12b", "qwen3-embedding:0.6b", "autotrust-jev:9b"]


@dataclass
class FakeOllama:
    """Fakes the ollama.Client: `down_checks` failed list() calls before the server answers."""

    installed: list[str] = field(default_factory=list)
    down_checks: int = 0
    pulled: list[str] = field(default_factory=list)

    def list(self) -> SimpleNamespace:
        if self.down_checks:
            self.down_checks -= 1
            raise ConnectionError("connection refused")
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.installed])

    def pull(self, name: str) -> None:
        self.pulled.append(name)
        self.installed.append(name)


@dataclass
class Machine:
    """Fakes the commands setup_ollama runs and records them."""

    system: str = "Darwin"
    tools: set[str] = field(default_factory=lambda: {"brew", "ollama"})
    version_output: str = "ollama version is 0.40.21"
    brew_has_ollama: bool = True
    commands: list[list[str]] = field(default_factory=list)
    spawned: list[list[str]] = field(default_factory=list)

    def run(self, cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(cmd)
        if cmd == ["brew", "install", "ollama"]:
            self.tools.add("ollama")
        if cmd[:2] == ["ollama", "--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=self.version_output, stderr="")
        if cmd == ["brew", "list", "--formula", "ollama"]:
            return subprocess.CompletedProcess(cmd, 0 if self.brew_has_ollama else 1)
        return subprocess.CompletedProcess(cmd, 0)


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> Machine:
    m = Machine()
    monkeypatch.setattr("platform.system", lambda: m.system)
    monkeypatch.setattr("shutil.which", lambda tool: f"/usr/bin/{tool}" if tool in m.tools else None)
    monkeypatch.setattr("subprocess.run", m.run)
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **_: m.spawned.append(cmd))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return m


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeOllama:
    fake = FakeOllama()
    monkeypatch.setattr("ollama.Client", lambda host: fake)
    return fake


def test_required_models_follow_the_code_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert setup_ollama.required_models() == ALL_MODELS
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    assert setup_ollama.required_models()[0] == "llama3.1:8b"


@pytest.mark.parametrize(
    ("text", "version"),
    [("ollama version is 0.40.21", (0, 40, 21)), ("Warning: client version is 0.5.1", (0, 5, 1)), ("garbage", None)],
)
def test_parse_version(text: str, version: tuple[int, ...] | None) -> None:
    assert setup_ollama.parse_version(text) == version


def test_ready_machine_only_checks_and_changes_nothing(machine: Machine, server: FakeOllama, capsys: pytest.CaptureFixture[str]) -> None:
    server.installed = list(ALL_MODELS)
    setup_ollama.main()
    assert [c for c in machine.commands if c[0] == "brew" and c[1] != "list"] == []
    assert not any(c[:2] == ["ollama", "pull"] for c in machine.commands)
    assert "every model Verbatim uses" in capsys.readouterr().out


def test_missing_models_are_pulled(machine: Machine, server: FakeOllama) -> None:
    server.installed = ["gemma4:12b"]
    setup_ollama.main()
    pulled = [c[2] for c in machine.commands if c[:2] == ["ollama", "pull"]]
    assert pulled == ["qwen3-embedding:0.6b", "autotrust-jev:9b"]


def test_latest_tag_counts_as_installed(server: FakeOllama, machine: Machine) -> None:
    server.installed = ["mymodel:latest"]
    setup_ollama.pull_missing(server, ["mymodel"])  # type: ignore[arg-type]
    assert not any(c[:2] == ["ollama", "pull"] for c in machine.commands)


def test_installs_ollama_with_homebrew_on_macos(machine: Machine) -> None:
    machine.tools = {"brew"}
    setup_ollama.ensure_installed()
    assert ["brew", "install", "ollama"] in machine.commands


def test_without_homebrew_explains_how_to_install(machine: Machine) -> None:
    machine.system, machine.tools = "Linux", set()
    with pytest.raises(SystemExit, match="Ollama is not installed.*ollama.com/download"):
        setup_ollama.ensure_installed()


@pytest.mark.parametrize("output", ["ollama version is 0.40.14", "no version here"])
def test_old_ollama_is_upgraded_with_homebrew(machine: Machine, output: str) -> None:
    machine.version_output = output
    setup_ollama.ensure_installed()
    assert ["brew", "upgrade", "ollama"] in machine.commands


def test_old_ollama_outside_homebrew_explains_how_to_update(machine: Machine) -> None:
    machine.version_output, machine.brew_has_ollama = "ollama version is 0.30.0", False
    with pytest.raises(SystemExit, match=r"0\.40\.15 or newer is needed \(found \(0, 30, 0\)\)"):
        setup_ollama.ensure_installed()


def test_starts_the_server_as_a_brew_service_and_waits(machine: Machine, server: FakeOllama) -> None:
    server.down_checks = 3  # the first check plus two polls while it starts
    setup_ollama.ensure_running(server)  # type: ignore[arg-type]
    assert ["brew", "services", "start", "ollama"] in machine.commands
    assert server.down_checks == 0


def test_starts_ollama_serve_when_homebrew_does_not_manage_it(machine: Machine, server: FakeOllama) -> None:
    machine.system = "Linux"
    server.down_checks = 1
    setup_ollama.ensure_running(server)  # type: ignore[arg-type]
    assert machine.spawned == [["ollama", "serve"]]


def test_gives_up_if_the_server_never_starts(machine: Machine, server: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 31.0])
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    server.down_checks = 99
    with pytest.raises(SystemExit, match="didn't start within 30s.*OLLAMA_HOST=0.0.0.0"):
        setup_ollama.ensure_running(server)  # type: ignore[arg-type]


def test_bad_model_settings_fail_before_installing_anything(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "gpt-oss:120b-cloud")
    with pytest.raises(ValueError, match="cloud model"):
        setup_ollama.main()
    assert machine.commands == []


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> None:
    # gpu-box "resolves" to a documentation address that no machine has, without a DNS lookup.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://gpu-box:11434")
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a: real("192.0.2.10" if host == "gpu-box" else host, *a))


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://[::1]:11434", "http://0.0.0.0:11434"])
def test_loopback_and_any_address_are_this_machine(url: str) -> None:
    assert setup_ollama.is_this_machine(url)


def test_another_machines_address_is_not_this_machine() -> None:
    assert not setup_ollama.is_this_machine("http://192.0.2.10:11434")


def test_a_name_that_does_not_resolve_is_not_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_dns(*_a: Any) -> None:
        raise socket.gaierror("nodename nor servname provided")
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    assert not setup_ollama.is_this_machine("http://gpu-box:11434")


def test_ollama_on_0000_is_installed_and_started_here(
    machine: Machine, server: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://0.0.0.0:11434")
    server.installed, server.down_checks = list(ALL_MODELS), 1
    setup_ollama.main()
    assert ["brew", "services", "start", "ollama"] in machine.commands


def test_an_ollama_url_without_scheme_stops_before_anything_runs(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "localhost:11434")
    with pytest.raises(ValueError, match="must be a URL"):
        setup_ollama.main()
    assert machine.commands == []


@pytest.mark.usefixtures("remote")
def test_remote_ollama_gets_missing_models_and_nothing_is_installed_here(
    machine: Machine, server: FakeOllama, capsys: pytest.CaptureFixture[str]
) -> None:
    server.installed = ["gemma4:12b"]
    setup_ollama.main()
    assert server.pulled == ["qwen3-embedding:0.6b", "autotrust-jev:9b"]
    assert machine.commands == [] and machine.spawned == []
    assert "The Ollama at http://gpu-box:11434 has every model" in capsys.readouterr().out


@pytest.mark.usefixtures("remote")
def test_ready_remote_ollama_is_left_alone(machine: Machine, server: FakeOllama) -> None:
    server.installed = list(ALL_MODELS)
    setup_ollama.main()
    assert server.pulled == [] and machine.commands == []


@pytest.mark.usefixtures("remote")
def test_unreachable_remote_ollama_stops_setup_with_what_to_do(machine: Machine, server: FakeOllama) -> None:
    server.down_checks = 1
    with pytest.raises(SystemExit, match=r"on the Ollama at http://gpu-box:11434 \(ConnectionError: connection refused\)\. "
                                         r"Start Ollama on that machine.*gemma4:12b, qwen3-embedding:0\.6b, autotrust-jev:9b"):
        setup_ollama.main()
    assert machine.commands == [] and machine.spawned == []


def test_runs_as_module(machine: Machine, server: FakeOllama, capsys: pytest.CaptureFixture[str]) -> None:
    server.installed = list(ALL_MODELS)
    run_main("scripts.setup_ollama")
    assert "every model Verbatim uses" in capsys.readouterr().out
