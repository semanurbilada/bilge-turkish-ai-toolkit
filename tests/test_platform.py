"""Windows sürümünü, PATH dışı kurulumları ve Türkçe karakterleri sınar."""

import csv
import json
from dataclasses import asdict, replace
from io import BytesIO
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from bilge_toolkit import benchmark, cli, hardware, model_manager
from bilge_toolkit.backends import ollama
from bilge_toolkit.model_manager import Installed


@pytest.mark.parametrize(("release", "build", "machine", "supported"), [
    ("10", "10.0.19045", "AMD64", True),
    ("11", "10.0.26100", "x86_64", True),
    ("10", "10.0.19045", "ARM64", False),
    ("8.1", "6.3.9600", "AMD64", False),
])
def test_windows_target(monkeypatch, tmp_path, release, build, machine, supported):
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
    monkeypatch.setattr(hardware, "platform", SimpleNamespace(
        system=lambda: "Windows", release=lambda: release, version=lambda: build,
        machine=lambda: machine, processor=lambda: "", python_version=lambda: "3.12.8",
    ))
    monkeypatch.setattr(hardware, "nvidia_gpus", lambda: ())
    output = '{"cpu":"İşlemci","gpu":["Görüntü bağdaştırıcısı"]}'.encode("utf-8-sig")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output))
    detected = hardware.detect(tmp_path)
    assert detected.version == f"{release} ({build})"
    assert detected.target_supported is supported
    assert replace(detected, architecture=machine, version=release).target_supported is supported
    assert detected.cpu == "İşlemci" and detected.gpus[0].name == "Görüntü bağdaştırıcısı"


def test_turkish_prompt_and_windows_paths_without_path(monkeypatch, tmp_path):
    home = tmp_path / "Çağrı Şimşek"
    binary = home / "AppData/Local/Programs/Ollama/ollama.exe"
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData/Local"))
    monkeypatch.setattr(hardware.shutil, "which", lambda _: None)
    apps = hardware.application_paths("Windows")
    assert apps["Ollama"] == str(binary)

    model = home / "OneDrive - Öğrenim [1]" / "Türkçe ağırlık.gguf"
    record = Installed("test", "9b-base", "ollama", str(model), 512, 10, "a" * 64, None, "Q4_K_M", "yerel")
    monkeypatch.setattr(model_manager, "data_dir", lambda: home)
    model_manager.write_json(home / "models/kurulum.json", asdict(record))
    assert model_manager.choose_installed("test").path == str(model)
    monkeypatch.setattr(cli, "detect", lambda: SimpleNamespace(apps=apps))
    monkeypatch.setattr(ollama, "ensure_server", lambda _: None)
    prompt = "İzmir’den Çeşme’ye doğru"

    def request(route, payload, timeout):
        assert payload["prompt"] == prompt
        return BytesIO('{"response":" yola çıktı.","done":true}\n'.encode("utf-8"))

    monkeypatch.setattr(ollama, "request", request)
    result = CliRunner().invoke(cli.app, ["run", prompt])
    assert result.exit_code == 0 and "yola çıktı." in result.output


def test_turkish_report_files(tmp_path):
    report = {
        "tarih_utc": "2026-01-01T10:00:00+00:00", "model": "Ölçüm", "arka_uç": "ollama",
        "donanım": {"işlemci": "Çift çekirdek"}, "ölçümler": [{"girdi": "Yağmur yağdı."}],
    }
    directory = tmp_path / "OneDrive - Çağrı" / "Türkçe sonuçlar"
    path, csv_path = benchmark.export(report, directory)
    assert benchmark.read_report(path, directory) == report
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["girdi"] == "Yağmur yağdı."
    assert json.loads(row["donanım"]) == report["donanım"]
