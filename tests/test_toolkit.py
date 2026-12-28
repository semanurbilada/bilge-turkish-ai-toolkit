"""Donanım kararlarını ve yerel kurulum akışını taklit ederek sınar."""

import csv
import hashlib
import json
import struct
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from bilge_toolkit import benchmark, cli, hardware, installer, model_manager
from bilge_toolkit.backends import ollama
from bilge_toolkit.catalog import get_model
from bilge_toolkit.common import GIB, ToolkitError
from bilge_toolkit.hardware import GPU, Hardware
from bilge_toolkit.model_manager import Installed
from bilge_toolkit.recommendation import evaluate, recommendations


@pytest.fixture
def office():
    return Hardware(
        "Windows", "11 (10.0.26100)", "x86_64", "Deneme işlemcisi",
        4, 8, 16 * GIB, 11 * GIB, (), None, None, None, 100 * GIB, "3.12",
        {"Ollama": None, "Chatbox AI": None, "LM Studio": None, "lms": None},
    )


def gguf_file(path: Path, architecture: str = "qwen3") -> Path:
    def string(value: str) -> bytes:
        encoded = value.encode()
        return struct.pack("<Q", len(encoded)) + encoded

    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    header += string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    header += string("general.file_type") + struct.pack("<II", 4, 15)
    path.write_bytes(header + bytes(64))
    return path


def test_recommendations_use_available_ram_and_model_type(office):
    choices = recommendations(office, "embedding", 1024)
    assert choices[0].model.key == "embedding-1b"
    assert choices[0].fits
    chat = recommendations(office, "sohbet", 1024)
    assert [item.model.key for item in chat] == ["gemma3-27b-it"]
    assert not chat[0].fits
    constrained = replace(office, ram_total=8 * GIB, ram_available=5 * GIB)
    assert not evaluate(get_model("embedding-1b"), constrained, "embedding", 2048).fits
    assert evaluate(get_model("embedding-1b"), constrained, "embedding", 2048, download_only=True).fits


def test_different_contexts_and_vram_affect_decision(office):
    model = get_model("9b-base")
    assert not evaluate(model, office, "metin", 2048).fits
    workstation = replace(office, gpus=(GPU("NVIDIA", 32 * GIB, 28 * GIB),))
    recommended = evaluate(model, workstation, "metin", 2048)
    assert recommended.fits and recommended.device == "cuda"
    compact = evaluate(model, office, "metin", 512, gguf=True, file_size=5 * GIB)
    long = evaluate(model, office, "metin", 8192, gguf=True, file_size=5 * GIB)
    assert compact.fits and compact.memory < long.memory and compact.download == 0
    assert not evaluate(model, replace(office, disk_available=GIB), "metin", 512, gguf=True,
                        file_size=5 * GIB).fits


def test_unsupported_platform_discovery_is_explicit(office, monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hardware.platform, "mac_ver", lambda: ("14.5", (), ""))
    monkeypatch.setattr(hardware, "command_output", lambda *args: "1" if args[-1] == "hw.optional.arm64" else "")
    monkeypatch.setattr(hardware, "application_paths", lambda _: office.apps)
    detected = hardware.detect()
    assert detected.architecture == "arm64"
    assert detected.metal and detected.unified_memory == detected.ram_total
    assert detected.target_supported and not detected.gpus


def test_local_sha256_and_architecture(tmp_path):
    path = gguf_file(tmp_path / "model.gguf")
    model = get_model("9b-base")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    artifact = model_manager.local_gguf(path, model, expected, True)
    assert artifact.sha256 == expected
    assert artifact.quantization == "Q4_K_M"
    assert artifact.source == "kurumsal GGUF"
    with pytest.raises(ToolkitError, match="SHA-256"):
        model_manager.local_gguf(path, model, "a" * 64, False)
    with pytest.raises(ToolkitError, match="mimarisi"):
        model_manager.inspect_gguf(path, get_model("gemma3-27b-translate"))
    path.write_bytes(b"GGUF")
    with pytest.raises(ToolkitError, match="başlığı geçersiz"):
        model_manager.inspect_gguf(path, model)


def test_dry_run_does_not_install(tmp_path, monkeypatch, office):
    path = gguf_file(tmp_path / "model.gguf")
    monkeypatch.setattr(cli, "detect", lambda: office)
    monkeypatch.setattr(installer, "ollama_disk", lambda: 10 * GIB)
    monkeypatch.setattr(cli, "install", lambda *args, **kwargs: pytest.fail("Kurulum başladı"))
    result = CliRunner().invoke(cli.app, ["setup", "--local", "--file", str(path),
                                         "--model", "9b-base", "--dry-run", "--ui", "chatbox"])
    assert result.exit_code == 0 and "GGUF içe aktarılacak" in result.output
    assert "127.0.0.1:11434" in result.output


def test_setup_recovers_from_unavailable_chat_on_mac(
    monkeypatch, office, tmp_path
):
    mac = replace(
        office,
        system="Darwin",
        architecture="arm64",
        version="14.5",
        ram_available=round(5.17 * GIB),
        disk_available=round(2.51 * GIB),
    )
    monkeypatch.setattr(cli, "detect", lambda: mac)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True)), )
    monkeypatch.setattr(cli,"install", lambda *args, **kwargs: pytest.fail("Kurulum başladı"), )
    monkeypatch.setattr(installer, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(installer, "ollama_volume", lambda: tmp_path)
    monkeypatch.setattr(installer, "ollama_disk", lambda: mac.disk_available)
    runner = CliRunner()

    skipped = runner.invoke(cli.app, ["setup"], input="sohbet\nh\n")
    assert skipped.exit_code == 0
    assert "model kaydı bulunmayan amaçlar sohbet" in skipped.output
    assert "“sohbet” için erişilebilir bir Bilge modeli doğrulanmadı" in skipped.output
    assert "model kurulumu yapılmadı" in skipped.output
    assert "Boş disk" not in skipped.output
    assert "Bilge-9B-base" not in skipped.output

    retry = runner.invoke(cli.app, ["setup"], input="sohbet\ne\nembedding\nh\n")
    assert retry.exit_code == 0
    assert "Boş disk 2.51 GiB" in retry.output
    assert "Kullanılabilir RAM 5.17 GiB" in retry.output


def test_explicit_chat_setup_reports_unavailable_model_and_fails(monkeypatch, office):
    monkeypatch.setattr(cli, "detect", lambda: office)
    runner = CliRunner()
    request = ["setup", "--purpose", "sohbet"]
    result = runner.invoke(cli.app, request)
    preview = runner.invoke(cli.app, [*request, "--dry-run"])
    assert result.exit_code == 1
    assert preview.exit_code == 0
    for output in (result.output, preview.output):
        assert "Bilge-gemma3-27B-it" in output
        assert "Bilge-embedding-1B" not in output


def test_local_setup_requires_consent_and_no_hugging_face(tmp_path, monkeypatch, office):
    file = gguf_file(tmp_path / "model.gguf")
    options = installer.Setup("9b-base", "metin", 512, file, True, None, False, False, False, None, False)
    monkeypatch.setattr(installer, "ollama_disk", lambda: 10 * GIB)
    monkeypatch.setattr(installer, "data_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(model_manager, "data_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(installer, "download", lambda *args, **kwargs: pytest.fail("İndirme başladı"))
    monkeypatch.setattr(installer, "ensure_app", lambda *args, **kwargs: "ollama")
    monkeypatch.setattr(ollama, "ensure_server", lambda *args: None)
    monkeypatch.setattr(ollama, "import_gguf", lambda *args: None)
    smoke = []
    monkeypatch.setattr(installer, "smoke_test", lambda record, **kwargs: smoke.append(record.name))
    plan, _ = installer.setup_plan(options, office)
    with pytest.raises(ToolkitError, match="modelin kendi koşullarını"):
        installer.install(options, plan, office, interactive=False, confirm=lambda _: False, notify=lambda _: None)
    approved = replace(options, license_accepted=True)
    record, path = installer.install(approved, plan, office, interactive=False,
                                     confirm=lambda _: False, notify=lambda _: None)
    assert path == file.resolve() and smoke == [record.name]
    assert model_manager.choose_installed("9b-base") == record


def test_hub_download_is_pinned_and_checked(tmp_path, monkeypatch):
    import huggingface_hub

    model = get_model("embedding-1b")
    revision = "a" * 40
    root = tmp_path / "cache"
    snapshot = root / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    weights = snapshot / "model.safetensors"
    weights.write_bytes(b"test")
    lfs = SimpleNamespace(sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    siblings = [
        SimpleNamespace(rfilename="model.safetensors", size=4, lfs=lfs),
        SimpleNamespace(rfilename="config.json", size=2, lfs=None),
        SimpleNamespace(rfilename="unsafe.bin", size=8, lfs=None),
    ]
    info = SimpleNamespace(id=model.repo, sha=revision, siblings=siblings)
    monkeypatch.setattr(model_manager, "cache_dir", lambda: root)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs:
                        SimpleNamespace(model_info=lambda *args, **kw: info))
    calls = []

    def hub_download(*args, **kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub_download)
    artifact = model_manager.download(model, False, lambda size: None, lambda message: None)
    assert artifact.revision == revision and artifact.size == 4
    assert calls[0]["revision"] == revision and calls[0]["token"] is False
    assert "unsafe.bin" not in calls[0]["allow_patterns"]
    weights.write_bytes(b"bad!")
    with pytest.raises(ToolkitError, match="SHA-256"):
        model_manager.download(model, False, lambda size: None, lambda message: None)


def test_ollama_stream(tmp_path, monkeypatch):
    from io import BytesIO

    events = [
        {"response": "Ankara"},
        {"response": ".", "done": True, "total_duration": 2_000_000_000, "load_duration": 10_000_000,
         "eval_count": 8, "eval_duration": 1_000_000_000, "prompt_eval_duration": 40_000_000},
    ]
    responses = "\n".join(map(json.dumps, events)).encode()

    def request(route, payload, timeout):
        assert route == "/api/generate" and payload["options"]["num_ctx"] == 512
        return BytesIO(responses)

    monkeypatch.setattr(ollama, "request", request)
    record = Installed("test", "9b-base", "ollama", str(tmp_path), 512, 10, "a" * 64, None, "Q4_K_M", "test")
    observed = ollama.generate(record, "Türkiye’nin başkenti", 10)
    assert observed["text"] == "Ankara." and observed["ttft_s"] >= 0
    assert observed["tokens_s"] == 8 and observed["prompt_s"] == 0.04


def test_benchmark_export(tmp_path, office, monkeypatch):
    configured = replace(office, apps={**office.apps, "Ollama": "ollama"})
    monkeypatch.setattr(benchmark, "detect", lambda: configured)
    monkeypatch.setattr(ollama, "ensure_server", lambda *args: None)
    monkeypatch.setattr(ollama, "version", lambda: "test")
    monkeypatch.setattr(ollama, "unload", lambda *args: None)
    monkeypatch.setattr(ollama, "generate", lambda *args, **kwargs: {"text": "Deneme", "tokens_s": 5.0})
    monkeypatch.setattr(ollama, "allocated_vram", lambda *args, **kwargs: None)
    monkeypatch.setattr(ollama, "placement", lambda name: {"cihaz": None, "gpu_oranı": None})
    record = Installed("test", "9b-base", "ollama", str(tmp_path), 512, 10, "a" * 64, None, "Q4_K_M", "test")
    result = benchmark.run(record, 2, trust_model_code=False)
    json_file, csv_file = benchmark.export(result, tmp_path)
    assert datetime.fromisoformat(result["tarih_utc"]).tzinfo
    assert result["örneklenen_en_yüksek_vram_bayt"] is None
    assert benchmark.read_report(None, tmp_path) == result
    assert json_file.is_file()
    with csv_file.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 and rows[0]["token_saniye"] == "5.0"
    assert rows[0]["ilk_token_s"] == ""


def test_cosine():
    assert benchmark.cosine([1.0, 0.0], [1.0, 0.0]) == 1
    assert benchmark.cosine([1.0, 0.0], [0.0, 1.0]) == 0
    assert benchmark.cosine([0.0, 0.0], [0.0, 1.0]) is None


def test_ollama_memory_includes_inference_subprocess(monkeypatch):
    class Process:
        def __init__(self, pid, name, memory, children=()):
            self.pid = pid
            self.info = {"name": name}
            self.memory = memory
            self.subprocesses = children

        def children(self, *, recursive):
            assert recursive
            return self.subprocesses

        def memory_info(self):
            return SimpleNamespace(rss=self.memory)

    worker = Process(2, "llama-server", 512)
    root = Process(1, "ollama", 64, [worker])
    monkeypatch.setattr(benchmark.psutil, "process_iter", lambda *args, **kwargs: [root, worker])
    monitor = benchmark.MemoryMonitor("ollama", cuda=False)
    monitor.update()
    assert monitor.max_ram == 576


def test_turkish_cli_help():
    result = CliRunner().invoke(cli.app, ["setup", "--help"])
    assert result.exit_code == 0
    assert "Kullanım:" in result.output and "Yardımı gösterir." in result.output
