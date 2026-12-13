"""Ağ veya model indirmesi olmadan topluluk GGUF akışının sınırlarını denetler."""

import hashlib
import json
import struct
from dataclasses import replace
from io import BytesIO

import huggingface_hub
import pytest
from typer.testing import CliRunner

from bilge_toolkit import cli, installer, model_manager, recommendation
from bilge_toolkit.backends import ollama
from bilge_toolkit.catalog import get_model
from bilge_toolkit.common import GIB, ToolkitError
from bilge_toolkit.hardware import GPU, Hardware
from bilge_toolkit.recommendation import evaluate, recommendations


@pytest.fixture
def desktop():
    return Hardware(
        "Windows", "10 (10.0.19045)", "AMD64", "Ryzen 5 5600", 6, 12, 16 * GIB, round(7.58 * GIB),
        (GPU("NVIDIA GeForce RTX 3060", 12 * GIB, 11 * GIB),), None, True, None, 122 * GIB, "3.12",
        {"Ollama": "ollama", "Chatbox AI": None, "LM Studio": None, "lms": None},
    )


def test_automatic_and_explicit_sources(desktop, monkeypatch):
    monkeypatch.setattr(installer, "ollama_disk", lambda: 100 * GIB)
    options = installer.Setup(None, "metin", 2048, None, False, None, False, False, False, None, True)
    plan, _ = installer.setup_plan(options, desktop)
    assert plan.device == "cuda" and plan.quantization == "Q4_K_M" and plan.community
    assert plan.disk == 2 * plan.download + GIB and plan.vram < 11 * GIB
    assert plan.kv_cache == 2048 * 144 * 1024
    official, alternatives = installer.setup_plan(replace(options, key="9b-base"), desktop)
    assert official is None and alternatives[0].backend == "transformers"
    assert alternatives[0].memory > 37 * GIB
    for quant in ["q3_k_s", "Q3_K_M", "Q5_K_M", "Q6_K", "Q8_0"]:
        chosen, _ = installer.setup_plan(replace(options, quantization=quant), desktop)
        assert chosen.quantization == quant.upper()
    with pytest.raises(ToolkitError, match="quantization"):
        installer.setup_plan(replace(options, revision="a" * 40, quantization="Q4_K_M"), desktop)
    gated, _ = installer.setup_plan(replace(options, key="embedding-1b", purpose="embedding"), desktop)
    assert gated.backend == "embedding" and not gated.community
    automatic, _ = installer.setup_plan(replace(options, purpose="embedding"), desktop)
    assert automatic.backend == "ollama" and automatic.community


def test_budget_for_cpu_metal_and_partial_offload(desktop):
    cpu = replace(desktop, gpus=(), ram_total=8 * GIB, ram_available=round(5.3 * GIB))
    assert recommendations(cpu, "metin", 2048)[0].quantization == "Q3_K_S"
    assert not any(d.fits for d in recommendations(replace(cpu, ram_available=4 * GIB), "metin", 2048))
    mac = replace(desktop, system="Darwin", architecture="arm64", version="14.6", gpus=(),
                  unified_memory=16 * GIB, metal=True, cuda=False)
    plan = recommendations(mac, "metin", 2048)[0]
    assert plan.device == "metal" and not plan.vram and plan.memory > plan.download
    assert not any(d.fits for d in recommendations(replace(mac, disk_available=2 * GIB), "metin", 512))
    mixed = replace(cpu, gpus=(GPU("NVIDIA", 6 * GIB, 4 * GIB),), cuda=True)
    split = recommendations(mixed, "metin", 2048)[0]
    assert split.device == "cpu+gpu" and split.memory < plan.memory and split.vram <= 4 * GIB
    model = get_model("9b-base")
    assert not evaluate(model, desktop, "metin", 2048, community=model.community[0],
                        separate_disk=True, available_disk=GIB).fits
    preview = evaluate(model, cpu, "metin", 2048, community=model.community[0], download_only=True)
    assert preview.fits and preview.disk == preview.download + GIB


def test_gguf_integrity_without_personal_token(tmp_path, monkeypatch):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    entry = get_model("9b-base").community[0]
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 3)
    for key, val in [("general.architecture", "qwen3"), ("tokenizer.ggml.pre", "llama-bpe")]:
        header += string(key) + struct.pack("<I", 8) + string(val)
    header += string("general.file_type") + struct.pack("<II", 4, 15) + bytes(64)
    entry = replace(entry, size=len(header), sha256=hashlib.sha256(header).hexdigest())
    model = replace(get_model("9b-base"), community=(entry,))
    monkeypatch.setenv("HF_TOKEN", "kişisel-deneme")
    monkeypatch.setattr(model_manager, "cache_dir", lambda: tmp_path)
    path = tmp_path / entry.revision / entry.filename
    path.parent.mkdir()
    path.write_bytes(header)
    calls = []

    def fetch(repo, filename, **options):
        calls.append((repo, filename, options))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    result = model_manager.download_gguf(model, entry, lambda _: None)
    assert result.sha256 == entry.sha256 and result.quantization == "Q4_K_M"
    assert calls == [(entry.repo, entry.filename, dict(revision=entry.revision, local_dir=path.parent,
                                                       token=False, endpoint="https://huggingface.co"))]
    for content, message in [(header[:-1], "boyut"), (header[:-1] + b"1", "SHA-256"),
                             (header.replace(b"llama-bpe", b"x" * 9), "kodlayıcısı")]:
        path.write_bytes(content)
        with pytest.raises(ToolkitError, match=message):
            model_manager.download_gguf(model, entry, lambda _: None)
    with pytest.raises(ToolkitError, match="kaydı"):
        model_manager.download_gguf(model, replace(entry, repo="başka/depo"), lambda _: None)
    assert len(calls) == 4


def test_smoke_failure_prevents_registration_and_download_only_skips_ollama(desktop, tmp_path, monkeypatch):
    options = installer.Setup(None, "metin", 512, None, False, None, True, False, False, None, True)
    plan = recommendations(desktop, "metin", 512)[0]
    entry = plan.community
    path = tmp_path / entry.filename
    artifact = model_manager.Artifact(path, entry.size, entry.sha256, entry.revision, entry.quantization, entry.repo)
    monkeypatch.setattr(installer, "download_gguf", lambda *args, **kwargs: artifact)
    monkeypatch.setattr(installer, "gated_token", lambda *a, **k: pytest.fail("Token istendi"))
    monkeypatch.setattr(installer, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(installer, "ollama_disk", lambda: 100 * GIB)
    monkeypatch.setattr(installer, "ensure_app", lambda *a, **kw: pytest.fail("Ollama istendi"))
    kwargs = dict(interactive=False, confirm=lambda _: False, notify=lambda _: None)
    assert installer.install(replace(options, download_only=True), plan, desktop, **kwargs) == (None, path)
    monkeypatch.setattr(installer, "ensure_app", lambda *a, **kw: "ollama")
    monkeypatch.setattr(ollama, "ensure_server", lambda *a: None)
    monkeypatch.setattr(ollama, "import_gguf", lambda *a: None)
    monkeypatch.setattr(ollama, "generate", lambda *a, **kw: {"text": ""})
    with pytest.raises(ToolkitError, match="metin üretmedi"):
        installer.install(options, plan, desktop, **kwargs)
    assert not (tmp_path / "models").exists()


def test_import_must_match_digest_and_quantization_selects_record(tmp_path, monkeypatch):
    monkeypatch.setattr(model_manager, "data_dir", lambda: tmp_path)
    for entry in get_model("9b-base").community[:2]:
        record = model_manager.Installed(entry.quantization, "9b-base", "ollama", "dosya", 512, entry.size,
                                         entry.sha256, entry.revision, entry.quantization, entry.repo)
        model_manager.write_json(tmp_path / "models" / (record.name + ".json"), vars(record))
    with pytest.raises(ToolkitError, match="kurulum adı"):
        model_manager.choose_installed("9b-base")
    record = model_manager.choose_installed("9b-base", "q4_k_m")
    assert record.quantization == "Q4_K_M"
    monkeypatch.setattr(ollama, "read", lambda route: {"models": [{"name": record.name + ":latest"}]})
    modelfile = {"modelfile": 'FROM "C:/Kullanıcı/Çağrı/sha256-' + record.sha256 + '"'}
    monkeypatch.setattr(ollama, "request", lambda *a, **kw: BytesIO(json.dumps(modelfile).encode()))
    ollama.import_gguf("ollama", record)
    with pytest.raises(ToolkitError, match="SHA-256"):
        ollama.import_gguf("ollama", replace(record, sha256="0" * 64))


def test_anonymous_cli_preview_does_not_download(desktop, monkeypatch):
    monkeypatch.setattr(cli, "detect", lambda: desktop)
    monkeypatch.setattr(installer, "ollama_disk", lambda: 100 * GIB)
    monkeypatch.setattr(cli, "install", lambda *a, **kw: pytest.fail("Kurulum başladı"))
    for purpose, provider in [("metin", "AKYWorks"), ("embedding", "risorc")]:
        result = CliRunner().invoke(cli.app, ["setup", "--auto", "--purpose", purpose, "--dry-run"])
        assert result.exit_code == 0 and provider in result.output and "Hesapsız" in result.output


def test_cached_gguf_no_network_and_still_checks_header(desktop, tmp_path, monkeypatch):
    model = get_model("embedding-1b")
    entry = replace(model.community[0], size=1024)
    model = replace(model, community=(entry,))
    monkeypatch.setattr(recommendation, "models", lambda: (model,))
    directory = tmp_path / entry.revision
    directory.mkdir()
    with (directory / entry.filename).open("wb") as file:
        file.truncate(entry.size)
    limited = replace(desktop, disk_available=GIB + entry.size)
    assert not recommendations(limited, "embedding", 512)[0].fits
    plan = recommendations(limited, "embedding", 512, cache=tmp_path)[0]
    assert plan.fits and plan.download == 0 and plan.disk == entry.size + GIB
    monkeypatch.setattr(model_manager, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("Ağ çağrısı"))
    with pytest.raises(ToolkitError, match="başlığı geçersiz"):
        model_manager.download_gguf(model, entry, lambda _: None, cached=True)


def test_cli_commands_use_project_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(cli.sys, "platform", "win32")
    assert cli.command_path() == r".\.venv\Scripts\python.exe -X utf8 -m bilge_toolkit.cli"
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    assert cli.command_path() == ".venv/bin/bilge"
