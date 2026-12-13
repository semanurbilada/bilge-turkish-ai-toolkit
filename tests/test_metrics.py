"""Ölçümleri model indirmeden ve sunucu başlatmadan doğrular."""

import csv
import json
import os
import sys
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest

from bilge_toolkit import benchmark
from bilge_toolkit.backends import ollama, transformers
from bilge_toolkit.common import GIB, ToolkitError
from bilge_toolkit.hardware import Hardware
from bilge_toolkit.model_manager import Installed


@pytest.fixture
def record(tmp_path, monkeypatch):
    hardware = Hardware(
        "Windows", "10 (10.0.19045)", "x86_64", "Deneme", 6, 12, 16 * GIB, 8 * GIB,
        (), None, False, None, 100 * GIB, "3.12 (Özel klasör)", {"Ollama": "ollama"},
    )
    monkeypatch.setattr(benchmark, "detect", lambda: hardware)
    monkeypatch.setattr(ollama, "ensure_server", lambda binary: None)
    monkeypatch.setattr(ollama, "version", lambda: "deneme")
    monkeypatch.setattr(ollama, "unload", lambda name: None)
    monkeypatch.setattr(ollama, "read", lambda route: {
        "models": [{"name": "deneme:latest", "size": 20, "size_vram": 15}],
    })
    return Installed("deneme", "9b-base", "ollama", str(tmp_path), 512, 10, "a" * 64, None, "Q4_K_M", "yerel")


def test_warmup_and_token_statistics(record, monkeypatch):
    calls = []

    def request(route, payload, timeout):
        calls.append(payload)
        return BytesIO(json.dumps({
            "done": True, "response": "İzmir", "prompt_eval_count": 7, "eval_count": len(calls),
            "eval_duration": 1_000_000_000, "load_duration": 2_000_000_000, "prompt_eval_cached_count": 3,
        }).encode())

    monkeypatch.setattr(ollama, "request", request)
    report = benchmark.run(record, 2, trust_model_code=False, warmup=1)
    assert len(calls) == 6 and report["tamamlanan_ısınma"] == 1
    assert report["cihaz"] == "CPU + GPU" and report["gpu_oranı"] == 0.75
    assert report["seed"] == calls[0]["options"]["seed"] and report["ilk_yükleme_s"] == 2
    assert report["üretim_ayarları"] == {**calls[0]["options"], "raw": calls[0]["raw"]}
    assert report["ölçümler"][0]["önbellekteki_token"] == 3
    assert all(row["aşama"] == "sıcak" and row["girdi_token"] == 7 for row in report["ölçümler"])
    assert [row["çıktı_token"] for row in report["ölçümler"]] == [3, 4, 5, 6]
    assert report["istatistikler"]["sıcak/kısa"]["token_saniye"] == {
        "adet": 2, "medyan": 4, "ortalama": 4, "standart_sapma": 1,
    }


def test_ollama_embedding_excludes_load_time(record, monkeypatch):
    record = replace(record, model="embedding-1b", source="topluluk GGUF")
    vector = [1] + [0] * 2047
    calls = []

    def request(route, payload, timeout):
        assert route == "/api/embed" and len(payload["input"]) == 3
        calls.append(payload)
        return BytesIO(json.dumps({
            "embeddings": [vector, vector, vector[::-1]], "prompt_eval_count": 21,
            "total_duration": 2_500_000_000, "load_duration": 2_000_000_000 if len(calls) == 1 else None,
        }).encode())

    monkeypatch.setattr(ollama, "request", request)
    report = benchmark.run(record, 2, trust_model_code=False)
    assert report["durum"] == "başarılı" and report["kaynak"] == record.source
    assert report["üretim_ayarları"] is report["seed"] is None
    assert report["embedding_ayarları"] == {**calls[0]["options"], "truncate": False}
    assert report["parti_boyutu"] == 3 and report["cihaz"] == "CPU + GPU"
    cold, warm = report["ölçümler"]
    assert cold["model_yükleme_s"] == 2 and cold["toplam_çalıştırma_s"] == 2.5
    assert cold["embedding_s"] == 0.5 and cold["metin_saniye"] == 6 and cold["girdi_token"] == 21
    assert cold["embedding_boyutu"] == 2048 and cold["istemci_toplam_s"] >= 0
    assert cold["kosinüs_benzer_metin"] == 1 and cold["kosinüs_farklı_metin"] == 0
    assert warm["embedding_s"] is warm["metin_saniye"] is None


def test_resource_failure_keeps_previous_results(record, monkeypatch, tmp_path):
    responses = iter([b'{"response":"Ankara","done":true,"eval_count":3}', b'{"error":"out of memory"}'])
    monkeypatch.setattr(ollama, "request", lambda *args, **kwargs: BytesIO(next(responses)))
    report = benchmark.run(record, 2, trust_model_code=False)
    assert report["durum"] == "kaynak yetersiz" and report["hata"]
    assert list(report["istatistikler"]) == ["soğuk/kısa"]
    output, csv_file = benchmark.export(report, tmp_path / "Ölçüm çıktıları")
    assert "Özel klasör" not in output.read_text(encoding="utf-8")
    with csv_file.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["durum"] for row in rows] == ["başarılı", "kaynak yetersiz", "atlandı", "atlandı"]
    assert rows[0]["çıktı_token"] == "3" and rows[1]["çıktı_token"] == ""


def test_wddm_vram_unknown(monkeypatch):
    monitor = benchmark.MemoryMonitor("embedding", cuda=True)
    monkeypatch.setattr(benchmark, "command_output", lambda *a, **kw: f"{os.getpid()}, [N/A]")
    monitor.update()
    assert monitor.max_vram is None


def test_cuda_requires_pytorch_support(tmp_path, monkeypatch):
    record = Installed("test", "embedding-1b", "embedding", str(tmp_path), 512, 10, "a" * 64, None, "BF16", "yerel")
    monkeypatch.setattr(transformers, "require_backend", lambda name: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(ToolkitError, match="trust-model-code"):
        transformers.load(record, trust_code=False, device="cuda")
    with pytest.raises(ToolkitError, match="torch.cuda.is_available"):
        transformers.load(record, trust_code=True, device="cuda")
