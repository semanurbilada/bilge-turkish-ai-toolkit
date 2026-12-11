"""Sabit Türkçe girdilerle yerel performansı ölçer ve raporları üretir."""

import csv
import json
import time
from datetime import datetime, timezone
from importlib.resources import files
from math import sqrt
from pathlib import Path
from threading import Event, Thread

import psutil

from .backends import ollama
from .backends import transformers as python_backend
from .catalog import get_model
from .common import ToolkitError, data_dir
from .hardware import Hardware, command_output, detect
from .model_manager import Installed, snapshot_artifact, write_json

METRICS = {
    "load_s": "model_yükleme_s",
    "ttft_s": "ilk_token_s",
    "tokens_s": "token_saniye",
    "prompt_s": "girdi_işleme_s",
    "input_prepare_s": "girdi_hazırlama_s",
    "inference_s": "toplam_çalıştırma_s",
    "wall_s": "istemci_toplam_s",
}


class MemoryMonitor:
    """İlgili süreçlerin yerleşik belleğini düzenli aralıklarla örnekler."""

    def __init__(self, backend: str, *, cuda: bool):
        self.backend = backend
        self.cuda = cuda
        self.max_ram: int | None = None
        self.max_vram: int | None = None
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)

    def update(self) -> None:
        if self.backend == "ollama":
            roots = [item for item in psutil.process_iter(["name"], ad_value="")
                     if (item.info["name"] or "").lower() in {"ollama", "ollama.exe", "ollama_llama_server"}]
            processes_by_pid = {item.pid: item for item in roots}
            for root in roots:
                try:
                    processes_by_pid.update((child.pid, child) for child in root.children(recursive=True))
                except (psutil.Error, OSError):
                    continue
            processes = processes_by_pid.values()
        else:
            processes = [psutil.Process()]
        pids = {item.pid for item in processes}
        measurements = []
        for process in processes:
            try:
                measurements.append(process.memory_info().rss)
            except (psutil.Error, OSError):
                pass
        if measurements:
            self.max_ram = max(self.max_ram or 0, sum(measurements))
        if self.cuda and pids:
            output = command_output("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                    "--format=csv,noheader,nounits", timeout=2)
            vram = []
            for line in output.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 2 and parts[0].isdecimal() and int(parts[0]) in pids and parts[1].isdecimal():
                    vram.append(int(parts[1]) * 1024**2)
            if vram:
                self.max_vram = max(self.max_vram or 0, sum(vram))

    def sample(self) -> None:
        while not self.stop.is_set():
            self.update()
            self.stop.wait(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def cosine(first, second) -> float | None:
    numerator = sum(float(a) * float(b) for a, b in zip(first, second))
    lengths = sqrt(sum(float(a)**2 for a in first) * sum(float(b)**2 for b in second))
    return numerator / lengths if lengths else None


def hardware_info(hardware: Hardware) -> dict:
    return {
        "işletim_sistemi": hardware.system, "sürüm": hardware.version,
        "işlemci": hardware.cpu, "mimari": hardware.architecture,
        "fiziksel_çekirdek": hardware.physical_cores, "mantıksal_çekirdek": hardware.logical_cores,
        "toplam_ram_bayt": hardware.ram_total, "başlangıç_boş_ram_bayt": hardware.ram_available,
        "birleşik_bellek_bayt": hardware.unified_memory,
        "gpu": [{"ad": item.name, "toplam_vram_bayt": item.total,
                 "başlangıç_boş_vram_bayt": item.available} for item in hardware.gpus],
        "cuda": hardware.cuda, "metal": hardware.metal,
    }


def run(record: Installed, repetitions: int, *, trust_model_code: bool) -> dict:
    config = json.loads(files("bilge_toolkit").joinpath("benchmark.json").read_text(encoding="utf-8"))
    hardware = detect()
    model = get_model(record.model)
    embedding = record.backend == "embedding"
    if embedding and trust_model_code:
        snapshot_artifact(Path(record.path), expected=record.sha256)
    group = {"embedding": "embedding", "çeviri": "çeviri", "komut": "sohbet"}.get(model.kind, "metin")
    inputs = config[group]
    tokens = min(config["çıktı_token_sınırı"], record.context // 4)
    observations = []
    monitor = MemoryMonitor(record.backend, cuda=bool(hardware.cuda))
    if record.backend == "ollama":
        binary = hardware.apps["Ollama"]
        if not binary:
            raise ToolkitError("Ölçüm için Ollama uygulaması gerekli.")
        ollama.ensure_server(binary)
        backend_version = ollama.version()
        loaded = None
        load_s = None
        ollama.unload(record.name)
    else:
        started = time.perf_counter()
        with monitor:
            loaded = python_backend.load(record, trust_code=trust_model_code)
        load_s = time.perf_counter() - started
        backend_version = python_backend.backend_version(record.backend)
        load_monitor = monitor
        monitor = MemoryMonitor(record.backend, cuda=bool(hardware.cuda))
        monitor.max_ram, monitor.max_vram = load_monitor.max_ram, load_monitor.max_vram
    with monitor:
        for index in range(repetitions):
            if embedding:
                values, elapsed = python_backend.embed(loaded, inputs)
                observations.append({
                    "tekrar": index + 1, "model_yükleme_s": load_s if index == 0 else None,
                    "embedding_s": elapsed, "metin_saniye": len(inputs) / elapsed if elapsed else None,
                    "embedding_boyutu": len(values[0]), "kosinüs_benzer_metin": cosine(values[0], values[1]),
                    "kosinüs_farklı_metin": cosine(values[0], values[2]),
                })
                continue
            for number, prompt in enumerate(inputs, 1):
                if record.backend == "ollama":
                    result = ollama.generate(record, python_backend.choose_prompt(record, prompt), tokens,
                                             raw=model.kind == "temel")
                else:
                    result = python_backend.generate(record, loaded, prompt, tokens)
                if not result["text"].strip():
                    raise ToolkitError("Sabit girdilerden biri metin üretmedi. Ölçüm kaydedilmedi.")
                observed = {label: result.get(key) for key, label in METRICS.items()}
                if load_s is not None and index == 0 and number == 1:
                    observed["model_yükleme_s"] = load_s
                observations.append({"tekrar": index + 1, "girdi": number, **observed})
    vram = ollama.allocated_vram(record.name, unified=bool(hardware.unified_memory)) if record.backend == "ollama" else None
    return {
        "tarih_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "test_girdisi_sürümü": config["sürüm"], "test_girdileri": inputs,
        "model": model.name, "kurulum": record.name, "arka_uç": record.backend,
        "arka_uç_sürümü": backend_version, "revizyon": record.revision, "sha256": record.sha256,
        "nicemleme": record.quantization, "model_bayt": record.size, "bağlam": record.context,
        "çıktı_token_sınırı": None if embedding else tokens,
        "örneklenen_en_yüksek_ram_bayt": monitor.max_ram,
        "örneklenen_en_yüksek_vram_bayt": monitor.max_vram, "ollama_ayrılan_vram_bayt": vram,
        "donanım": hardware_info(hardware), "ölçümler": observations,
    }


def results_directory() -> Path:
    return data_dir() / "results"


def export(report: dict, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    date = datetime.fromisoformat(report["tarih_utc"])
    stem = "ölçüm-" + date.strftime("%Y%m%d-%H%M%S-%f")
    json_path, csv_path = directory / (stem + ".json"), directory / (stem + ".csv")
    metadata = {key: value for key, value in report.items() if key != "ölçümler"}
    metadata["donanım"] = json.dumps(metadata["donanım"], ensure_ascii=False)
    rows = [{**metadata, **item} for item in report["ölçümler"]]
    with csv_path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(json_path, report)
    return json_path, csv_path


def read_report(path: Path | None, directory: Path) -> dict:
    if path is None:
        path = max(directory.glob("ölçüm-*.json"), default=None)
    if path is None:
        raise ToolkitError("Rapor bulunamadı. Önce bilge benchmark çalıştırın.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = report["ölçümler"]
        if (not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows)
                or not isinstance(report["model"], str) or not isinstance(report["arka_uç"], str)):
            raise ValueError
        return report
    except (OSError, ValueError, KeyError, TypeError):
        raise ToolkitError("Ölçüm raporu okunamadı.") from None
