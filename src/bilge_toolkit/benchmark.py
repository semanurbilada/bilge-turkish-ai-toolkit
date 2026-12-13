"""Sabit Türkçe girdilerle yerel performansı ölçer ve raporları üretir."""

import csv
import json
import time
from datetime import datetime, timezone
from importlib.resources import files
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, median, pstdev
from threading import Event, Thread

import psutil

from . import __version__
from .backends import ollama
from .backends import transformers as python_backend
from .catalog import get_model
from .common import ResourceError, ToolkitError, data_dir
from .hardware import Hardware, command_output, detect
from .model_manager import Installed, snapshot_artifact, write_json

METRICS = {
    "input_tokens": "girdi_token", "cached_tokens": "önbellekteki_token",
    "output_tokens": "çıktı_token", "generation_s": "üretim_s",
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
                if len(parts) == 2 and parts[0].isdecimal() and int(parts[0]) in pids:
                    if not parts[1].isdecimal():
                        # WDDM tek bir süreç için bile bilgi vermiyorsa kısmi toplam yanıltır.
                        return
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
        self.update()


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
        "nvidia_sürücüsü": hardware.cuda, "metal": hardware.metal, "python": hardware.python.split()[0],
    }


def statistics(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        if row["durum"] != "başarılı":
            continue
        group = groups.setdefault(f"{row['aşama']}/{row['profil']}", {})
        for key, value in row.items():
            if key not in {"tekrar", "girdi"} and isinstance(value, (int, float)):
                group.setdefault(key, []).append(value)
    return {
        label: {key: {"adet": len(values), "medyan": median(values), "ortalama": fmean(values),
                      "standart_sapma": pstdev(values)} for key, values in fields.items()}
        for label, fields in groups.items()
    }


def measure_embedding(record: Installed, loaded, inputs: list[str]) -> dict:
    timing = {}
    if record.backend == "ollama":
        result = ollama.embed(record, inputs)
        values = result["vectors"]
        timing = {METRICS[key]: result.get(key) for key in ("load_s", "inference_s", "wall_s", "input_tokens")}
        total, load = result.get("inference_s"), result.get("load_s")
        # /api/embed toplamı yükleme süresini de içerir.
        elapsed = total - load if total is not None and load is not None and total >= load >= 0 else None
    else:
        values, elapsed = python_backend.embed(loaded, inputs)
    if (len(values) != len(inputs) or not len(values[0]) or
            any(len(row) != len(values[0]) or not all(map(isfinite, row)) for row in values)):
        raise ToolkitError("Embedding ölçümünde geçerli vektörler alınamadı.")
    return {
        **timing, "embedding_s": elapsed, "metin_saniye": len(inputs) / elapsed if elapsed else None,
        "embedding_boyutu": len(values[0]), "kosinüs_benzer_metin": cosine(values[0], values[1]),
        "kosinüs_farklı_metin": cosine(values[0], values[2]),
    }


def run(record: Installed, repetitions: int, *, trust_model_code: bool, warmup: int = 0) -> dict:
    config = json.loads(files("bilge_toolkit").joinpath("benchmark.json").read_text(encoding="utf-8"))
    hardware = detect()
    model = get_model(record.model)
    embedding = model.kind == "embedding"
    use_ollama = record.backend == "ollama"
    group = {"embedding": "embedding", "çeviri": "çeviri", "komut": "sohbet"}.get(model.kind, "metin")
    inputs = config[group] if embedding else list(config[group].values())
    profiles = ["üçlü"] if embedding else list(config[group])
    tokens = min(config["çıktı_token_sınırı"], record.context // 4)
    observations = [
        {"tekrar": index + 1, "girdi": number, "profil": profile, "durum": "atlandı",
         "aşama": "soğuk" if not warmup and index == 0 and number == 1 else "sıcak"}
        for index in range(repetitions) for number, profile in enumerate(profiles, 1)
    ]
    monitor = MemoryMonitor(record.backend, cuda=bool(hardware.cuda))
    status, error = "atlandı", None
    backend_version = loaded = load_s = vram = current = None
    placement = {"cihaz": None, "gpu_oranı": None}
    warmed = 0

    def measure(number: int) -> dict:
        if embedding:
            return measure_embedding(record, loaded, inputs)
        prompt = inputs[number - 1]
        if use_ollama:
            result = ollama.generate(record, python_backend.choose_prompt(record, prompt), tokens,
                                     raw=model.kind == "temel")
        else:
            result = python_backend.generate(record, loaded, prompt, tokens)
        if not result["text"].strip():
            raise ToolkitError("Sabit girdilerden biri metin üretmedi.")
        return {label: result.get(key) for key, label in METRICS.items()}

    try:
        if use_ollama:
            binary = hardware.apps["Ollama"]
            if not binary:
                raise ToolkitError("Ölçüm için Ollama uygulaması gerekli.")
            ollama.ensure_server(binary)
            backend_version = ollama.version()
            ollama.unload(record.name)
        elif embedding and trust_model_code:
            snapshot_artifact(Path(record.path), expected=record.sha256)

        with monitor:
            if not use_ollama:
                started = time.perf_counter()
                loaded = python_backend.load(record, trust_code=trust_model_code)
                load_s = time.perf_counter() - started
                placement["cihaz"] = str((loaded if embedding else loaded[0]).device)
                backend_version = python_backend.backend_version(record.backend)
            status = "başarısız"
            for _ in range(warmup):
                for number in range(1, len(profiles) + 1):
                    sample = measure(number)
                    if use_ollama and not warmed and number == 1:
                        load_s = sample["model_yükleme_s"]
                warmed += 1
            for row in observations:
                current = row
                row.update(measure(row["girdi"]))
                if row["aşama"] == "soğuk":
                    if use_ollama:
                        load_s = row["model_yükleme_s"]
                    else:
                        row["model_yükleme_s"] = load_s
                row["durum"] = "başarılı"
        status = "başarılı"
    except (ToolkitError, MemoryError, OSError, RuntimeError, ValueError) as exc:
        error = str(exc) if isinstance(exc, ToolkitError) else "Ölçüm sırasında model veya cihaz hatası oluştu."
        if isinstance(exc, (ResourceError, MemoryError)):
            status = "kaynak yetersiz"
        if current is not None:
            current["durum"] = status

    if use_ollama and current is not None:
        placement = ollama.placement(record.name)
        try:
            vram = ollama.allocated_vram(record.name, unified=bool(hardware.unified_memory))
        except ToolkitError:
            pass
    if use_ollama:
        settings = {"num_ctx": record.context, "use_mmap": True}
        if embedding:
            settings["truncate"] = False
        else:
            settings.update(num_batch=64, num_predict=tokens, temperature=0, seed=42, raw=model.kind == "temel")
    else:
        settings = {"normalize_embeddings": True, "batch_size": len(inputs)} if embedding else {
            "do_sample": False, "max_new_tokens": tokens,
        }
    return {
        "tarih_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "durum": status, "hata": error, "araç_sürümü": __version__,
        "test_girdisi_sürümü": config["sürüm"], "test_girdileri": inputs,
        "model": model.name, "kurulum": record.name, "arka_uç": record.backend,
        "kaynak": record.source, "görev": model.kind,
        "arka_uç_sürümü": backend_version, "revizyon": record.revision, "sha256": record.sha256,
        "nicemleme": record.quantization, "model_bayt": record.size, "bağlam": record.context,
        "tekrar_sayısı": repetitions, "ısınma_turu": warmup, "tamamlanan_ısınma": warmed,
        "ilk_yükleme_s": load_s, "parti_boyutu": len(inputs) if embedding else 1, **placement,
        "çıktı_token_sınırı": None if embedding else tokens, "seed": settings.get("seed"),
        "üretim_ayarları": None if embedding else settings, "embedding_ayarları": settings if embedding else None,
        "örneklenen_en_yüksek_ram_bayt": monitor.max_ram,
        "örneklenen_en_yüksek_vram_bayt": monitor.max_vram, "ollama_ayrılan_vram_bayt": vram,
        "donanım": hardware_info(hardware), "ölçümler": observations, "istatistikler": statistics(observations),
    }


def results_directory() -> Path:
    return data_dir() / "results"


def export(report: dict, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    date = datetime.fromisoformat(report["tarih_utc"])
    stem = "ölçüm-" + date.strftime("%Y%m%d-%H%M%S-%f")
    json_path, csv_path = directory / (stem + ".json"), directory / (stem + ".csv")
    metadata = {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                for key, value in report.items() if key not in {"ölçümler", "istatistikler"}}
    metadata["genel_durum"] = metadata.pop("durum", None)
    rows = [{**metadata, **item} for item in report["ölçümler"]]
    with csv_path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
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
        if "istatistikler" in report:
            # Özetleri dosyadaki başarılı satırlardan yeniden hesapla.
            report["istatistikler"] = statistics(rows)
        return report
    except (OSError, ValueError, KeyError, TypeError):
        raise ToolkitError("Ölçüm raporu okunamadı.") from None
