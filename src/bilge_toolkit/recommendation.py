"""Kaynakları ve kullanım amacını açıklanabilir kurallarla karşılaştırır."""

from dataclasses import dataclass
from pathlib import Path

from .catalog import GGUF, PURPOSES, Model, models
from .common import GIB, ToolkitError, gib
from .hardware import Hardware


@dataclass(frozen=True)
class Decision:
    model: Model
    backend: str | None
    context: int
    download: int | None
    memory: int | None
    disk: int | None
    quantization: str | None
    device: str | None
    reasons: tuple[str, ...]
    community: GGUF | None = None
    vram: int | None = None
    kv_cache: int | None = None

    @property
    def fits(self) -> bool:
        return not self.reasons


def evaluate(
    model: Model, hardware: Hardware, purpose: str, context: int,
    *, file_size: int | None = None, gguf: bool = False, quantization: str | None = None,
    available_disk: int | None = None, local_snapshot: bool = False, download_only: bool = False,
    community: GGUF | None = None, separate_disk: bool = False, cached: bool = False,
) -> Decision:
    if purpose not in PURPOSES:
        raise ToolkitError("Geçerli amaçlar metin, sohbet, embedding, çeviri ve araştırma.")
    if not 128 <= context <= 8192:
        raise ToolkitError("Bağlam uzunluğu 128 ile 8192 arasında olmalı.")
    if community:
        gguf, file_size, quantization = True, community.size, community.quantization
    backend = "ollama" if gguf else model.online_backend
    reasons = []
    if not model.repo and not gguf:
        reasons.append("Erişilebilir resmî model deposu doğrulanmadı.")
    if purpose not in model.purposes:
        reasons.append(f"Modelin amacı {model.description}.")
    if not backend and not reasons:
        reasons.append("Bu model için desteklenen bir kurulum arka ucu yok.")
    if reasons:
        return Decision(model, backend, context, None, None, None, None, None, tuple(reasons))
    if gguf and not model.gguf_architecture:
        reasons.append("Bu mimari için Ollama üzerinde GGUF desteği doğrulanmadı.")
    if not download_only and not gguf and hardware.system == "Darwin" and hardware.architecture == "x86_64":
        reasons.append("Gerekli PyTorch sürümünün Intel macOS paketi bulunmuyor.")

    weights = file_size if file_size is not None else round(model.parameters_b * 2 * 10**9)
    download = 0 if (gguf and not community) or local_snapshot or cached else weights
    imported = weights if gguf and not download_only else 0
    disk = download + imported + (GIB if gguf or download_only else 3 * GIB)
    free_disk = hardware.disk_available
    if imported and available_disk is not None:
        if not download:
            free_disk = available_disk
        elif separate_disk:
            if available_disk < imported + GIB:
                reasons.append(f"Ollama diskinde {gib(available_disk)} boş, gereken {gib(imported + GIB)}.")
        else:
            free_disk = min(free_disk, available_disk)
    needed = download + GIB if separate_disk and imported and download else disk
    if free_disk < needed:
        reasons.append(f"Boş disk {gib(free_disk)}, tahmini gereksinim {gib(needed)}.")
    if download_only:
        return Decision(model, backend, context, download, None, disk, quantization or "BF16",
                        None, tuple(reasons), community)

    # Qwen3 9B: 36 katman, 8 KV başı, 128 boyut, K ve V için ikişer bayt.
    kv = 36 * 8 * 128 * 2 * 2 * context if model.key == "9b-base" and gguf else None
    if kv is not None:
        overhead = GIB + kv
    else:
        overhead = round(GIB * (0.75 + (0.35 if gguf else 0.6) * model.parameters_b**0.5 * context / 2048))
    # Resmî BF16 ağırlıkları CPU'da FP32 olarak iki kat yer kaplar.
    cpu_memory = weights + overhead if gguf else 2 * weights + overhead + GIB
    gpu_memory = weights + overhead if gguf else max(weights + overhead, model.official_vram_gb * 10**9)
    ram = min(hardware.ram_available, hardware.ram_total)
    vram = max((min(gpu.available or 0, gpu.total or gpu.available or 0)
                for gpu in hardware.gpus if "nvidia" in gpu.name.lower()), default=0)
    device, required_ram, required_vram = "cpu", cpu_memory, None
    reserve = (2 if gguf else 3) * GIB
    if gguf and hardware.metal and hardware.unified_memory:
        device = "metal"
    elif vram >= gpu_memory and ram >= reserve:
        device, required_ram, required_vram = "cuda", reserve, gpu_memory
    elif gguf and vram > 2 * GIB and ram >= reserve:
        # Katmanların bir kısmı GPU'ya sığabilir. Son dağılımı Ollama belirler.
        offload = min(weights, vram - GIB)
        device, required_ram, required_vram = "cpu+gpu", max(reserve, cpu_memory - offload), offload + GIB
    if ram < required_ram:
        mode = "CPU FP32" if not gguf else device
        reasons.append(
            f"Kullanılabilir RAM {gib(ram)}, {mode} için tahmini gereksinim {gib(required_ram)}. "
            f"Ölçülen boş VRAM {gib(vram or None)}, tam GPU yüklemesi için {gib(gpu_memory)}."
        )
    return Decision(model, backend, context, download, required_ram, disk,
                    quantization if gguf else "BF16 (nicemleme yok)", device, tuple(reasons),
                    community, required_vram, kv)


def recommendations(
    hardware: Hardware, purpose: str, context: int, *, download_only: bool = False,
    key: str | None = None, quantization: str | None = None,
    available_disk: int | None = None, separate_disk: bool = False,
    cache: Path | None = None,
) -> list[Decision]:
    decisions = []
    if purpose not in PURPOSES:
        raise ToolkitError("Geçerli amaçlar metin, sohbet, embedding, çeviri ve araştırma.")
    for model in models():
        if purpose not in model.purposes or (key and key != model.key):
            continue
        for entry in model.community:
            if quantization and entry.quantization != quantization.upper():
                continue
            if not quantization and entry.quantization not in {"Q4_K_M", "Q3_K_M", "Q3_K_S"}:
                continue
            path = cache / entry.revision / entry.filename if cache else None
            cached = bool(path and path.is_file() and path.stat().st_size == entry.size)
            decisions.append(evaluate(model, hardware, purpose, context, community=entry,
                                      download_only=download_only, available_disk=available_disk, cached=cached,
                                      separate_disk=separate_disk))
        if not quantization:
            decisions.append(evaluate(model, hardware, purpose, context, download_only=download_only))
    if not decisions and quantization:
        raise ToolkitError("Bu amaç ve nicemleme için doğrulanmış GGUF yok. bilge models çalıştırın.")
    # Aynı modelde katalog sırası Q4, ardından düşük kaynaklar için Q3.
    return sorted(decisions, key=lambda item: (not item.fits, not item.community, item.model.key != "9b-base"))
