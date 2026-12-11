"""Kaynakları ve kullanım amacını açıklanabilir kurallarla karşılaştırır."""

from dataclasses import dataclass

from .catalog import PURPOSES, Model, models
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

    @property
    def fits(self) -> bool:
        return not self.reasons


def evaluate(
    model: Model, hardware: Hardware, purpose: str, context: int,
    *, file_size: int | None = None, gguf: bool = False, quantization: str | None = None,
    available_disk: int | None = None, local_snapshot: bool = False, download_only: bool = False,
) -> Decision:
    if purpose not in PURPOSES:
        raise ToolkitError("Geçerli amaçlar metin, sohbet, embedding, çeviri ve araştırma.")
    if not 128 <= context <= 8192:
        raise ToolkitError("Bağlam uzunluğu 128 ile 8192 arasında olmalı.")
    backend = "ollama" if gguf else model.online_backend
    reasons = []
    if not model.repo:
        reasons.append("Erişilebilir resmî model deposu doğrulanmadı.")
    if purpose not in model.purposes:
        reasons.append(f"Modelin amacı {model.description}.")
    if not backend and not reasons:
        reasons.append("Bu model için desteklenen bir kurulum arka ucu yok.")
    if reasons:
        return Decision(model, backend, context, None, None, None, None, None, tuple(reasons))
    if gguf and not model.gguf_architecture:
        reasons.append("Bu mimari için Ollama üzerinde GGUF desteği doğrulanmadı.")
    if not download_only and backend != "ollama" and hardware.system == "Darwin" and hardware.architecture == "x86_64":
        reasons.append("Gerekli PyTorch sürümünün Intel macOS paketi bulunmuyor.")

    weights = file_size if file_size is not None else round(model.parameters_b * 2 * 10**9)
    # Bağlam büyüdükçe çalışma belleği artar. Katsayılar ölçüm değil, kurulum öncesi bütçedir.
    overhead = round(GIB * (0.75 + (0.35 if gguf else 0.6) * model.parameters_b**0.5 * context / 2048))
    memory = weights + overhead
    cpu_memory = memory
    if backend != "ollama":
        # CPU çalıştırırken BF16 işlemleri garanti edilemediği için FP32 ile yüklenir.
        cpu_memory += weights + GIB
    download = 0 if gguf or local_snapshot else weights
    disk = (weights if gguf else download) + (GIB if gguf or download_only else 3 * GIB)
    disk_available = hardware.disk_available if available_disk is None else available_disk
    if disk_available < disk:
        reasons.append(f"Boş disk {gib(disk_available)}, tahmini gereksinim {gib(disk)}.")

    available_vram = max((gpu.available or 0 for gpu in hardware.gpus), default=0)
    device = "cpu"
    vram_needed = memory if gguf else max(memory, model.official_vram_gb * 10**9)
    ram_reserve = (2 if backend == "ollama" else 3) * GIB
    if available_vram >= vram_needed and hardware.ram_available >= ram_reserve:
        device = "cuda"
    elif hardware.metal and gguf:
        device = "metal"
    required_ram = ram_reserve if device == "cuda" else cpu_memory
    if not download_only and hardware.ram_available < required_ram:
        reasons.append(
            f"Kullanılabilir RAM {gib(hardware.ram_available)}, tahmini gereksinim "
            f"{gib(required_ram)}. Ölçülen boş VRAM {gib(available_vram or None)}."
        )
    return Decision(
        model, backend, context, download, None if download_only else required_ram, disk,
        quantization if gguf else "BF16 (nicemleme yok)", None if download_only else device, tuple(reasons),
    )


def recommendations(
    hardware: Hardware, purpose: str, context: int, *, download_only: bool = False,
) -> list[Decision]:
    decisions = (evaluate(model, hardware, purpose, context, download_only=download_only)
                 for model in models())
    return sorted(
        (item for item in decisions if purpose in item.model.purposes),
        key=lambda item: (not item.fits, item.memory or 0),
    )
