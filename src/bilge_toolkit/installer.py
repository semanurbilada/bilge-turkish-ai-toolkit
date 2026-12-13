"""Çevrimiçi ve çevrimdışı kurulumun planlanmasını, doğrulanmasını ve kaydını yönetir."""

import os
import shutil
import warnings
from dataclasses import asdict, dataclass
from getpass import GetPassWarning, getpass
from pathlib import Path

from .backends import ollama
from .backends import transformers as python_backend
from .catalog import LICENSE_URL, get_model
from .common import GIB, ToolkitError, data_dir, gib
from .hardware import Hardware, detect, volume_directory
from .integrations import ensure_app
from .model_manager import (
    REVISION, Installed, asset_path, cache_dir, download, download_gguf, inspect_gguf, local_gguf,
    snapshot_artifact, snapshot_summary, write_json,
)
from .recommendation import Decision, evaluate, recommendations


@dataclass(frozen=True)
class Setup:
    key: str | None
    purpose: str
    context: int
    path: Path | None
    shared: bool
    checksum: str | None
    license_accepted: bool
    trust_model_code: bool
    download_only: bool
    revision: str | None
    install_apps: bool
    quantization: str | None = None


def ollama_volume() -> Path:
    return volume_directory(Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models"))


def ollama_disk() -> int:
    return shutil.disk_usage(ollama_volume()).free


def online_plans(hardware: Hardware, purpose: str, context: int, *, key: str | None = None,
                 quantization: str | None = None, download_only: bool = False) -> list[Decision]:
    separate = volume_directory(cache_dir()).stat().st_dev != ollama_volume().stat().st_dev
    return recommendations(hardware, purpose, context, key=key, quantization=quantization,
                           download_only=download_only, available_disk=ollama_disk(),
                           separate_disk=separate, cache=cache_dir())


def setup_plan(options: Setup, hardware: Hardware) -> tuple[Decision | None, list[Decision]]:
    if options.shared and not options.path:
        raise ToolkitError("Kurumsal kurulum için --file ile ortak dosya veya klasör yolunu belirtin.")
    if options.checksum and not options.path:
        raise ToolkitError("--sha256 yalnızca yerel dosya veya klasörle kullanılır.")
    if options.revision and (options.path or not REVISION.fullmatch(options.revision)):
        raise ToolkitError("--revision ile çevrimiçi bir modelin 40 karakterli Git revizyonunu belirtin.")
    if options.quantization and (options.path or options.revision):
        raise ToolkitError("--quantization yalnızca katalogdaki sabit GGUF indirmeleri için kullanılabilir.")
    if options.revision and not options.key:
        raise ToolkitError("--revision ile resmî modelin adını --model üzerinden belirtin.")
    if options.path:
        if not options.key:
            raise ToolkitError("Yerel dosyanın hangi Bilge modeline ait olduğunu --model ile belirtin.")
        if options.download_only:
            raise ToolkitError("--download-only yalnızca çevrimiçi kurulumda kullanılabilir.")
        model = get_model(options.key)
        path = asset_path(options.path)
        if path.is_file():
            _, size, quantization = inspect_gguf(path, model)
            decision = evaluate(model, hardware, options.purpose, options.context, file_size=size,
                                gguf=True, quantization=quantization, available_disk=ollama_disk())
        else:
            size, _ = snapshot_summary(path)
            decision = evaluate(model, hardware, options.purpose, options.context,
                                file_size=size, local_snapshot=True)
        return (decision if decision.fits else None), [decision]
    if options.key and not options.quantization:
        model = get_model(options.key)
        decision = evaluate(model, hardware, options.purpose, options.context, download_only=options.download_only)
        return (decision if decision.fits else None), [decision]
    key = get_model(options.key).key if options.key else None
    plans = online_plans(hardware, options.purpose, options.context, key=key,
                         quantization=options.quantization, download_only=options.download_only)
    return next((plan for plan in plans if plan.fits), None), plans


def gated_token(plan: Decision, *, interactive: bool, notify) -> str | bool:
    if not plan.model.gated:
        return False
    from huggingface_hub import get_token

    token = get_token()
    if token:
        return token
    if interactive:
        notify(f"Hugging Face’te hesabınızla erişimi kabul edin. {plan.model.url}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                token = getpass("Hugging Face okuma token’ı (giriş gizli): ").strip()
        except (EOFError, GetPassWarning, OSError):
            token = None
    if not token:
        raise ToolkitError(
            f"Model erişimi için Hugging Face koşullarını kabul edin ve hf auth login ile giriş yapın. {plan.model.url}"
        )
    return token


def smoke_test(record: Installed, *, trust_model_code: bool, device: str | None = None) -> None:
    if record.backend == "ollama" and get_model(record.model).kind == "embedding":
        ollama.embed(record, ["Ankara, Türkiye’nin başkentidir."])
        return
    if record.backend == "embedding":
        model = python_backend.load(record, trust_code=trust_model_code, device=device)
        vectors, _ = python_backend.embed(model, ["Ankara, Türkiye’nin başkentidir."])
        if len(vectors) != 1 or len(vectors[0]) == 0:
            raise ToolkitError("Embedding doğrulaması bir vektör üretmedi.")
        return
    prompt = "Türkiye’nin başkenti"
    if record.backend == "ollama":
        model = get_model(record.model)
        result = ollama.generate(record, python_backend.choose_prompt(record, prompt), 16, raw=model.kind == "temel")
    else:
        loaded = python_backend.load(record, trust_code=trust_model_code, device=device)
        result = python_backend.generate(record, loaded, prompt, 16)
    if not result["text"].strip():
        raise ToolkitError("Çalıştırma testi metin üretmedi. Model uyumluluğunu kontrol edin.")


def install(
    options: Setup, plan: Decision, hardware: Hardware,
    *, interactive: bool, confirm, notify,
) -> tuple[Installed | None, Path]:
    if not plan.fits or not plan.backend:
        raise ToolkitError("Kurulum için uygun bir model seçilmedi.")
    if not options.license_accepted:
        notify(f"{plan.model.license} • {LICENSE_URL}")
        if plan.community:
            notify(f"Dağıtımın lisans, marka ve değişiklik belgeleri {plan.community.url}")
        elif plan.model.url:
            notify(plan.model.url)
        prompt = (
            "Model koşullarını ve ortak kopyanın kuruluşunuzda bu erişime izin verdiğini doğruladınız mı?"
            if options.shared else "Model lisansını ve kullanım koşullarını okudunuz ve kabul ediyor musunuz?"
        )
        if not interactive or not confirm(prompt):
            raise ToolkitError("Kurulum için modelin kendi koşullarını açıkça kabul edin.")
    if plan.backend == "embedding" and not options.trust_model_code and not options.download_only:
        raise ToolkitError(
            "Embedding özel Python kodu gerektirir. Önce --download-only ile sabit revizyonu "
            "indirebilir, kodu incelerken verilen dosya yolunu kullanabilirsiniz. Ardından "
            "--trust-model-code ile kurun."
        )

    if plan.backend == "embedding" and not options.path and not options.download_only and not options.revision:
        raise ToolkitError("Çevrimiçi embedding kurulumu için incelediğiniz tam revizyonu --revision ile belirtin.")
    device = plan.device
    if plan.backend == "ollama":
        if not options.download_only:
            binary = ensure_app("Ollama", hardware, confirm, notify,
                                allow_install=options.install_apps and not options.shared)
            if not binary:
                raise ToolkitError("Ollama bulunamadı. https://ollama.com/download üzerinden kurup tekrar deneyin.")
            ollama.ensure_server(binary)
        if plan.community:
            artifact = download_gguf(plan.model, plan.community, notify, cached=plan.download == 0)
        else:
            artifact = local_gguf(options.path, plan.model, options.checksum, options.shared)
    else:
        if not options.download_only:
            python_backend.require_backend(plan.backend)
            if device == "cuda":
                python_backend.require_cuda()
        if options.path:
            artifact = snapshot_artifact(asset_path(options.path), shared=options.shared,
                                         expected=options.checksum)
        else:
            token = gated_token(plan, interactive=interactive, notify=notify)

            def verify_size(size: int) -> None:
                nonlocal device
                exact = evaluate(plan.model, detect(), options.purpose, options.context, file_size=size,
                                 download_only=options.download_only)
                if not exact.fits:
                    raise ToolkitError(" ".join(exact.reasons))
                if exact.device == "cuda" and device != "cuda":
                    python_backend.require_cuda()
                device = exact.device
                notify(f"Depodaki dosyaların toplamı {gib(size)}.")

            artifact = download(plan.model, token, verify_size, notify, revision=options.revision)
    notify(f"SHA-256 {artifact.sha256}")
    if options.download_only:
        return None, artifact.path
    # Farklı dosyalar ve bağlam boyutları mevcut kurulumların üzerine yazılmaz.
    name = f"toolkit-bilge-{plan.model.key}-{artifact.sha256[:16]}-{options.context}"
    record = Installed(
        name, plan.model.key, plan.backend, str(artifact.path), options.context, artifact.size,
        artifact.sha256, artifact.revision, artifact.quantization, artifact.source,
    )
    if plan.backend == "ollama":
        if ollama_disk() < artifact.size + GIB:
            raise ToolkitError("Ollama model dizininde yeterli boş disk yok.")
        ollama.import_gguf(binary, record)
    smoke_test(record, trust_model_code=options.trust_model_code, device=device)
    write_json(data_dir() / "models" / (record.name + ".json"), asdict(record))
    return record, artifact.path
