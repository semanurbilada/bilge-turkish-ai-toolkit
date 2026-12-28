"""Türkçe terminal komutları ve kurulum onayları."""

import sys
from pathlib import Path
from statistics import median

import typer
import typer.rich_utils
from typer.core import TyperCommand, TyperGroup
from rich.console import Console
from rich.table import Table
from rich.text import Text

from . import __version__, benchmark as metrics
from .backends import ollama
from .backends import transformers as python_backend
from .catalog import LICENSE_URL, PURPOSES, get_model
from .catalog import models as catalog
from .common import ToolkitError, gib
from .hardware import detect
from .installer import Setup, install, online_plans, setup_plan
from .integrations import configure_ui, ui_instructions
from .model_manager import choose_installed, installed_models, snapshot_artifact
from .recommendation import Decision
from bilge_toolkit import installer

typer.rich_utils.COMMANDS_PANEL_TITLE = "Komutlar"
typer.rich_utils.OPTIONS_PANEL_TITLE = "Seçenekler"
typer.rich_utils.ARGUMENTS_PANEL_TITLE = "Argümanlar"
typer.rich_utils.ERRORS_PANEL_TITLE = "Hata"
typer.rich_utils.DEFAULT_STRING = "[varsayılan: {}]"
typer.rich_utils.REQUIRED_LONG_STRING = "[gerekli]"


class TurkishHelp:
    """Typer’ın yerleşik kullanım ve yardım metinlerini Türkçeleştirir."""

    def get_help_option(self, ctx):
        option = super().get_help_option(ctx)
        if option:
            option.help = "Yardımı gösterir."
        return option

    def get_usage(self, ctx):
        text = super().get_usage(ctx)
        for source, translation in (
            ("Usage:", "Kullanım:"), ("[OPTIONS]", "[SEÇENEKLER]"),
            ("COMMAND", "KOMUT"), ("[ARGS]", "[ARGÜMANLAR]"),
        ):
            text = text.replace(source, translation)
        return text


class TurkishGroup(TurkishHelp, TyperGroup):
    pass


class TurkishCommand(TurkishHelp, TyperCommand):
    pass

app = typer.Typer(
    help="Türkçe modelleri yerel bilgisayarda kurun, çalıştırın ve ölçün.",
    add_completion=False, pretty_exceptions_enable=False, cls=TurkishGroup,
)
console = Console(highlight=False, markup=False)
error_console = Console(stderr=True, highlight=False, markup=False)


@app.callback(invoke_without_command=True)
def root(ctx: typer.Context, version: bool = typer.Option(False, "--version", help="Sürümü gösterir.")) -> None:
    if version:
        console.print(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


def value(item: object) -> str:
    if item is None:
        return "ölçülemedi"
    if isinstance(item, bool):
        return "evet" if item else "hayır"
    return str(item)


def command_path() -> str:
    """Kurucunun oluşturduğu ortam etkinleştirilmeden de kullanılabilir."""
    prefix = Path(sys.prefix)
    if prefix.name in {".venv", ".venv-embedding", ".venv-research"} and prefix.parent == Path.cwd():
        if sys.platform == "win32":
            return rf".\{prefix.name}\Scripts\python.exe -X utf8 -m bilge_toolkit.cli"
        return f"{prefix.name}/bin/bilge"
    return "bilge"


@app.command(cls=TurkishCommand)
def doctor() -> None:
    """İşletim sistemini, donanımı ve yerel uygulamaları denetler."""
    h = detect()
    table = Table("Özellik", "Değer")
    rows = {
        "İşletim sistemi": f"{h.system} {h.version}", "Hedef platform": value(h.target_supported),
        "İşlemci / mimari": f"{value(h.cpu)} / {h.architecture}",
        "Fiziksel / mantıksal çekirdek": f"{value(h.physical_cores)} / {value(h.logical_cores)}",
        "Toplam / kullanılabilir RAM": f"{gib(h.ram_total)} / {gib(h.ram_available)}",
        "Birleşik bellek": gib(h.unified_memory),
        "NVIDIA sürücüsü / Metal": f"{value(h.cuda)} / {value(h.metal)}",
        "Veri biriminde boş disk": gib(h.disk_available), "Python": h.python,
    }
    for key, entry in rows.items():
        table.add_row(key, Text(entry))
    for gpu in h.gpus:
        table.add_row("GPU / toplam / boş VRAM", Text(f"{gpu.name} / {gib(gpu.total)} / {gib(gpu.available)}"))
    if not h.gpus:
        table.add_row("GPU", "tespit edilemedi")
    for name in ("Ollama", "Chatbox AI", "LM Studio"):
        table.add_row(name, Text(h.apps[name] or "tespit edilemedi"))
    console.print(table)


@app.command(cls=TurkishCommand)
def models() -> None:
    """Doğrulanmış yayın durumunu ve kurulu modelleri listeler."""
    table = Table()
    table.add_column("Model / anahtar", overflow="fold")
    table.add_column("Tür ve mimari")
    table.add_column("Resmî ağırlık / biçim")
    table.add_column("Lisans")
    for model in catalog():
        status = "Resmî ağırlık adresi doğrulanmadı"
        if model.url:
            status = f"{'Erişim onayı gerekli' if model.gated else 'Açık'} • {model.official_format}"
        table.add_row(f"{model.name} ({model.key})", f"{model.kind} • {model.architecture}", status, model.license)
    console.print(table)
    for model in catalog():
        if model.url:
            console.print(f"{model.key} • Resmî TÜBİTAK BİLGEM • {model.url}")

        for repo in dict.fromkeys(entry.repo for entry in model.community):
            entries = [entry for entry in model.community if entry.repo == repo]
            formats = ", ".join(entry.quantization for entry in entries)

            console.print(
                f"{model.key} • Hesapsız topluluk GGUF (resmî olmayan dağıtım)"
                f"• {formats} • {entries[0].url}"
            )
    console.print(f"Model koşulları ve atıf {LICENSE_URL}")
    for record in installed_models():
        console.print(f"Kurulu {record.name} • {record.backend} • {record.quantization} • {record.source}")

def decision_source(item: Decision, *, local_file: bool = False) -> str:
    """Model ağırlıklarının dağıtım kaynağını açıklar."""
    if local_file:
        return "Yerel dosya (dağıtım kaynağı doğrulanmadı)"

    if item.community:
        return ("Hesapsız topluluk GGUF (resmî olmayan dağıtım)"f"• {item.community.repo}")

    if item.model.repo:
        access = (
            "erişim onayı gerekli"
            if item.model.gated
            else "açık erişim"
        )
        return f"Resmî TÜBİTAK BİLGEM • {access}"
    return "Resmî ağırlık adresi doğrulanmadı"

BACKENDS = {"ollama": "Ollama", "embedding": "Sentence Transformers", "transformers": "Transformers"}


def show_decisions(
    selected: Decision | None,
    decisions: list[Decision],
    purpose: str,
    *,
    local_file: bool = False,
) -> None:
    if selected:
        console.print(f"Önerilen {selected.model.name} ({selected.model.parameters_b:g} milyar parametre)")
        console.print(f"Amaç {selected.model.description}. Arka uç {BACKENDS[selected.backend]}.")
        source = decision_source(
            selected,
            local_file=local_file,
        )
        console.print(f"Kaynak {source}. Nicemleme {value(selected.quantization)}. Bağlam {selected.context} token.")
        
        if selected.community:
            console.print(f"Sabit sürüm {selected.community.url}")
            console.print("llama-bpe bazı kesme işaretli sözcükleri özgün modelden farklı bölebilir.")
            if not selected.download:
                console.print("Önbellekteki GGUF dosyasının bütünlüğü yeniden denetlenecek.")
        
        if selected.model.kind == "temel":
            console.print("Bu temel model verilen metni devam ettirir. Sohbet için eğitilmemiştir.")
        console.print(
            f"Tahmini indirme {gib(selected.download)}. "
            f"Tahmini disk {gib(selected.disk)}."
        )
        if selected.device:
            detail = f"Tahmini RAM {gib(selected.memory)}."
            if selected.vram:
                detail += f" Tahmini VRAM {gib(selected.vram)}."
            if selected.kv_cache:
                detail += f" Hesaba katılan KV önbelleği {gib(selected.kv_cache)}."
            console.print(detail)
            device = {"cpu": "CPU", "cuda": "NVIDIA GPU", "cpu+gpu": "kısmi GPU aktarımı",
                      "metal": "Metal, birleşik bellek"}[selected.device]
            console.print(f"Kullanım amacı ve bellek bütçesi uyumlu. Tahmini çalışma cihazı {device}.")
            if selected.backend == "ollama":
                console.print("Bellek dağılımını çalıştırma sırasında Ollama belirler.")
            elif selected.device == "cuda":
                console.print("GPU BF16 için PyTorch CUDA desteği yükleme sırasında denetlenecek.")
            else:
                console.print("CPU yükleme tahmini FP32 hesabına dayanıyor.")
        else:
            console.print("Yalnızca indirme planlanıyor. Kullanım amacı ve disk bütçesi uyumlu.")
    elif not any(item.model.repo for item in decisions):
        console.print(f"“{purpose}” için erişilebilir bir Bilge modeli doğrulanmadı.")
    else:
        console.print(f"“{purpose}” için mevcut cihazda uygun kurulum bulunamadı.")

    for item in decisions:
        if item == selected:
            continue

        label = decision_source(
            item,
            local_file=local_file,
        )

        if item.community:
            label += f" • {item.community.quantization}"

        if item.fits:
            console.print(f"• {item.model.name} ({label}) — Uyumlu alternatif.")
        else:
            console.print(
                f"• {item.model.name} ({label}) — "
                f"{' '.join(item.reasons)}"
            )


@app.command(cls=TurkishCommand)
def recommend(
    purpose: str = typer.Option("metin", "--purpose", help="metin, sohbet, embedding, çeviri veya araştırma."),
    context: int = typer.Option(2048, "--context", help="Bağlam uzunluğu, token cinsinden."),
    quantization: str | None = typer.Option(None, "--quantization", help="Katalogdaki GGUF nicemlemesi."),
) -> None:
    """Donanıma ve kullanım amacına göre bir model önerir."""
    decisions = online_plans(detect(), purpose, context, quantization=quantization)
    show_decisions(next((item for item in decisions if item.fits), None), decisions, purpose)


@app.command(cls=TurkishCommand)
def setup(
    auto: bool = typer.Option(False, "--auto", help="Uygun modeli otomatik seçer, kurulum onayı ister."),
    purpose: str | None = typer.Option(None, "--purpose", help="metin, sohbet, embedding, çeviri veya araştırma."),
    model: str | None = typer.Option(None, "--model", help="Tek başına resmî ağırlığı seçer. GGUF için --quantization ekleyin."),
    quantization: str | None = typer.Option(None, "--quantization", help="Hesapsız GGUF biçimi. Seçenekler için bilge models çalıştırın."),
    context: int = typer.Option(2048, "--context", help="Bağlam uzunluğu, token cinsinden."),
    ui: str = typer.Option("yok", "--ui", help="chatbox, lmstudio veya yok."),
    local: bool = typer.Option(False, "--local", help="Yerel dosya veya klasörden, internet olmadan kurar."),
    shared: bool = typer.Option(False, "--corporate", help="Kurumun izinli ortak dosya veya klasörünü kullanır."),
    file: Path | None = typer.Option(None, "--file", help="GGUF dosyası veya Safetensors klasörü."),
    checksum: str | None = typer.Option(None, "--sha256", help="Beklenen dosya veya klasör SHA-256 özeti."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Kurulum yapmadan işlemleri gösterir."),
    yes: bool = typer.Option(False, "--yes", help="Planda gösterilen model kurulumunu onaylar."),
    license_accepted: bool = typer.Option(False, "--accept-model-license", help="Model ve varsa kurum paylaşım koşullarını kabul ettiğinizi bildirir."),
    trust_code: bool = typer.Option(False, "--trust-model-code", help="İncelediğiniz embedding Python kodunun çalışmasına izin verir."),
    download_only: bool = typer.Option(False, "--download-only", help="Ağırlıkları indirip doğrular, çalıştırmaz."),
    revision: str | None = typer.Option(None, "--revision", help="İndirilecek tam Hugging Face Git revizyonu."),
    install_apps: bool = typer.Option(False, "--install-apps", help="Yerel kurulumda uygulama indirmesi için onay sorar."),
) -> None:
    """Model kurulumunu planlar, onay üzerine kurar ve çalıştırmayı sınar."""
    if ui not in {"yok", "chatbox", "lmstudio"}:
        raise ToolkitError("Geçerli arayüz seçenekleri yok, chatbox ve lmstudio.")
    interactive = sys.stdin.isatty() and not dry_run
    if local or shared:
        if file is None and interactive:
            file = Path(typer.prompt("Model dosyası veya klasörünün yolu"))
        if file is None:
            raise ToolkitError("Yerel veya kurumsal kurulum için --file gerekli.")
    if file and (local or shared) and model is None and interactive:
        console.print("Model anahtarlarını görmek için bilge models çalıştırabilirsiniz.")
        model = typer.prompt("Dosyanın ait olduğu modelin anahtarı")

    def confirm(message: str) -> bool:
        if not interactive:
            return False
        reply = typer.prompt(f"{message} [e/h]", default="h", show_default=False)
        return reply.strip().casefold() in {"e", "evet"}

    choose_purpose = interactive and not auto and not quantization and purpose is None and model is None and file is None
    available_purposes = set()
    if choose_purpose:
        available_purposes = {name for item in catalog() if item.repo and item.online_backend
                              for name in item.purposes}
        console.print("Çevrimiçi model kaydı olan amaçlar " +
                      ", ".join(name for name in PURPOSES if name in available_purposes))
        unavailable = ", ".join(name for name in PURPOSES if name not in available_purposes)
        if unavailable:
            console.print(f"Çevrimiçi model kaydı bulunmayan amaçlar {unavailable}.")

    purpose = purpose if purpose is not None else (get_model(model).purposes[0] if model else "metin")
    hardware = detect()
    while True:
        if choose_purpose:
            while True:
                choice = typer.prompt(
                    f"Kullanım amacınız ({', '.join(PURPOSES)})",
                    default=purpose,
                ).strip().casefold()

                if choice in PURPOSES:
                    purpose = choice
                    break
                console.print(f"[red]Hata — Geçerli amaçlar: {', '.join(PURPOSES)}.[/red]")
        options = Setup(model, purpose, context, file, shared, checksum, license_accepted,
                        trust_code, download_only, revision, install_apps or not file, quantization)
        selected, decisions = setup_plan(options, hardware)
        
        show_decisions(
            selected,
            decisions,
            purpose,
            local_file=options.path is not None,
        )

        if selected or not choose_purpose:
            break
        if not confirm("Başka bir kullanım amacı denensin mi?"):
            console.print("Araç takımı hazır. Bu oturumda model kurulumu yapılmadı.")
            return
        if purpose not in available_purposes:
            purpose = next((name for name in PURPOSES if name in available_purposes), "metin")
    if dry_run:
        if selected:
            if download_only:
                console.print("Dosyalar doğrulanacak. Arka uç kurulmayacak ve model çalıştırılmayacak.")
            elif selected.backend == "ollama":
                status = "Ollama mevcut." if hardware.apps["Ollama"] else ("Onayla Ollama kurulabilir." if options.install_apps else "Ollama önceden kurulmalı.")
                console.print(f"{status} Dosya doğrulanacak, GGUF içe aktarılacak ve yerel API sınanacak.")
            elif file:
                console.print("Klasör doğrulanacak ve yerel Python arka ucuyla sınanacak.")
            else:
                console.print(f"Resmî kaynak {selected.model.url}. Sabit revizyon indirilecek ve doğrulanacak.")
                console.print("İsteğe bağlı Python arka ucuyla çalıştırma sınanacak.")
        if ui != "yok":
            console.print(ui_instructions(ui, None))
        return
    if not selected:
        raise typer.Exit(1)

    if not yes and not confirm("Bu işlem başlatılsın mı?"):
        if not interactive:
            raise ToolkitError("Terminal etkileşimi yok. Planı inceleyip --yes ve gerekiyorsa --accept-model-license kullanın.")
        console.print("Kurulum iptal edildi.")
        return
    record, path = install(options, selected, hardware, interactive=interactive, confirm=confirm, notify=console.print)
    if record:
        console.print(f"Çalıştırma testi başarılı. Kurulum adı {record.name}")
        trust = " --trust-model-code" if record.backend == "embedding" else ""
        command = command_path()
        typer.echo(f'{command} run "Türkiye’nin başkenti" --model {record.name}{trust}')
        typer.echo(f"{command} benchmark --model {record.name}{trust}")
        typer.echo(f"{command} report")
        configure_ui(ui, record, hardware, confirm, console.print, allow_install=options.install_apps and not shared)
    else:
        console.print(f"Doğrulanan model yolu {path}")


@app.command(cls=TurkishCommand)
def run(
    prompt: str = typer.Argument(..., help="Modelin işleyeceği Türkçe metin."),
    model: str | None = typer.Option(None, "--model", help="Kurulum adı veya tekil model anahtarı."),
    quantization: str | None = typer.Option(None, "--quantization", help="Kurulu nicemleme biçimi."),
    tokens: int = typer.Option(64, "--tokens", help="Üretilecek en çok token sayısı."),
    target: str = typer.Option("en", "--target-language", help="Çeviri hedefi en veya tr."),
    trust_code: bool = typer.Option(False, "--trust-model-code", help="İncelenen embedding Python koduna izin verir."),
) -> None:
    """Kurulu modelin yanıtını veya embedding boyutunu gösterir."""
    record = choose_installed(model, quantization)
    if target not in {"en", "tr"}:
        raise ToolkitError("Çeviri hedefi en veya tr olmalı.")
    if not prompt.strip() or not 1 <= tokens < record.context:
        raise ToolkitError("Metin boş olamaz. Token sınırı bağlam uzunluğundan küçük, en az 1 olmalı.")
    if record.backend == "embedding":
        if trust_code:
            snapshot_artifact(Path(record.path), expected=record.sha256)
        loaded = python_backend.load(record, trust_code=trust_code)
        vectors, elapsed = python_backend.embed(loaded, [prompt])
        console.print(f"{len(vectors[0])} boyutlu embedding {elapsed:.3f} saniyede üretildi.")
        return

    def stream(text: str) -> None:
        typer.echo(text, nl=False)

    if record.backend == "ollama":
        binary = detect().apps["Ollama"]
        if not binary:
            raise ToolkitError("Ollama uygulaması bulunamadı.")
        ollama.ensure_server(binary)
        if get_model(record.model).kind == "embedding":
            measured = ollama.embed(record, [prompt])
            console.print(f"{len(measured['vectors'][0])} boyutlu embedding {measured['wall_s']:.3f} saniyede üretildi.")
            return
        result = ollama.generate(record, python_backend.choose_prompt(record, prompt, target), tokens, on_text=stream,
                                 raw=get_model(record.model).kind == "temel")
    else:
        loaded = python_backend.load(record, trust_code=trust_code)
        result = python_backend.generate(record, loaded, prompt, tokens, on_text=stream, target=target)
    typer.echo()
    if not result["text"].strip():
        raise ToolkitError("Model boş yanıt döndürdü.")


@app.command(cls=TurkishCommand)
def benchmark(
    model: str | None = typer.Option(None, "--model", help="Kurulum adı veya tekil model anahtarı."),
    quantization: str | None = typer.Option(None, "--quantization", help="Kurulu nicemleme biçimi."),
    repetitions: int = typer.Option(2, "--repetitions", help="Her girdi için tekrar sayısı."),
    warmup: int = typer.Option(0, "--warmup", help="Ölçüme katılmayan ısınma turu sayısı (0–5)."),
    output: Path | None = typer.Option(None, "--out", help="CSV ve JSON çıktı dizini."),
    trust_code: bool = typer.Option(False, "--trust-model-code", help="İncelenen embedding Python koduna izin verir."),
) -> None:
    """Sabit Türkçe girdileri ölçer ve JSON ile CSV olarak kaydeder."""
    if not 1 <= repetitions <= 20:
        raise ToolkitError("Tekrar sayısı 1 ile 20 arasında olmalı.")
    if not 0 <= warmup <= 5:
        raise ToolkitError("Isınma turu sayısı 0 ile 5 arasında olmalı.")
    record = choose_installed(model, quantization)
    console.print(f"{record.name} ölçülüyor.")
    result = metrics.run(record, repetitions, trust_model_code=trust_code, warmup=warmup)
    json_path, csv_path = metrics.export(result, output or metrics.results_directory())
    console.print(f"JSON {json_path}\nCSV {csv_path}")
    if result["durum"] != "başarılı":
        raise ToolkitError(f"Ölçüm {result['durum']}. {result['hata']}")


@app.command(cls=TurkishCommand)
def report(
    file: Path | None = typer.Argument(None, help="Bir JSON raporu. Varsayılan en yeni rapordur."),
) -> None:
    """Kaydedilmiş performans ölçümlerini özetler."""
    result = metrics.read_report(file, metrics.results_directory())
    console.print(f"{result['model']} • {value(result.get('arka_uç_sürümü'))} • {value(result.get('tarih_utc'))}")
    if "durum" in result:
        console.print(f"Durum {result['durum']} • {value(result.get('cihaz'))} • {value(result.get('nicemleme'))}")
        if result.get("hata"):
            console.print(result["hata"])
    labels = (
        ("model_yükleme_s", "Yükleme (s)"), ("ilk_token_s", "İlk token (s)"),
        ("token_saniye", "Token/s"), ("girdi_işleme_s", "Girdi işleme (s)"),
        ("toplam_çalıştırma_s", "Toplam çalıştırma (s)"),
        ("istemci_toplam_s", "İstemci toplamı (s)"),
        ("girdi_token", "Girdi tokenı"), ("çıktı_token", "Çıktı tokenı"),
        ("embedding_s", "Embedding (s)"), ("metin_saniye", "Metin/s"),
        ("embedding_boyutu", "Embedding boyutu"),
        ("kosinüs_benzer_metin", "Benzer metin kosinüsü"), ("kosinüs_farklı_metin", "Farklı metin kosinüsü"),
    )
    if "istatistikler" in result:
        for group, stats in result["istatistikler"].items():
            table = Table(group, "Adet", "Medyan", "Ortalama", "Standart sapma")
            for key, label in labels:
                if key in stats:
                    metric = stats[key]
                    table.add_row(label, str(metric["adet"]), *(f"{metric[k]:.3f}" for k in
                                  ("medyan", "ortalama", "standart_sapma")))
            console.print(table)
    else:
        # İlk sürümün aşama bilgisi içermeyen raporlarını da aç.
        for name, label in labels:
            observed = [row[name] for row in result["ölçümler"] if isinstance(row.get(name), (float, int))]
            if observed:
                console.print(f"{label} {median(observed):.3f}")
    console.print(f"Örneklenen en yüksek RAM {gib(result.get('örneklenen_en_yüksek_ram_bayt'))}")
    console.print(f"Örneklenen en yüksek VRAM {gib(result.get('örneklenen_en_yüksek_vram_bayt'))}")


def main() -> None:
    if sys.platform == "win32":
        # PowerShell ve CI, yönlendirilen Python çıktısını da UTF-8 olarak alır.
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    try:
        status = app(standalone_mode=False)
    except ToolkitError as error:
        error_console.print(f"Hata — {error}")
        raise SystemExit(1) from None
    except (OSError, ValueError):
        error_console.print("Hata — model dosyası, rapor veya yerel kaynak okunamadı.")
        raise SystemExit(1) from None
    except (EOFError, KeyboardInterrupt):
        error_console.print("İşlem iptal edildi.")
        raise SystemExit(130) from None
    except Exception as error:
        name = type(error).__name__
        if name == "Abort":
            error_console.print("İşlem iptal edildi.")
            raise SystemExit(130) from None
        if name in {"UsageError", "BadParameter", "MissingParameter", "NoSuchOption"}:
            error_console.print("Hata — komut veya seçenekler geçersiz. Geçerli seçenekler için --help kullanın.")
            raise SystemExit(2) from None
        raise
    if isinstance(status, int) and status:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
