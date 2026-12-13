"""Ollama ve isteğe bağlı masaüstü uygulamalarının belgelenmiş bağlantı yolları."""

import os
import shutil
import subprocess
from dataclasses import dataclass

from .backends.ollama import HOST
from .common import ToolkitError
from .hardware import Hardware, application_paths
from .model_manager import Installed


@dataclass(frozen=True)
class App:
    mac_package: str
    windows_package: str | None
    download: str


APPS = {
    "Ollama": App("ollama-app", "Ollama.Ollama", "https://ollama.com/download"),
    "Chatbox AI": App("chatbox", None, "https://chatboxai.app/"),
    "LM Studio": App("lm-studio", "ElementLabs.LMStudio", "https://lmstudio.ai/download"),
}


def ensure_app(name: str, hardware: Hardware, confirm, notify, *, allow_install: bool = True) -> str | None:
    installed = application_paths(hardware.system).get(name)
    if installed:
        return installed
    app = APPS[name]
    if not allow_install:
        notify(f"{name} bulunamadı. Çevrimdışı kurulum için uygulamayı önceden kurun. {app.download}")
        return None
    if name == "LM Studio" and hardware.system == "Darwin" and hardware.architecture != "arm64":
        notify("LM Studio, Intel macOS’u desteklemiyor.")
        return None
    manager = shutil.which("brew") if hardware.system == "Darwin" else shutil.which("winget")
    if hardware.system == "Darwin" and not manager:
        for location in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew"):
            if os.access(location, os.X_OK):
                manager = location
                break
    if not manager or not hardware.target_supported or (hardware.system == "Windows" and not app.windows_package):
        notify(f"{name} için resmî kurulum sayfası {app.download}")
        return None
    if hardware.system == "Darwin":
        command = [manager, "install", "--cask", app.mac_package]
    else:
        command = [manager, "install", "--id", app.windows_package, "--exact", "--source", "winget"]
    if not confirm(f"{name} paket yöneticisiyle kurulsun mu? Kurucu gerekirse sistem onayı isteyebilir."):
        notify(f"{name} için resmî kurulum sayfası {app.download}")
        return None
    try:
        subprocess.run(command, check=True, timeout=1800)
    except (OSError, subprocess.SubprocessError):
        notify(f"{name} kurulumu tamamlanamadı. Resmî kurucu {app.download}")
        return None
    path = application_paths(hardware.system).get(name)
    if not path:
        notify(f"{name} dosyası bulunamadı. Resmî kurucuyu ve kurulum konumunu kontrol edin. {app.download}")
    return path


def ui_instructions(ui: str, record: Installed | None) -> str:
    if record and record.model == "embedding-1b":
        return "Embedding modeli sohbet yanıtı üretmez. Vektör denemesi için bilge run kullanın."
    if ui == "chatbox":
        model = f"Model alanına {record.name} yazın." if record and record.backend == "ollama" else "Ollama’ya aktarılmış modeli seçin."
        if record and record.backend != "ollama":
            return "Chatbox için Ollama ile uyumlu bir GGUF kurulumu gerekir. Bu kurulum Python arka ucunu kullanıyor."
        return (
            f"Chatbox → Ayarlar → Yapay zekâ sağlayıcısı → Ollama. API adresi {HOST}. {model}"
        )
    if record and record.backend != "ollama":
        return "LM Studio’ya aktarmak için bu modelin lisansa uygun, uyumlu bir GGUF dosyasını edinin."
    return (
        'LM Studio’yu açın. GGUF dosyasını lms import "DOSYA.gguf" --copy komutuyla aktarın. '
        "Modeli Sohbet sekmesinde yükleyin. API gerekiyorsa Geliştirici sekmesinde yerel "
        "sunucuyu başlatın. Varsayılan adres http://127.0.0.1:1234/v1."
    )


def configure_ui(
    ui: str, record: Installed | None, hardware: Hardware, confirm, notify, *, allow_install: bool,
) -> None:
    if ui == "yok":
        return
    if record and record.model == "embedding-1b":
        notify(ui_instructions(ui, record))
        return
    name = "Chatbox AI" if ui == "chatbox" else "LM Studio"
    installed = ensure_app(name, hardware, confirm, notify, allow_install=allow_install)
    lms = application_paths(hardware.system).get("lms")
    if ui == "lmstudio" and installed and lms and record and record.backend == "ollama":
        if confirm("GGUF dosyasının bir kopyası LM Studio’ya aktarılsın mı?"):
            try:
                subprocess.run([lms, "import", record.path, "--copy"], check=True, timeout=1800)
                notify("GGUF LM Studio’ya aktarıldı. Modeli Sohbet sekmesinde yükleyin.")
                return
            except (OSError, subprocess.SubprocessError):
                notify("LM Studio içe aktarımı tamamlanamadı.")
    notify(ui_instructions(ui, record))
