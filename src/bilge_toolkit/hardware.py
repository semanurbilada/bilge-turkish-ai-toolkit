"""Sistem kaynaklarını ve yerel uygulama kurulumlarını ölçer."""

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

from .common import data_dir


@dataclass(frozen=True)
class GPU:
    name: str
    total: int | None = None
    available: int | None = None


@dataclass(frozen=True)
class Hardware:
    system: str
    version: str
    architecture: str
    cpu: str | None
    physical_cores: int | None
    logical_cores: int | None
    ram_total: int
    ram_available: int
    gpus: tuple[GPU, ...]
    unified_memory: int | None
    cuda: bool | None
    metal: bool | None
    disk_available: int
    python: str
    apps: dict[str, str | None]

    @property
    def target_supported(self) -> bool:
        # Windows sürümüne parantez içinde yapı numarası da eklenir.
        major = self.version.strip().partition(" ")[0].partition(".")[0]
        if self.system == "Darwin":
            return self.architecture in {"arm64", "x86_64"} and major.isdigit() and int(major) >= 14
        if self.system == "Windows":
            return self.architecture.lower() in {"amd64", "x86_64", "x64"} and major in {"10", "11"}
        return False


def command_output(*args: str, timeout: int = 12) -> str:
    try:
        completed = subprocess.run(args, capture_output=True, timeout=timeout, check=True)
        return completed.stdout.decode("utf-8-sig", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def volume_directory(path: Path) -> Path:
    path = path.expanduser().absolute()
    while not path.exists() and path.parent != path:
        path = path.parent
    return path if path.is_dir() else path.parent


def application_paths(system: str) -> dict[str, str | None]:
    candidates: dict[str, list[Path]] = {name: [] for name in ("Ollama", "Chatbox AI", "LM Studio", "lms")}
    if system == "Darwin":
        for folder in (Path("/Applications"), Path.home() / "Applications"):
            candidates["Ollama"].append(folder / "Ollama.app/Contents/Resources/ollama")
            candidates["Chatbox AI"].append(folder / "Chatbox.app")
            candidates["LM Studio"].append(folder / "LM Studio.app")
        candidates["lms"].append(Path.home() / ".lmstudio/bin/lms")
    if system == "Windows":
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
        program = Path(os.environ.get("ProgramFiles") or "C:/Program Files")
        for folder in (local / "Programs", local, program):
            candidates["Ollama"].append(folder / "Ollama/ollama.exe")
            candidates["Chatbox AI"].append(folder / "Chatbox/Chatbox.exe")
            candidates["LM Studio"].append(folder / "LM Studio/LM Studio.exe")
        candidates["lms"].append(Path.home() / ".lmstudio/bin/lms.exe")
    binaries = {"Ollama": "ollama", "Chatbox AI": "chatbox", "LM Studio": "lmstudio", "lms": "lms"}
    return {
        name: shutil.which(binaries[name]) or next((str(path) for path in paths if path.exists()), None)
        for name, paths in candidates.items()
    }


def nvidia_gpus() -> tuple[GPU, ...]:
    output = command_output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    )
    devices = []
    for line in output.splitlines():
        fields = line.rsplit(",", 2)
        if len(fields) == 3:
            name, total, free = (field.strip() for field in fields)
            devices.append(GPU(name, int(total) * 1024**2 if total.isdecimal() else None,
                               int(free) * 1024**2 if free.isdecimal() else None))
    return tuple(devices)


def windows_info() -> tuple[str | None, tuple[GPU, ...]]:
    output = command_output(
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "$old=[Console]::OutputEncoding; try { [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "@{cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); "
        "gpu=@(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name)} "
        "| ConvertTo-Json -Compress } finally { [Console]::OutputEncoding=$old }",
    )
    try:
        payload = json.loads(output)
        return payload.get("cpu"), tuple(GPU(name) for name in payload.get("gpu", []) if name)
    except (TypeError, ValueError, AttributeError):
        return None, ()


def mac_gpus() -> tuple[GPU, ...]:
    try:
        payload = json.loads(command_output("system_profiler", "SPDisplaysDataType", "-json"))
        return tuple(
            GPU(device.get("sppci_model") or device["_name"])
            for device in payload.get("SPDisplaysDataType", [])
            if device.get("sppci_model") or device.get("_name")
        )
    except (TypeError, ValueError, AttributeError):
        return ()


def detect(disk_path: Path | None = None) -> Hardware:
    system = platform.system()
    machine = platform.machine().lower()
    version = platform.release()
    cpu = platform.processor() or None
    gpus = nvidia_gpus()
    cuda = True if gpus else None
    metal = None
    shared = False
    if system == "Darwin":
        shared = command_output("sysctl", "-n", "hw.optional.arm64") == "1" or machine == "arm64"
        machine = "arm64" if shared else machine
        version = platform.mac_ver()[0]
        cpu = command_output("sysctl", "-n", "machdep.cpu.brand_string") or cpu
        gpus = mac_gpus()
        metal = True if shared else None
        cuda = False
    elif system == "Windows":
        machine = (os.environ.get("PROCESSOR_ARCHITEW6432") or machine).lower()
        windows_cpu, other_devices = windows_info()
        cpu = windows_cpu or cpu
        gpus += tuple(device for device in other_devices
                      if not (cuda and "nvidia" in device.name.lower()))
        version = f"{platform.release()} ({platform.version()})"
    elif system == "Linux" and (not cpu or cpu.lower() == machine):
        try:
            cpu = next(line.partition(":")[2].strip() for line in
                       Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
        except (OSError, StopIteration):
            pass
    if machine in {"amd64", "x64"}:
        machine = "x86_64"
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage(volume_directory(disk_path or data_dir()))
    return Hardware(
        system, version, machine, cpu, psutil.cpu_count(logical=False), psutil.cpu_count(),
        ram.total, ram.available, gpus, ram.total if shared else None, cuda, metal,
        disk.free, f"{platform.python_version()} ({sys.executable})", application_paths(system),
    )
