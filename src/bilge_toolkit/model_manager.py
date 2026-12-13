"""Ağırlıkları sabit bir revizyondan edinir ve yerel dosyaları doğrular."""

import hashlib
import json
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .catalog import GGUF, Model
from .common import ToolkitError, data_dir

HF_ENDPOINT = "https://huggingface.co"
SHA256 = re.compile(r"[a-f0-9]{64}")
REVISION = re.compile(r"[a-f0-9]{40}")
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
ALLOWED_SUFFIXES = {".safetensors", ".json", ".txt", ".md", ".py", ".model", ".jinja"}
GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0",
              9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
              14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              32: "BF16"}


@dataclass(frozen=True)
class Artifact:
    path: Path
    size: int
    sha256: str
    revision: str | None
    quantization: str
    source: str


@dataclass(frozen=True)
class Installed:
    name: str
    model: str
    backend: str
    path: str
    context: int
    size: int
    sha256: str
    revision: str | None
    quantization: str
    source: str


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_checksum(actual: str, expected: str | None) -> None:
    if expected is not None and (not SHA256.fullmatch(expected.lower()) or actual != expected.lower()):
        raise ToolkitError("SHA-256 özeti beklenen değerle eşleşmedi.")


def asset_path(path: Path) -> Path:
    try:
        return path.expanduser().resolve(strict=True)
    except OSError:
        raise ToolkitError("Model dosyası veya klasörü bulunamadı.") from None


class GGUFReader:
    """GGUF başlığındaki mimariyi, nicemlemeyi ve parçalı dosya bilgisini okur."""

    SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, stream: BinaryIO, size: int):
        self.stream = stream
        self.limit = min(size, 256 * 1024**2)

    def transfer(self, size: int, read: bool = True) -> bytes:
        if self.stream.tell() + size > self.limit:
            raise ValueError
        if not read:
            self.stream.seek(size, 1)
            return b""
        value = self.stream.read(size)
        if len(value) != size:
            raise ValueError
        return value

    def scalar(self, layout: str):
        return struct.unpack("<" + layout, self.transfer(struct.calcsize("<" + layout)))[0]

    def string(self, read: bool = True) -> str | None:
        data = self.transfer(self.scalar("Q"), read)
        return data.decode("utf-8") if read else None

    def value(self, kind: int, keep: bool):
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            element, count = self.scalar("I"), self.scalar("Q")
            if element in self.SCALARS:
                self.transfer(struct.calcsize("<" + self.SCALARS[element]) * count, False)
            elif element == 8 and count <= 1_000_000:
                for _ in range(count):
                    self.string(False)
            else:
                raise ValueError
            return None
        return self.scalar(self.SCALARS[kind])

    def metadata(self) -> dict:
        if self.transfer(4) != b"GGUF" or self.scalar("I") not in {2, 3}:
            raise ValueError
        tensors, entries = self.scalar("Q"), self.scalar("Q")
        if not 0 < tensors <= 1_000_000 or entries > 100_000:
            raise ValueError
        result = {}
        wanted = {"general.architecture", "general.file_type", "split.count", "tokenizer.ggml.pre",
                  "llama.attention.causal", "llama.pooling_type", "llama.embedding_length"}
        for _ in range(entries):
            key, kind = self.string(), self.scalar("I")
            value = self.value(kind, key in wanted)
            if key in wanted:
                result[key] = value
        return result


def inspect_gguf(path: Path, model: Model, *, pre: str | None = None) -> tuple[Path, int, str]:
    path = asset_path(path)
    if not path.is_file() or path.suffix.lower() != ".gguf" or not model.gguf_architecture:
        raise ToolkitError("Bu model için uyumlu bir GGUF dosyası gerekli.")
    size = path.stat().st_size
    try:
        with path.open("rb") as stream:
            metadata = GGUFReader(stream, size).metadata()
            if stream.tell() + 32 >= size:
                raise ValueError
    except (OSError, ValueError, KeyError, struct.error):
        raise ToolkitError("GGUF başlığı geçersiz veya dosya eksik.") from None
    if metadata.get("general.architecture") != model.gguf_architecture:
        raise ToolkitError(f"GGUF mimarisi {model.architecture} model kaydıyla uyuşmuyor.")
    if model.kind == "embedding" and (metadata.get("llama.attention.causal") is not False
            or metadata.get("llama.pooling_type") != 1 or metadata.get("llama.embedding_length") != 2048):
        raise ToolkitError("GGUF, çift yönlü Bilge-embedding-1B kodlayıcısıyla uyuşmuyor.")
    if metadata.get("split.count", 1) != 1:
        raise ToolkitError("Bu sürüm tek dosyalı GGUF içe aktarımını destekliyor.")
    if pre and metadata.get("tokenizer.ggml.pre") != pre:
        raise ToolkitError("GGUF metin kodlayıcısı katalogla uyuşmuyor.")
    return path, size, GGUF_TYPES.get(metadata.get("general.file_type"), "belirlenemedi")


def local_gguf(path: Path, model: Model, expected: str | None, shared: bool) -> Artifact:
    path, size, quantization = inspect_gguf(path, model)
    checksum = digest(path)
    validate_checksum(checksum, expected)
    return Artifact(path, size, checksum, None, quantization, "kurumsal GGUF" if shared else "yerel GGUF")


def cache_dir() -> Path:
    return data_dir() / "hf"


def download_gguf(model: Model, entry: GGUF, notify, *, cached: bool = False) -> Artifact:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars, logging

    if (entry not in model.community or not REVISION.fullmatch(entry.revision)
            or not SHA256.fullmatch(entry.sha256) or not SAFE_NAME.fullmatch(entry.filename)
            or "/" in entry.filename or entry.filename.startswith(".")):
        raise ToolkitError("Sabit GGUF kaydı doğrulanamadı.")
    disable_progress_bars()
    # Hub'ın açık dosyalarda da İngilizce token önerisi yazmasını önle.
    level = logging.get_verbosity()
    logging.set_verbosity_error()
    root = cache_dir() / entry.revision
    notify(f"{'Önbellek' if cached else 'Hesapsız indirme'} ve bütünlük denetimi • {entry.filename}")
    try:
        # local_dir ile Windows'ta da gerçek .gguf adını ve tek indirme kopyasını koru.
        path = root / entry.filename if cached else Path(hf_hub_download(
            entry.repo, entry.filename, revision=entry.revision, local_dir=root,
            token=False, endpoint=HF_ENDPOINT,
        ))
    except Exception:
        raise ToolkitError(
            f"GGUF indirilemedi. Ağ bağlantısını ve boş diski denetleyip tekrar deneyin. {entry.url}"
        ) from None
    finally:
        logging.set_verbosity(level)
    if (path.resolve() != root.resolve() / entry.filename or path.stat().st_size != entry.size):
        raise ToolkitError("GGUF dosyasının konumu veya boyutu sabit kayıtla uyuşmuyor.")
    path, size, quantization = inspect_gguf(path, model, pre="llama-bpe")
    if quantization != entry.quantization:
        raise ToolkitError("GGUF nicemlemesi katalogla uyuşmuyor.")
    validate_checksum(digest(path), entry.sha256)
    return Artifact(path, size, entry.sha256, entry.revision, quantization, f"Topluluk • {entry.repo}")


def snapshot_summary(directory: Path) -> tuple[int, list[Path]]:
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ToolkitError("Model klasöründe config.json bulunamadı.")
    files = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES)
    tensors = [path for path in files if path.suffix == ".safetensors"]
    if not tensors:
        raise ToolkitError("Model klasöründe Safetensors ağırlıkları bulunamadı.")
    return sum(path.stat().st_size for path in tensors), files


def snapshot_artifact(
    directory: Path, *, shared: bool = False, revision: str | None = None,
    expected: str | None = None, remote_hashes: dict[str, str] | None = None,
) -> Artifact:
    size, files = snapshot_summary(directory)
    combined = hashlib.sha256()
    for path in files:
        relative = path.relative_to(directory).as_posix()
        checksum = digest(path)
        validate_checksum(checksum, (remote_hashes or {}).get(relative))
        combined.update(f"{checksum}  {relative}\n".encode("utf-8"))
    checksum = combined.hexdigest()
    validate_checksum(checksum, expected)
    source = "resmî Hugging Face" if revision else ("kurumsal klasör" if shared else "yerel klasör")
    return Artifact(directory, size, checksum, revision, "BF16 (resmî)" if revision else "belirlenemedi", source)


def download(model: Model, token: str | bool, verify_size, progress, *, revision: str | None = None) -> Artifact:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import disable_progress_bars

    if not model.repo or not model.repo.startswith("BILGEM-AI/"):
        raise ToolkitError("Bu model için doğrulanmış çevrimiçi kaynak yok.")
    disable_progress_bars()
    hub = HfApi(endpoint=HF_ENDPOINT)
    try:
        info = hub.model_info(model.repo, token=token, revision=revision, files_metadata=True, timeout=30)
    except Exception:
        raise ToolkitError(f"Depo erişilemedi. Ağ bağlantısını ve erişim iznini kontrol edin. {model.url}") from None
    if info.id != model.repo or not REVISION.fullmatch(info.sha or "") or (revision and revision != info.sha):
        raise ToolkitError("Hugging Face model kimliği veya revizyonu doğrulanamadı.")

    assets = [
        item for item in (info.siblings or [])
        if SAFE_NAME.fullmatch(item.rfilename)
        and not any(part.startswith(".") for part in item.rfilename.split("/"))
        and Path(item.rfilename).suffix.lower() in ALLOWED_SUFFIXES
    ]
    weights = [item for item in assets if item.rfilename.endswith(".safetensors")]
    if not weights or any(not item.size for item in weights):
        raise ToolkitError(f"Ağırlık listesi alınamadı. Hesabınızla model koşullarını kabul edin. {model.url}")
    size = sum(item.size or 0 for item in assets)
    verify_size(size)
    root = cache_dir()
    progress(f"Sabit model revizyonu {info.sha}. İndirme ve bütünlük denetimi sürüyor.")
    try:
        path = Path(snapshot_download(
            model.repo, revision=info.sha, token=token, cache_dir=root, endpoint=HF_ENDPOINT,
            allow_patterns=[item.rfilename for item in assets],
        ))
    except Exception:
        raise ToolkitError(
            f"Model indirilemedi. Bağlantıyı, boş diski ve hesabınızın erişimini kontrol edin. {model.url}"
        ) from None
    if path.name != info.sha or not path.resolve().is_relative_to(root.resolve()):
        raise ToolkitError("İndirilen klasör beklenen önbellek ve revizyonla uyuşmuyor.")
    expected_files = {item.rfilename for item in assets}
    _, found = snapshot_summary(path)
    if {file.relative_to(path).as_posix() for file in found} != expected_files:
        raise ToolkitError("İndirilen klasörün dosya listesi sabit revizyonla uyuşmuyor.")
    for item in assets:
        file = path / item.rfilename
        if item.size is not None and file.stat().st_size != item.size:
            raise ToolkitError("İndirilen dosya boyutu Hugging Face kaydıyla uyuşmuyor.")
        if not item.lfs and file.suffix in {".py", ".json"}:
            blob = getattr(item, "blob_id", None)
            if not blob and file.suffix == ".py":
                raise ToolkitError("Özel kod için doğrulanabilir Git özeti yok.")
            if blob:
                # Git, LFS dışındaki dosyalarda başlığı da nesne özetine katar.
                header = f"blob {file.stat().st_size}\0".encode()
                if hashlib.sha1(header + file.read_bytes()).hexdigest() != blob:
                    raise ToolkitError("İndirilen kod veya yapılandırma Git revizyonuyla uyuşmuyor.")
    hashes = {item.rfilename: item.lfs.sha256 for item in assets if item.lfs and item.lfs.sha256}
    if any(item.rfilename not in hashes for item in weights):
        raise ToolkitError("Ağırlıklar için SHA-256 bilgisi eksik.")
    return snapshot_artifact(path, revision=info.sha, remote_hashes=hashes)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        except Exception:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def installed_models() -> list[Installed]:
    folder = data_dir() / "models"
    records = []
    for path in sorted(folder.glob("*.json")):
        try:
            records.append(Installed(**json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, TypeError):
            raise ToolkitError(f"Model kurulum kaydı okunamadı. {path.name}") from None
    return records


def choose_installed(name: str | None, quantization: str | None = None) -> Installed:
    records = installed_models()
    selected = [item for item in records if (name is None or name.casefold() in
                {item.name.casefold(), item.model.casefold()})
                and (not quantization or item.quantization.casefold() == quantization.casefold())]
    if len(selected) == 1:
        return selected[0]
    choices = ", ".join(item.name for item in records)
    if choices:
        raise ToolkitError(f"Bir kurulum adı seçin. Mevcut kurulumlar {choices}.")
    raise ToolkitError("Kayıtlı model yok. Önce bilge setup çalıştırın.")
