"""Doğrulanmış yayın kaydını paket içinden okur."""

import json
from dataclasses import dataclass
from importlib.resources import files

from .common import ToolkitError

LICENSE_URL = "https://bilge.gov.tr/license/"
PURPOSES = ("metin", "sohbet", "embedding", "çeviri", "araştırma")


@dataclass(frozen=True)
class GGUF:
    repo: str
    revision: str
    filename: str
    quantization: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/tree/{self.revision}"


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    repo: str | None
    parameters_b: float
    architecture: str
    gguf_architecture: str | None
    kind: str
    purposes: list[str]
    description: str
    license: str
    gated: bool
    online_backend: str | None
    official_format: str | None
    official_vram_gb: int
    recommended_vram_gb: int
    community: tuple[GGUF, ...] = ()

    @property
    def url(self) -> str | None:
        return f"https://huggingface.co/{self.repo}" if self.repo else None


def models() -> tuple[Model, ...]:
    catalog = json.loads(files("bilge_toolkit").joinpath("models.json").read_text(encoding="utf-8"))
    return tuple(Model(community=tuple(GGUF(**entry) for entry in item.pop("community", [])), **item)
                 for item in catalog)


def get_model(key: str) -> Model:
    for model in models():
        if key.casefold() in {model.key.casefold(), model.name.casefold()}:
            return model
    raise ToolkitError("Model adı bulunamadı. Geçerli adları görmek için bilge models çalıştırın.")
