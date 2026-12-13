"""Komutların ortak hata ve veri dizini tanımları."""

from pathlib import Path

from platformdirs import user_data_path

GIB = 1024**3


class ToolkitError(Exception):
    """Terminalde kullanıcıya gösterilebilen hata."""


class ResourceError(ToolkitError):
    """İşlem için kullanılabilir bellek veya disk yetersiz."""


def data_dir() -> Path:
    return user_data_path("bilge-toolkit", appauthor=False)


def gib(value: int | None) -> str:
    return "ölçülemedi" if value is None else f"{value / GIB:.2f} GiB"
