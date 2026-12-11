"""Türkçe modeller için yerel kurulum ve ölçüm araçları."""

import os

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_DEBUG"] = "0"
os.environ["DO_NOT_TRACK"] = "1"

__version__ = "0.1.0"
