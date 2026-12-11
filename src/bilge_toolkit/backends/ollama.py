"""Ollama komutlarını ve yalnızca yerel adrese bağlanan API istemcisini içerir."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ..common import ToolkitError
from ..model_manager import Installed

HOST = "http://127.0.0.1:11434"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def request(route: str, payload: dict | None = None, timeout: int = 5):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    try:
        return OPENER.open(Request(HOST + route, data=body, headers=headers), timeout=timeout)
    except (OSError, URLError):
        raise ToolkitError("Yerel Ollama API’sine erişilemedi veya istek başarısız oldu.") from None


def read(route: str) -> dict:
    try:
        with request(route) as response:
            return json.load(response)
    except (ValueError, OSError):
        raise ToolkitError("Yerel Ollama API’si geçerli yanıt vermedi.") from None


def environment() -> dict[str, str]:
    return {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NO_CLOUD": "1"}


def version() -> str:
    value = read("/api/version").get("version")
    if not isinstance(value, str) or not value:
        raise ToolkitError("Yerel Ollama sürümü doğrulanamadı.")
    return value


def ensure_server(binary: str) -> None:
    try:
        version()
        return
    except ToolkitError:
        pass
    options = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    try:
        process = subprocess.Popen(
            [binary, "serve"], env=environment(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options,
        )
    except OSError:
        raise ToolkitError("Ollama başlatılamadı. Uygulamayı açıp yeniden deneyin.") from None
    for _ in range(40):
        try:
            version()
            return
        except ToolkitError:
            if process.poll() is not None:
                break
            time.sleep(0.25)
    raise ToolkitError("Ollama yanıt vermiyor. Uygulamayı açın ve 11434 numaralı yerel bağlantıyı kontrol edin.")


def import_gguf(binary: str, record: Installed) -> None:
    name = record.name + ":latest"
    if name in {item.get("name") for item in read("/api/tags").get("models", [])}:
        return
    if any(character in record.path for character in ('"', "\r", "\n")):
        raise ToolkitError("GGUF dosyasının yolunda tırnak veya satır sonu bulunamaz.")
    with tempfile.TemporaryDirectory() as temporary:
        modelfile = Path(temporary) / "Modelfile"
        source = Path(record.path).as_posix()
        modelfile.write_text(f'FROM "{source}"\nPARAMETER num_ctx {record.context}\n', encoding="utf-8")
        try:
            subprocess.run(
                [binary, "create", record.name, "-f", str(modelfile)],
                env=environment(), capture_output=True, check=True, timeout=3600,
            )
        except (OSError, subprocess.SubprocessError):
            raise ToolkitError(
                "GGUF Ollama’ya aktarılamadı. Dosya bütünlüğünü, boş diski ve Ollama sürümünü kontrol edin."
            ) from None


def unload(name: str) -> None:
    with request("/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout=30):
        pass


def generate(record: Installed, prompt: str, tokens: int, *, on_text=None, raw: bool = False) -> dict:
    payload = {
        "model": record.name, "prompt": prompt, "stream": True, "raw": raw,
        "options": {"num_ctx": record.context, "num_predict": tokens, "temperature": 0, "seed": 42},
        "keep_alive": "5m",
    }
    started = time.perf_counter()
    first_token = None
    parts: list[str] = []
    tail = None
    try:
        with request("/api/generate", payload, timeout=300) as response:
            for line in response:
                event = json.loads(line)
                if event.get("error"):
                    raise ToolkitError("Ollama model çalıştırma isteğini tamamlayamadı.")
                fragment = event.get("response", "")
                if (fragment or event.get("thinking")) and first_token is None:
                    first_token = time.perf_counter() - started
                if fragment:
                    parts.append(fragment)
                    if on_text:
                        on_text(fragment)
                if event.get("done"):
                    tail = event
                    break
    except (OSError, ValueError, TypeError):
        raise ToolkitError("Ollama’nın akış yanıtı kesildi veya okunamadı.") from None
    if tail is None:
        raise ToolkitError("Ollama akışı bitiş ölçümlerini göndermeden kapandı.")

    def seconds(key: str) -> float | None:
        value = tail.get(key)
        return value / 10**9 if isinstance(value, (int, float)) else None

    token_time = seconds("eval_duration")
    tokens_generated = tail.get("eval_count")
    return {
        "text": "".join(parts), "load_s": seconds("load_duration"), "ttft_s": first_token,
        "tokens_s": tokens_generated / token_time if tokens_generated is not None and token_time else None,
        "prompt_s": seconds("prompt_eval_duration"), "inference_s": seconds("total_duration"),
        "wall_s": time.perf_counter() - started,
    }


def allocated_vram(name: str, *, unified: bool) -> int | None:
    if unified:
        return None
    for model in read("/api/ps").get("models", []):
        if model.get("name") in {name, name + ":latest"}:
            size = model.get("size_vram")
            return size if isinstance(size, int) else None
    return None
