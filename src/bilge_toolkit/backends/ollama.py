"""Ollama komutlarını ve yalnızca yerel adrese bağlanan API istemcisini içerir."""

import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ..common import ResourceError, ToolkitError
from ..model_manager import Installed

HOST = "http://127.0.0.1:11434"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def fail(message: str) -> None:
    message = message.casefold()
    if any(term in message for term in ("out of memory", "requires more", "insufficient memory", "allocate memory")):
        raise ResourceError("Ollama için bellek yetersiz. Bağlamı küçültün veya daha küçük bir GGUF seçin.")
    if "pre-tokenizer" in message:
        raise ToolkitError("Ollama bu GGUF dosyasının metin kodlayıcısını desteklemiyor. Uyumlu sürümü kontrol edin.")
    raise ToolkitError("Ollama isteği başarısız oldu. Model kaydını, Ollama sürümünü ve kullanılabilir belleği kontrol edin.")


def request(route: str, payload: dict | None = None, timeout: int = 5):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    try:
        return OPENER.open(Request(HOST + route, data=body, headers=headers), timeout=timeout)
    except HTTPError as error:
        with error:
            fail(error.read(4096).decode("utf-8", errors="replace"))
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


def verify_import(record: Installed) -> None:
    with request("/api/show", {"model": record.name}, timeout=30) as response:
        modelfile = json.load(response).get("modelfile", "")
    if not any(line.startswith("FROM ") and line.rstrip('"').endswith("sha256-" + record.sha256)
               for line in modelfile.splitlines()):
        raise ToolkitError("Ollama kaydındaki model dosyası doğrulanan SHA-256 ile eşleşmedi.")


def import_gguf(binary: str, record: Installed) -> None:
    name = record.name + ":latest"
    if name in {item.get("name") for item in read("/api/tags").get("models", [])}:
        verify_import(record)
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
    verify_import(record)


def unload(name: str) -> None:
    with request("/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout=30):
        pass


def seconds(data: dict, key: str) -> float | None:
    value = data.get(key)
    return value / 10**9 if isinstance(value, (int, float)) else None


def embed(record: Installed, texts: list[str]) -> dict:
    payload = {
        "model": record.name, "input": texts, "truncate": False,
        "options": {"num_ctx": record.context, "use_mmap": True},
    }
    started = time.perf_counter()
    with request("/api/embed", payload, timeout=300) as response:
        data = json.load(response)
    elapsed = time.perf_counter() - started
    vectors = data.get("embeddings")
    if (not isinstance(vectors, list) or len(vectors) != len(texts)
            or any(not isinstance(row, list) or len(row) != 2048 or not any(row)
                   or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in row) for row in vectors)):
        raise ToolkitError("Ollama, Bilge-embedding-1B için geçerli 2048 boyutlu vektörler üretmedi.")
    return {"vectors": vectors, "wall_s": elapsed, "input_tokens": data.get("prompt_eval_count"),
            "load_s": seconds(data, "load_duration"), "inference_s": seconds(data, "total_duration")}


def generate(record: Installed, prompt: str, tokens: int, *, on_text=None, raw: bool = False) -> dict:
    payload = {
        "model": record.name, "prompt": prompt, "stream": True, "raw": raw,
        "options": {"num_ctx": record.context, "num_predict": tokens, "temperature": 0, "seed": 42,
                    "num_batch": 64, "use_mmap": True},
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
                    fail(str(event["error"]))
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

    token_time = seconds(tail, "eval_duration")
    tokens_generated = tail.get("eval_count")
    return {
        "text": "".join(parts), "load_s": seconds(tail, "load_duration"), "ttft_s": first_token,
        "input_tokens": tail.get("prompt_eval_count"), "output_tokens": tokens_generated,
        "generation_s": token_time, "cached_tokens": tail.get("prompt_eval_cached_count"),
        "tokens_s": tokens_generated / token_time if tokens_generated is not None and token_time else None,
        "prompt_s": seconds(tail, "prompt_eval_duration"), "inference_s": seconds(tail, "total_duration"),
        "wall_s": time.perf_counter() - started,
    }


def placement(name: str) -> dict:
    """Ollama'nın raporladığı bellek dağılımını verir. GPU yük yüzdesi değildir."""
    try:
        for model in read("/api/ps").get("models", []):
            if model.get("name") in {name, name + ":latest"}:
                total, gpu = model.get("size"), model.get("size_vram")
                if isinstance(total, int) and isinstance(gpu, int) and total > 0 and 0 <= gpu <= total:
                    device = "CPU" if gpu == 0 else "GPU" if gpu == total else "CPU + GPU"
                    return {"cihaz": device, "gpu_oranı": gpu / total}
    except ToolkitError:
        pass
    return {"cihaz": None, "gpu_oranı": None}


def allocated_vram(name: str, *, unified: bool) -> int | None:
    if unified:
        return None
    for model in read("/api/ps").get("models", []):
        if model.get("name") in {name, name + ":latest"}:
            size = model.get("size_vram")
            return size if isinstance(size, int) else None
    return None
