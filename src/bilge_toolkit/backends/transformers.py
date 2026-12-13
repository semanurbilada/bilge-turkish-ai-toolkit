"""İsteğe bağlı yerel Sentence Transformers ve Transformers çalıştırıcıları."""

import contextlib
import json
import os
import time
from dataclasses import replace
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from threading import Thread

from ..catalog import get_model
from ..common import ResourceError, ToolkitError
from ..hardware import detect
from ..model_manager import Installed


def require_backend(backend: str) -> None:
    from importlib.util import find_spec

    extra = "embedding" if backend == "embedding" else "research"
    modules = ("torch", "sentence_transformers") if extra == "embedding" else ("torch", "transformers", "accelerate")
    if any(find_spec(module) is None for module in modules):
        raise ToolkitError(
            f"Bu işlem için isteğe bağlı {extra} ortamını kurun. "
            f"İzole Python ortamında python -m pip install .[{extra}] komutunu çalıştırın."
        )


@contextlib.contextmanager
def quiet_libraries():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    # Bazı Transformers sürümleri ağırlık yüklerken stderr.write çağırıyor.
    with contextlib.redirect_stderr(StringIO()):
        yield


CUDA_HELP = (
    "Bu Python ortamında torch.cuda.is_available() sonucu False. "
    "https://pytorch.org/get-started/locally/ sayfasından sürücünüze uygun CUDA paketini seçin."
)


def require_cuda() -> None:
    try:
        import torch
    except (ImportError, OSError):
        raise ToolkitError("PyTorch yüklenemedi. İzole ortamdaki CUDA paketini kontrol edin.") from None
    if not torch.cuda.is_available():
        raise ToolkitError(CUDA_HELP)
    if not torch.cuda.is_bf16_supported():
        raise ToolkitError("Seçilen CUDA cihazında PyTorch BF16 desteğini doğrulayamadı.")


def verify_device(model, expected: str, torch) -> None:
    if model.device.type != expected:
        raise ToolkitError(f"Seçilen cihaz {expected}, modelin yüklendiği cihaz {model.device}.")
    if expected == "cuda":
        torch.cuda.synchronize(model.device)


def backend_error(error: Exception, message: str) -> ToolkitError:
    if (isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError"
            or "out of memory" in str(error).lower() or "can't allocate memory" in str(error).lower()):
        return ResourceError("İşlem için yeterli RAM veya VRAM yok.")
    return ToolkitError(message)


def load(record: Installed, *, trust_code: bool, device: str | None = None):
    require_backend(record.backend)
    source = Path(record.path)
    if not source.is_dir():
        raise ToolkitError("Model ağırlık klasörü erişilemiyor.")
    embedding = record.backend == "embedding"
    if embedding and not trust_code:
        raise ToolkitError(
            "Embedding modeli özel Python kodu içeriyor. Sabit revizyondaki kodu inceleyip --trust-model-code ile onaylayın."
        )

    try:
        with quiet_libraries():
            import torch

            cuda = torch.cuda.is_available()
            if device is None:
                from ..recommendation import evaluate

                model = get_model(record.model)
                hardware = detect()
                if not cuda:
                    hardware = replace(hardware, gpus=())
                plan = evaluate(model, hardware, model.purposes[0], record.context,
                                file_size=record.size, local_snapshot=True)
                if not plan.fits:
                    hint = " " + CUDA_HELP if hardware.cuda and not cuda else ""
                    raise ResourceError(" ".join(plan.reasons) + hint)
                device = plan.device
            if device == "cuda":
                require_cuda()
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            if embedding:
                # Model kodu yalnızca incelenen yerel klasörden çözümlensin.
                for path in source.rglob("*.json"):
                    if path.stat().st_size > 32 * 1024**2:
                        continue
                    config = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(config, dict) and "--" in json.dumps(config.get("auto_map")):
                        raise ToolkitError("Embedding yapılandırması haricî bir kod deposuna başvuruyor.")
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(
                    str(source), device=device, trust_remote_code=True, local_files_only=True,
                    model_kwargs={"dtype": dtype, "use_safetensors": True},
                )
                model.max_seq_length = record.context
                verify_device(model, device, torch)
                return model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                str(source), dtype=dtype, device_map={"": device}, use_safetensors=True,
                local_files_only=True, trust_remote_code=False,
            )
            verify_device(model, device, torch)
            return model.eval(), tokenizer
    except ToolkitError:
        raise
    except Exception as error:
        raise backend_error(error,
            "Ağırlıklar yüklenemedi. Model revizyonunu, Python ortamını ve kullanılabilir belleği kontrol edin."
        ) from None


def embed(model, texts: list[str]):
    started = time.perf_counter()
    try:
        with quiet_libraries():
            values = model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                  batch_size=len(texts), convert_to_numpy=True)
    except Exception as error:
        raise backend_error(error, "Embedding üretilemedi. Model ve bağımlılık sürümlerini kontrol edin.") from None
    return values, time.perf_counter() - started


def choose_prompt(record: Installed, prompt: str, target: str = "en") -> str:
    if get_model(record.model).kind == "çeviri":
        language = "Turkish" if target == "tr" else "English"
        return f"Translate the following text into {language}. Return only the translation.\n\n{prompt}"
    return prompt


def generate(record: Installed, loaded, prompt: str, tokens: int, *, on_text=None, target: str = "en") -> dict:
    import torch
    from transformers import TextIteratorStreamer

    model, tokenizer = loaded
    started = time.perf_counter()
    supplied = choose_prompt(record, prompt, target)
    if get_model(record.model).kind == "çeviri":
        supplied = tokenizer.apply_chat_template(
            [{"role": "user", "content": supplied}], tokenize=False, add_generation_prompt=True,
        )
    try:
        inputs = tokenizer(supplied, return_tensors="pt").to(model.device)
    except Exception as error:
        raise backend_error(error, "Girdi modelin çalışma cihazında hazırlanamadı.") from None
    prepared = time.perf_counter()
    input_tokens = int(inputs.input_ids.shape[1])
    if input_tokens + tokens > record.context:
        raise ToolkitError("Girdi ve çıktı sınırı kurulumun bağlam uzunluğunu aşıyor.")
    first_token = last_token = None
    inference_s = None
    token_count = 0

    class MeasuredStreamer(TextIteratorStreamer):
        def put(self, value):
            nonlocal token_count, first_token, last_token
            if not self.next_tokens_are_prompt:
                last_token = time.perf_counter()
                token_count += int(value.numel())
                if first_token is None:
                    first_token = last_token
            super().put(value)

    streamer = MeasuredStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    failures = []

    def inference() -> None:
        nonlocal inference_s
        try:
            with torch.inference_mode():
                before = time.perf_counter()
                model.generate(
                    **inputs, max_new_tokens=tokens, do_sample=False, streamer=streamer,
                    pad_token_id=tokenizer.eos_token_id,
                )
                inference_s = time.perf_counter() - before
        except Exception as error:
            failures.append(backend_error(error, "Transformers metin üretimi sırasında hata verdi."))
            streamer.on_finalized_text("", stream_end=True)

    worker = Thread(target=inference)
    worker.start()
    parts = []
    for part in streamer:
        parts.append(part)
        if on_text and part:
            on_text(part)
    worker.join()
    ended = time.perf_counter()
    if failures:
        raise failures[0]
    duration = last_token - first_token if token_count > 1 else None
    return {
        "text": "".join(parts), "load_s": None, "ttft_s": first_token - started if first_token is not None else None,
        "input_tokens": input_tokens, "output_tokens": token_count, "generation_s": duration,
        "tokens_s": (token_count - 1) / duration if duration else None,
        "prompt_s": None, "input_prepare_s": prepared - started, "inference_s": inference_s,
        "wall_s": ended - started,
    }


def backend_version(backend: str) -> str:
    package = "sentence-transformers" if backend == "embedding" else "transformers"
    return f"{package} {version(package)} / PyTorch {version('torch')}"
