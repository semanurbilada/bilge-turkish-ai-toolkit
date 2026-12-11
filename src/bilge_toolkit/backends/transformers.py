"""İsteğe bağlı yerel Sentence Transformers ve Transformers çalıştırıcıları."""

import contextlib
import json
import os
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from threading import Thread

from ..catalog import get_model
from ..common import ToolkitError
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
    with contextlib.redirect_stderr(None):
        yield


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

            if device is None or (device == "cuda" and not torch.cuda.is_available()):
                from ..recommendation import evaluate

                model = get_model(record.model)
                hardware = detect()
                if not torch.cuda.is_available():
                    hardware = replace(hardware, gpus=())
                plan = evaluate(model, hardware, model.purposes[0], record.context,
                                file_size=record.size, local_snapshot=True)
                if not plan.fits:
                    raise ToolkitError(" ".join(plan.reasons))
                device = plan.device
            if device == "cuda" and not torch.cuda.is_available():
                raise ToolkitError(
                    "Bu PyTorch kurulumunda CUDA etkin değil. Uyumlu bir CUDA paketi gerekli."
                )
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
                return model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                str(source), dtype=dtype, device_map={"": device}, use_safetensors=True,
                local_files_only=True, trust_remote_code=False,
            )
            return model.eval(), tokenizer
    except ToolkitError:
        raise
    except Exception:
        raise ToolkitError(
            "Ağırlıklar yüklenemedi. Model revizyonunu, Python ortamını ve kullanılabilir belleği kontrol edin."
        ) from None


def embed(model, texts: list[str]):
    started = time.perf_counter()
    with quiet_libraries():
        values = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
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
    supplied = choose_prompt(record, prompt, target)
    if get_model(record.model).kind == "çeviri":
        supplied = tokenizer.apply_chat_template(
            [{"role": "user", "content": supplied}], tokenize=False, add_generation_prompt=True,
        )
    started = time.perf_counter()
    inputs = tokenizer(supplied, return_tensors="pt").to(model.device)
    if inputs.input_ids.shape[1] + tokens > record.context:
        raise ToolkitError("Girdi ve çıktı sınırı kurulumun bağlam uzunluğunu aşıyor.")
    prompt_s = None
    first_token = None
    next_token_start = None
    token_count = 0

    class MeasuredStreamer(TextIteratorStreamer):
        def put(self, value):
            nonlocal token_count, prompt_s, first_token, next_token_start
            now = time.perf_counter()
            if self.next_tokens_are_prompt:
                prompt_s = now - started
            else:
                token_count += int(value.numel())
                if first_token is None:
                    first_token = now - started
                    next_token_start = now
            super().put(value)

    streamer = MeasuredStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    failures = []

    def inference() -> None:
        try:
            with torch.inference_mode():
                model.generate(
                    **inputs, max_new_tokens=tokens, do_sample=False, streamer=streamer,
                    pad_token_id=tokenizer.eos_token_id,
                )
        except Exception:
            failures.append(True)
            streamer.end()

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
        raise ToolkitError("Transformers metin üretimi sırasında hata verdi.")
    # Prompt hazırlığı ve ilk model geçişi birbirinden ölçülemiyorsa toplam prompt süresi bilinmiyor.
    return {
        "text": "".join(parts), "load_s": None, "ttft_s": first_token,
        "tokens_s": (token_count - 1) / (ended - next_token_start) if token_count > 1 and next_token_start else None,
        "prompt_s": None, "input_prepare_s": prompt_s, "inference_s": ended - started,
        "wall_s": ended - started,
    }


def backend_version(backend: str) -> str:
    package = "sentence-transformers" if backend == "embedding" else "transformers"
    return f"{package} {version(package)} / PyTorch {version('torch')}"
