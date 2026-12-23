"""Cross-platform Local LLM engine (Apple Silicon MLX 4-bit + PyTorch CUDA/CPU) with SQLite cache.

Automatically selects the best hardware-matched local instruct model:
- Apple Silicon (M1/M2/M3 8 GB+ unified memory): native `mlx-lm` with
  `mlx-community/Qwen2.5-3B-Instruct-4bit` (~1.85 GB weights, fast Metal GPU inference).
- NVIDIA RTX 4060 8 GB / Colab GPU / CPU: HuggingFace `transformers` with
  `Qwen/Qwen2.5-3B-Instruct` (bf16/fp16 on CUDA, automatic fallback on CPU).

Every generation is cached in a persistent SQLite WAL database (`data/cache/llm_cache.sqlite`)
keyed by SHA-256 of `(backend, model_id, system_prompt, user_prompt, max_tokens, temperature)`,
so repeated questions, Streamlit reloads, and benchmark reruns return instantaneously.
"""

from __future__ import annotations

import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from semantic_skill_explorer.data.cache import DEFAULT_CACHE_DIR, PersistentLLMCache
from semantic_skill_explorer.models.hardware import detect_hardware

# Latest 2026 small multilingual instruct models fitting 8 GB Apple Silicon & RTX 4060 8 GB:
# Qwen3.5-4B (hybrid Gated DeltaNet + attention -> low KV-cache memory, 2.85 GB in MLX 4-bit).
# Note: Qwen4 is currently 35B-A3B MoE (~19 GB in 4-bit), exceeding 8 GB unified memory.
DEFAULT_MLX_LLM_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
DEFAULT_TORCH_LLM_MODEL = "Qwen/Qwen3.5-4B"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)

# Process-level singleton cache so Streamlit reruns never reload multi-GB LLM weights
_LOADED_LLM_POOL: dict[tuple[str, str], tuple[Any, Any]] = {}


def is_mlx_lm_available() -> bool:
    """Return True on Apple Silicon when `mlx_lm` is installed."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    try:
        import mlx_lm  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def detect_local_llm_backend(
    preferred_backend: Literal["auto", "mlx", "transformers"] = "auto",
) -> Literal["mlx", "transformers"]:
    """Resolve the optimal local LLM runtime for the active machine."""
    if preferred_backend == "mlx":
        if not is_mlx_lm_available():
            raise RuntimeError("`mlx-lm` is unavailable on this host (requires Apple Silicon + mlx-lm).")
        return "mlx"
    if preferred_backend == "transformers":
        return "transformers"
    if is_mlx_lm_available():
        return "mlx"
    return "transformers"


@dataclass
class LocalLLMGeneration:
    """Structured local LLM generation result with latency and cache telemetry."""

    text: str
    backend: str
    model_id: str
    latency_ms: float
    cache_hit: bool
    tokens_generated: int = 0


class LocalLLMEngine:
    """Hardware-aware local LLM runner with persistent SQLite response caching."""

    def __init__(
        self,
        model_id: str | None = None,
        preferred_backend: Literal["auto", "mlx", "transformers"] = "auto",
        mlx_model_id: str = DEFAULT_MLX_LLM_MODEL,
        torch_model_id: str = DEFAULT_TORCH_LLM_MODEL,
        cache_db_path: str | Path | None = f"{DEFAULT_CACHE_DIR}/llm_cache.sqlite",
        use_cache: bool = True,
        default_max_tokens: int = 320,
        default_temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> None:
        self.backend: Literal["mlx", "transformers"] = detect_local_llm_backend(preferred_backend)
        if model_id is not None and model_id.strip():
            self.model_id = model_id.strip()
        else:
            self.model_id = mlx_model_id if self.backend == "mlx" else torch_model_id
        self.use_cache = use_cache and cache_db_path is not None
        self.cache = PersistentLLMCache(cache_db_path) if self.use_cache and cache_db_path else None
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.enable_thinking = enable_thinking

    @property
    def backend_label(self) -> str:
        return f"local_{self.backend}:{self.model_id}"

    def _ensure_loaded(self) -> tuple[Any, Any]:
        pool_key = (self.backend, self.model_id)
        if pool_key in _LOADED_LLM_POOL:
            return _LOADED_LLM_POOL[pool_key]

        if self.backend == "mlx":
            import mlx_lm  # type: ignore

            model, tokenizer = mlx_lm.load(self.model_id)
            _LOADED_LLM_POOL[pool_key] = (model, tokenizer)
            return model, tokenizer

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hw = detect_hardware("auto")
        device = hw.selected_torch_device
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        torch_dtype = (
            torch.bfloat16
            if device == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if device in ("cuda", "mps") else torch.float32)
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
        )
        model.to(device)
        model.eval()
        _LOADED_LLM_POOL[pool_key] = (model, tokenizer)
        return model, tokenizer

    def _format_chat_prompt(self, tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return str(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.enable_thinking,
                    )
                )
            except TypeError:
                try:
                    return str(
                        tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:
                    pass
            except Exception:
                pass
        return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"

    @staticmethod
    def _clean_generated_text(raw_text: str) -> str:
        cleaned = _THINK_BLOCK_RE.sub("", str(raw_text or "")).strip()
        # Handle unclosed <think> block if generation hit max_tokens inside reasoning
        if cleaned.lower().startswith("<think>"):
            cleaned = re.sub(r"^<think>\s*", "", cleaned, flags=re.IGNORECASE).strip()
        return cleaned

    def _generate_uncached(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int]:
        model, tokenizer = self._ensure_loaded()
        prompt = self._format_chat_prompt(tokenizer, system_prompt, user_prompt)

        if self.backend == "mlx":
            import mlx_lm  # type: ignore
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            sampler = make_sampler(temp=float(temperature))
            output = mlx_lm.generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=int(max_tokens),
                sampler=sampler,
                verbose=False,
            )
            text = self._clean_generated_text(str(output))
            tok_count = len(tokenizer.encode(text)) if text else 0
            return text, tok_count

        import torch

        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3584)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)

        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        new_ids = out_ids[0][input_len:]
        text = self._clean_generated_text(str(tokenizer.decode(new_ids, skip_special_tokens=True)))
        return text, int(new_ids.shape[0])

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        bypass_cache: bool = False,
    ) -> LocalLLMGeneration:
        """Generate grounded text, returning immediately on SQLite cache hit."""
        resolved_max_tokens = int(max_tokens if max_tokens is not None else self.default_max_tokens)
        resolved_temp = float(temperature if temperature is not None else self.default_temperature)

        cache_key: str | None = None
        if self.cache is not None and not bypass_cache:
            cache_key = self.cache.make_key(
                backend=self.backend,
                model_id=self.model_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=resolved_max_tokens,
                temperature=resolved_temp,
            )
            t0 = perf_counter()
            cached = self.cache.get(cache_key)
            if cached is not None:
                return LocalLLMGeneration(
                    text=cached["response_text"],
                    backend=self.backend_label,
                    model_id=self.model_id,
                    latency_ms=round((perf_counter() - t0) * 1000.0, 3),
                    cache_hit=True,
                    tokens_generated=int(cached.get("tokens_generated", 0)),
                )

        start = perf_counter()
        text, tok_count = self._generate_uncached(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=resolved_max_tokens,
            temperature=resolved_temp,
        )
        elapsed_ms = round((perf_counter() - start) * 1000.0, 3)

        if self.cache is not None and cache_key is not None:
            self.cache.set(
                cache_key=cache_key,
                backend=self.backend,
                model_id=self.model_id,
                prompt_chars=len(system_prompt) + len(user_prompt),
                response_text=text,
                latency_ms=elapsed_ms,
                tokens_generated=tok_count,
            )

        return LocalLLMGeneration(
            text=text,
            backend=self.backend_label,
            model_id=self.model_id,
            latency_ms=elapsed_ms,
            cache_hit=False,
            tokens_generated=tok_count,
        )

    def cache_stats(self) -> dict[str, Any]:
        if self.cache is None:
            return {"enabled": False, "total_entries": 0}
        return {"enabled": True, **self.cache.stats()}
