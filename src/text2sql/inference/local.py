"""Chạy model Hugging Face trên máy này, có thể kèm LoRA adapter."""

import os
import time
from pathlib import Path

from text2sql.config import RunConfig
from text2sql.guardrails import UnsafeError, Watchdog, limit_process, load_safety, wait_until_safe
from text2sql.inference.base import Generation, Messages
from text2sql.paths import use_project_cache
from text2sql.prompting import has_closed_sql


def disable_hub_kernels() -> None:
    """Không để transformers tự tải và chạy code tăng tốc từ Hub. Gọi trước khi import nó."""
    os.environ["USE_HUB_KERNELS"] = "NO"


def generation_config(config: RunConfig, eos_token_id: int | list[int], pad_token_id: int):
    """Thay hẳn cấu hình sinh đi kèm model, để không giá trị mặc định nào của nó lọt vào."""
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=config.do_sample,
        repetition_penalty=config.repetition_penalty,
        max_new_tokens=config.max_new_tokens,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )


def cached_revision(model: str) -> str | None:
    """Mã phiên bản của model trong cache, là tên thư mục snapshot."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def sql_block_stopper(tokenizer, prompt_length: int):
    """Dừng riêng từng câu trong lô khi câu đó đã đóng khối ```sql."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class SqlBlockClosed(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            texts = tokenizer.batch_decode(input_ids[:, prompt_length:], skip_special_tokens=True)
            done = [has_closed_sql(text) for text in texts]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([SqlBlockClosed()])


class LocalGenerator:
    def __init__(self, config: RunConfig):
        use_project_cache()
        disable_hub_kernels()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        safety = load_safety()
        wait_until_safe(safety, print)
        limit_process(safety)
        self.watchdog = Watchdog(safety)
        self.torch, self.config = torch, config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, padding_side="left")
        quantization = None
        if config.precision == "nf4":
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model,
            dtype=torch.bfloat16,
            quantization_config=quantization,
            device_map={"": 0},
        )
        if config.adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, config.adapter)
            # Gộp vào model gốc cho nhanh. Không gộp với nf4 vì mất độ chính xác
            if config.precision == "bf16":
                self.model = self.model.merge_and_unload(safe_merge=True)
        self.model.eval()
        defaults = self.model.generation_config
        self.model.generation_config = generation_config(
            config, defaults.eos_token_id, defaults.pad_token_id
        )

    def generate(self, batch: list[Messages]) -> list[Generation]:
        if reason := self.watchdog.check(time.monotonic()):
            raise UnsafeError(f"Dừng để máy không đơ: {reason}")
        torch = self.torch
        texts = [
            self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in batch
        ]
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        started = time.perf_counter()
        with torch.inference_mode():
            stopper = (
                sql_block_stopper(self.tokenizer, inputs["input_ids"].shape[1])
                if self.config.stop_after_sql
                else None
            )
            output = self.model.generate(**inputs, stopping_criteria=stopper)
        seconds = (time.perf_counter() - started) / len(batch)
        answers = output[:, inputs["input_ids"].shape[1] :]
        results = []
        for answer in answers:
            text = self.tokenizer.decode(answer, skip_special_tokens=True)
            count = int((answer != self.model.generation_config.pad_token_id).sum())
            results.append(Generation(text, count, seconds))
        return results

    def describe(self) -> dict:
        import transformers

        torch = self.torch
        return {
            "model": self.config.model,
            "model_revision": cached_revision(self.config.model),
            "adapter": self.config.adapter,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2),
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2),
        }
