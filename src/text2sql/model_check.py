"""Sinh thử một câu SQL để biết model và GPU chạy được."""

import time

from text2sql.config import ModelCheckConfig
from text2sql.paths import require_free_space, use_project_cache


def generate_once(config: ModelCheckConfig) -> dict[str, object]:
    require_free_space(config.download_gb)
    use_project_cache()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    model = AutoModelForCausalLM.from_pretrained(config.model, dtype="auto").to(device)

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": config.prompt}],
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    prompt_tokens = inputs["input_ids"].shape[1]

    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=config.max_new_tokens, do_sample=False)
    seconds = time.perf_counter() - started

    new_tokens = output[0][prompt_tokens:]
    return {
        "device": device,
        "text": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "new_tokens": len(new_tokens),
        "seconds": seconds,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None,
    }
