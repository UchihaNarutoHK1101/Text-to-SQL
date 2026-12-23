"""Đếm token bằng tokenizer thật của model."""

from collections.abc import Callable
from dataclasses import dataclass

from text2sql.paths import use_project_cache


@dataclass(frozen=True)
class TokenCounter:
    text: Callable[[str], int]
    prompt: Callable[[list[dict[str, str]]], int]  # Kể cả chat template


def load_token_counter(model: str) -> TokenCounter:
    use_project_cache()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)

    def prompt(messages: list[dict[str, str]]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return TokenCounter(
        text=lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        prompt=prompt,
    )
