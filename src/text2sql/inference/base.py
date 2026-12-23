"""Interface chung cho mọi cách gọi model."""

from dataclasses import dataclass
from typing import Protocol

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Generation:
    text: str
    new_tokens: int
    seconds: float  # Thời gian của cả lô chia đều cho từng câu


class Generator(Protocol):
    def generate(self, batch: list[Messages]) -> list[Generation]: ...

    def describe(self) -> dict:
        """Thông tin ghi vào meta.json: model, GPU, phiên bản, VRAM đỉnh."""
        ...
