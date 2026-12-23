"""Kiểu dữ liệu dùng chung."""

from dataclasses import dataclass, field
from typing import Literal

Status = Literal["ok", "empty", "error", "timeout", "blocked"]


@dataclass(frozen=True)
class ExecutionResult:
    status: Status
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0


@dataclass(frozen=True)
class Example:
    id: str
    db_id: str
    question: str
    evidence: str
    sql: str | None = None  # Luôn là None với test
    difficulty: str | None = None
