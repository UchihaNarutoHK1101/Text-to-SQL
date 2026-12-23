"""Đọc BIRD, chuẩn hóa, loại câu trùng và chia tập theo database."""

import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from text2sql.types import Example


class Splits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    val: list[str]
    grpo: list[str]  # Nằm trong train, giữ lại file database
    skipped: list[str] = []  # Không đủ chỗ giải nén
    smoke_ids: list[str] = []


def one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def question_key(question: str) -> str:
    return one_line(question).casefold().rstrip(" ?.!")


def load_bird(path: Path, split: str) -> list[Example]:
    """Đọc file JSON của BIRD. Với test, SQL chuẩn bị bỏ ngay khi đọc.

    Đáp án test chỉ được đọc trong `evaluate.py`.
    """
    examples = []
    for index, raw in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        examples.append(
            Example(
                id=f"{split}-{raw.get('question_id', index)}",
                db_id=raw["db_id"],
                question=one_line(raw["question"]),
                evidence=one_line(raw.get("evidence")),
                sql=None if split == "test" else raw["SQL"].strip().rstrip("; \n\t"),
                difficulty=raw.get("difficulty"),
            )
        )
    return examples


def find_duplicates(examples: Iterable[Example]) -> set[str]:
    """Id của các câu lặp lại câu trước: cùng database, câu hỏi và evidence."""
    seen, duplicates = set(), set()
    for example in examples:
        key = (example.db_id, question_key(example.question), example.evidence.casefold())
        if key in seen:
            duplicates.add(example.id)
        seen.add(key)
    return duplicates


def check_disjoint(**splits: Iterable[tuple[str, str]]) -> None:
    """Nhận các cặp (db_id, câu hỏi) của từng tập, báo lỗi nếu hai tập chung nhau."""
    seen = {
        name: ({db for db, _ in rows}, {question_key(q) for _, q in rows})
        for name, rows in ((n, list(r)) for n, r in splits.items())
    }
    names = list(seen)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            for kind, a, b in zip(("db_id", "câu hỏi"), seen[first], seen[second], strict=True):
                if common := a & b:
                    raise ValueError(
                        f"{first} và {second} chung {len(common)} {kind}: {sorted(common)[:3]}"
                    )


def choose_splits(
    counts: dict[str, int],
    sizes_gb: dict[str, float],
    *,
    seed: int,
    val_databases: int,
    val_fraction: float,
    val_max_db_gb: float,
    grpo_databases: int,
    grpo_max_db_gb: float,
    keep_max_gb: float,
) -> tuple[list[str], list[str]]:
    """Chọn database cho val và GRPO bằng seed, chỉ dựa vào số câu và dung lượng.

    Val: xáo trộn nhiều lần, lấy bộ đầu tiên có tổng số câu lệch mục tiêu không quá 5%.
    """
    rng = random.Random(seed)
    small = sorted(d for d in counts if sizes_gb[d] < val_max_db_gb)
    target = val_fraction * sum(counts.values())
    for _ in range(100_000):
        val = rng.sample(small, val_databases)
        in_range = abs(sum(counts[d] for d in val) - target) <= 0.05 * target
        if in_range and sum(sizes_gb[d] for d in val) <= keep_max_gb:
            break
    else:
        raise ValueError("Không chọn được bộ val thỏa điều kiện")
    room = keep_max_gb - sum(sizes_gb[d] for d in val)
    rest = sorted(d for d in counts if d not in val and sizes_gb[d] < grpo_max_db_gb)
    grpo = []
    for db in rng.sample(rest, len(rest)):
        if len(grpo) < grpo_databases and sizes_gb[db] <= room:
            grpo.append(db)
            room -= sizes_gb[db]
    return sorted(val), sorted(grpo)


def choose_smoke(examples: list[Example], count: int, seed: int) -> list[str]:
    ids = sorted(e.id for e in examples)
    return sorted(random.Random(seed).sample(ids, min(count, len(ids))))


def load_splits(path: Path) -> Splits:
    return Splits.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(path.name + ".tmp")
    with fresh.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    fresh.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def rows_without_answers(examples: Iterable[Example]) -> list[dict]:
    rows = [asdict(e) for e in examples]
    for row in rows:
        if row.pop("sql") is not None:
            raise ValueError("Tập test không được chứa SQL chuẩn")
    return rows


def count_by(rows: Iterable[dict], field: str) -> dict[str, int]:
    return dict(Counter(row[field] for row in rows).most_common())
