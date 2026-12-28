"""Từ câu hỏi tới SQL: rút gọn schema, tạo prompt, gọi model, ghi dự đoán."""

import time
from collections.abc import Callable
from pathlib import Path

from text2sql.config import DataConfig, RunConfig, SftConfig
from text2sql.dataset import read_jsonl
from text2sql.inference.base import Generator
from text2sql.prepare import Workspace, load_schema
from text2sql.prompting import build_messages, extract_sql
from text2sql.runs import (
    append_prediction,
    create_run,
    read_json,
    read_lines,
    write_json,
    write_run,
)
from text2sql.schema import fit_schema, keep_details, line_counter
from text2sql.tokens import TokenCounter

QUESTION_FIELDS = ("id", "db_id", "question", "evidence")


def load_questions(space: Workspace, split: str) -> list[dict]:
    """Chỉ lấy các trường model được phép thấy, bỏ SQL chuẩn ngay khi đọc."""
    if split not in ("val", "smoke"):
        raise ValueError(f"Chưa được chạy trên {split}: test chỉ mở ở Phase 7")
    rows = read_jsonl(space.processed / f"{split}.jsonl")
    return [{field: row[field] for field in QUESTION_FIELDS} for row in rows]


def fit_schemas(
    questions: list[dict],
    space: Workspace,
    data: DataConfig,
    config: RunConfig | SftConfig,
    tokens: TokenCounter,
) -> list[str]:
    """Phần schema đã rút gọn của từng câu hỏi, cùng thứ tự với `questions`."""
    counter, schemas, texts = line_counter(tokens.text), {}, []
    for question in questions:
        db_id = question["db_id"]
        if db_id not in schemas:
            schemas[db_id] = keep_details(
                load_schema(space, db_id),
                config.schema_format.descriptions,
                config.schema_format.examples,
            )
        fitted = fit_schema(
            schemas[db_id],
            question["question"],
            question["evidence"],
            data.schemas.token_budget,
            counter,
            data.schemas.short_description_chars,
        )
        texts.append(fitted.text)
    return texts


def build_prompts(
    questions: list[dict],
    space: Workspace,
    data: DataConfig,
    config: RunConfig | SftConfig,
    tokens: TokenCounter,
) -> list[tuple[dict, list[dict[str, str]], int]]:
    """Trả (câu hỏi, messages, số token prompt), xếp từ dài tới ngắn.

    Dài trước để nếu thiếu VRAM thì biết ngay ở lô đầu.
    """
    prompts = []
    texts = fit_schemas(questions, space, data, config, tokens)
    for question, text in zip(questions, texts, strict=True):
        messages = build_messages(text, question["evidence"], question["question"], config.prompt)
        prompts.append((question, messages, tokens.prompt(messages)))
    return sorted(prompts, key=lambda p: (-p[2], p[0]["id"]))


def start_or_resume(runs_dir: Path, config: RunConfig, split: str, resume: Path | None) -> Path:
    settings, name = config.model_dump(), f"{config.name}_{split}"
    if resume is None:
        return create_run(runs_dir, name, settings, {"split": split})
    if not (resume / "meta.json").exists():
        return write_run(resume, name, settings, {"split": split})
    import yaml

    saved = yaml.safe_load((resume / "config.yaml").read_text(encoding="utf-8"))
    if saved != settings or read_json(resume / "meta.json")["split"] != split:
        raise ValueError(f"{resume} dùng config hoặc tập khác, không chạy tiếp được")
    return resume


def make_batches(prompts: list, batch_size: int, batch_tokens: int, new_tokens: int) -> list[list]:
    """Gom lô từ danh sách đã xếp dài tới ngắn, nên câu đầu lô quyết định độ dài cả lô."""
    batches, start = [], 0
    while start < len(prompts):
        room = batch_tokens // (prompts[start][2] + new_tokens)
        size = max(1, min(batch_size, room))
        batches.append(prompts[start : start + size])
        start += size
    return batches


def run_predictions(
    folder: Path,
    prompts: list[tuple[dict, list[dict[str, str]], int]],
    generator: Generator,
    config: RunConfig,
    log: Callable[[str], None],
) -> None:
    done = {r["id"] for r in read_lines(folder / "predictions.jsonl")}
    todo = [p for p in prompts if p[0]["id"] not in done]
    started = time.monotonic()
    finished = 0
    for batch in make_batches(todo, config.batch_size, config.batch_tokens, config.max_new_tokens):
        for (question, _, _), answer in zip(
            batch, generator.generate([m for _, m, _ in batch]), strict=True
        ):
            append_prediction(
                folder,
                {
                    "id": question["id"],
                    "db_id": question["db_id"],
                    "sql": extract_sql(answer.text),
                    "raw": answer.text,
                    "new_tokens": answer.new_tokens,
                    "seconds": round(answer.seconds, 3),
                },
            )
        finished += len(batch)
        spent = time.monotonic() - started
        left = spent / finished * (len(todo) - finished)
        log(
            f"{len(done) + finished}/{len(prompts)} câu, {spent:.0f} giây, "
            f"còn khoảng {left / 60:.1f} phút"
        )
    meta = read_json(folder / "meta.json")
    meta["seconds"] = round(meta.get("seconds", 0) + time.monotonic() - started, 1)
    write_json(folder / "meta.json", {**meta, **generator.describe()})
