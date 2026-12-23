"""Chấm điểm bằng cách chạy SQL. Đây là nơi DUY NHẤT được đọc đáp án của tập test."""

import json
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from text2sql.config import ScoringConfig
from text2sql.dataset import read_jsonl
from text2sql.executor import run_sql
from text2sql.prepare import Workspace
from text2sql.report import bootstrap_mean
from text2sql.runs import append_line, read_json, read_lines, write_json
from text2sql.types import ExecutionResult

VALID = ("ok", "empty")
Log = Callable[[str], None]


@dataclass(frozen=True)
class Gold:
    id: str
    db_id: str
    sql: str
    db_path: Path
    difficulty: str | None = None


def load_gold(space: Workspace, split: str) -> list[Gold]:
    if split == "test":
        rows = json.loads((space.dev / "dev.json").read_text(encoding="utf-8"))
        return [
            Gold(
                f"test-{r['question_id']}",
                r["db_id"],
                r["SQL"],
                space.database("test", r["db_id"]),
                r["difficulty"],
            )
            for r in rows
        ]
    if split not in ("val", "smoke"):
        raise ValueError(f"Không chấm điểm trên {split}")
    rows = read_jsonl(space.processed / f"{split}.jsonl")
    return [Gold(r["id"], r["db_id"], r["sql"], space.database("val", r["db_id"])) for r in rows]


def is_correct(predicted: ExecutionResult, gold: ExecutionResult) -> bool:
    """Execution Accuracy của BIRD: hai tập dòng bằng nhau, không xét thứ tự và số lần lặp."""
    if predicted.status not in VALID or gold.status not in VALID:
        return False
    return set(predicted.rows) == set(gold.rows)


def score_one(gold: Gold, sql: str, config: ScoringConfig) -> dict:
    def run(query: str) -> ExecutionResult:
        return run_sql(gold.db_path, query, config.timeout_s, None, config.row_limit)

    predicted, expected = run(sql), run(gold.sql)
    return {
        "id": gold.id,
        "db_id": gold.db_id,
        "difficulty": gold.difficulty,
        "sql": sql,
        "correct": is_correct(predicted, expected),
        "status": predicted.status,
        "error": predicted.error,
        "seconds": round(predicted.seconds, 3),
        "gold_status": expected.status,
    }


def score_all(
    pairs: list[tuple[Gold, str]],
    config: ScoringConfig,
    save: Callable[[dict], None] = lambda r: None,
) -> list[dict]:
    def safe(pair: tuple[Gold, str]) -> dict:
        return score_one(*pair, config)

    results, slow = [], []
    with ThreadPoolExecutor(config.workers) as pool:
        for pair, result in zip(pairs, pool.map(safe, pairs), strict=True):
            if "timeout" in (result["status"], result["gold_status"]):
                slow.append(pair)  # Có thể do tranh CPU khi chạy song song
                continue
            save(result)
            results.append(result)
    for pair in slow:
        result = safe(pair)
        save(result)
        results.append(result)
    return results


def summarize(results: list[dict], config: ScoringConfig) -> dict:
    if not results:
        raise ValueError("Không có kết quả để tổng hợp")
    total = len(results)
    results = sorted(results, key=lambda r: r["id"])

    def accuracy(rows: list[dict]) -> float:
        return sum(r["correct"] for r in rows) / len(rows)

    def grouped(field: str) -> dict[str, dict]:
        groups = defaultdict(list)
        for row in results:
            groups[row[field]].append(row)
        return {k: {"questions": len(v), "ex": accuracy(v)} for k, v in sorted(groups.items())}

    by_database = grouped("db_id")
    low, high = bootstrap_mean(
        [float(r["correct"]) for r in results], config.bootstrap_samples, config.seed
    )
    silent = sum(
        r["status"] in VALID and r["gold_status"] in VALID and not r["correct"] for r in results
    )
    summary = {
        "questions": total,
        "ex": accuracy(results),
        "ex_ci95": [low, high],
        "ex_database_mean": sum(g["ex"] for g in by_database.values()) / len(by_database),
        "valid_rate": sum(r["status"] in VALID for r in results) / total,
        "silent_error_rate": silent / total,
        "status": {
            s: n
            for s in ("ok", "empty", "error", "timeout", "blocked")
            if (n := sum(r["status"] == s for r in results))
        },
        "by_database": by_database,
        "broken_gold": [
            {"id": r["id"], "status": r["gold_status"]}
            for r in results
            if r["gold_status"] not in VALID
        ],
    }
    if all(r["difficulty"] for r in results):
        summary["by_difficulty"] = grouped("difficulty")
    return summary


def evaluate_run(folder: Path, space: Workspace, config: ScoringConfig) -> dict:
    """Chấm một thư mục run. Câu đã chấm với đúng SQL đó thì bỏ qua."""
    split = read_json(folder / "meta.json")["split"]
    golds = load_gold(space, split)
    predictions = {r["id"]: r["sql"] or "" for r in read_lines(folder / "predictions.jsonl")}
    if missing := [g.id for g in golds if g.id not in predictions]:
        raise ValueError(f"Còn thiếu {len(missing)} dự đoán, ví dụ {missing[:3]}")
    path = folder / "eval.jsonl"
    done = {r["id"]: r for r in read_lines(path) if r["sql"] == predictions.get(r["id"])}
    pairs = [(g, predictions[g.id]) for g in golds if g.id not in done]
    fresh = score_all(pairs, config, lambda row: append_line(path, row))
    done |= {r["id"]: r for r in fresh}
    summary = summarize([done[g.id] for g in golds], config)
    summary = {"split": split, **summary}
    write_json(folder / "summary.json", summary)
    return summary


def check_scorer(split: str, mode: str, space: Workspace, config: ScoringConfig) -> dict:
    """Kiểm tra bộ chấm bằng SQL chuẩn hoặc SELECT 1. Không ghi gì ra đĩa."""
    if mode not in ("gold", "select1"):
        raise ValueError(f"Không có cách kiểm tra {mode}")
    golds = load_gold(space, split)
    pairs = [(g, g.sql if mode == "gold" else "SELECT 1") for g in golds]
    return summarize(score_all(pairs, config), config)
