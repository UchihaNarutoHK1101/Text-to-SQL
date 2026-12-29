"""Điểm thưởng cho học tăng cường: chạy SQL trên database của tập train rồi so kết quả."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from text2sql.config import RewardConfig
from text2sql.executor import run_sql
from text2sql.prompting import extract_sql
from text2sql.types import ExecutionResult

CONSTANT = "constant"  # Chạy được nhưng chỉ in ra hằng số


@dataclass(frozen=True)
class Target:
    db_path: Path
    rows: list[tuple]


@dataclass(frozen=True)
class Score:
    reward: float
    status: str
    sql: str


def row_f1(pred: list[tuple], gold: list[tuple]) -> float:
    p, g = set(pred), set(gold)
    hit = len(p & g)
    if hit == 0:
        return 0.0
    precision, recall = hit / len(p), hit / len(g)
    return 2 * precision * recall / (precision + recall)


def sql_reward(pred: list[tuple] | None, gold: list[tuple]) -> float:
    """pred là None khi SQL bị chặn, lỗi hoặc timeout."""
    if pred is None:
        return 0.0
    if set(pred) == set(gold):
        return 1.0
    return 0.2 * row_f1(pred, gold)


def _outer_columns(tree: exp.Expression) -> list[exp.Expression]:
    if isinstance(tree, exp.SetOperation):
        return _outer_columns(tree.left) + _outer_columns(tree.right)
    if isinstance(tree, exp.Subquery):
        return _outer_columns(tree.this)
    return tree.selects


def is_constant(sql: str) -> bool:
    """Mọi cột in ra đều là hằng số, như SELECT 1. Đoán trúng đáp án kiểu này không được thưởng."""
    try:
        columns = _outer_columns(sqlglot.parse_one(sql, dialect="sqlite"))
    except (sqlglot.errors.SqlglotError, RecursionError):
        return False
    return not any(c.find(exp.Column, exp.Star, exp.AggFunc, exp.Query) for c in columns)


def score_completion(text: str, target: Target, config: RewardConfig) -> Score:
    sql = extract_sql(text)
    result: ExecutionResult = run_sql(target.db_path, sql, config.timeout_s, None, config.row_limit)
    if result.status not in ("ok", "empty"):
        return Score(0.0, result.status, sql)
    if is_constant(sql):
        return Score(0.0, CONSTANT, sql)
    return Score(sql_reward(result.rows, target.rows), result.status, sql)


def score_batch(texts: list[str], targets: list[Target], config: RewardConfig) -> list[Score]:
    """Chạy song song. Câu quá giờ thì chạy lại một mình, vì có thể chỉ do tranh CPU."""
    pairs = list(zip(texts, targets, strict=True))
    with ThreadPoolExecutor(config.workers) as pool:
        scores = list(pool.map(lambda pair: score_completion(*pair, config), pairs))
    return [
        score_completion(*pair, config) if score.status == "timeout" else score
        for pair, score in zip(pairs, scores, strict=True)
    ]


def make_reward(
    targets: dict[str, Target], config: RewardConfig, save: Callable[[dict], None]
) -> Callable[..., list[float]]:
    """Hàm thưởng đúng kiểu trl gọi. Ghi lại từng câu để còn đọc bằng mắt."""

    def execution_reward(completions, id, trainer_state=None, **_) -> list[float]:
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        scores = score_batch(texts, [targets[i] for i in id], config)
        step = trainer_state.global_step + 1 if trainer_state else 0
        for question, text, score in zip(id, texts, scores, strict=True):
            save({"step": step, "id": question, **score.__dict__, "raw": text})
        return [s.reward for s in scores]

    return execution_reward
