"""Khoảng tin cậy bootstrap và so sánh hai lần chạy trên cùng câu hỏi."""

import random
from collections import defaultdict
from pathlib import Path

from text2sql.runs import read_lines


def bootstrap_mean(values: list[float], samples: int, seed: int) -> tuple[float, float]:
    """Khoảng tin cậy 95% của trung bình, seed cố định nên lần nào cũng ra cùng số."""
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]


def compare_results(first: list[dict], second: list[dict], samples: int, seed: int) -> dict:
    """So theo cặp: chênh lệch dương nghĩa là lần chạy thứ hai tốt hơn."""
    a, b = ({r["id"]: r for r in rows} for rows in (first, second))
    if a.keys() != b.keys():
        raise ValueError(f"Hai lần chạy khác câu hỏi: {len(a.keys() ^ b.keys())} câu không chung")
    ids = sorted(a)
    gains = [float(b[i]["correct"]) - float(a[i]["correct"]) for i in ids]
    low, high = bootstrap_mean(gains, samples, seed)
    databases = defaultdict(list)
    for i, gain in zip(ids, gains, strict=True):
        databases[a[i]["db_id"]].append(gain)
    return {
        "questions": len(ids),
        "ex_first": sum(a[i]["correct"] for i in ids) / len(ids),
        "ex_second": sum(b[i]["correct"] for i in ids) / len(ids),
        "difference": sum(gains) / len(ids),
        "difference_ci95": [low, high],
        "significant": low > 0 or high < 0,
        "only_first_correct": gains.count(-1.0),
        "only_second_correct": gains.count(1.0),
        "difference_by_database": {k: sum(v) / len(v) for k, v in sorted(databases.items())},
    }


def compare_runs(first: Path, second: Path, samples: int, seed: int) -> dict:
    rows = []
    for folder in (first, second):
        if not (folder / "summary.json").exists():
            raise FileNotFoundError(f"{folder} chưa chấm, chạy text2sql eval trước")
        latest = {r["id"]: r for r in read_lines(folder / "eval.jsonl")}
        rows.append(list(latest.values()))
    return compare_results(*rows, samples, seed)
