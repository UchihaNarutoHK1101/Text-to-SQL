"""Vòng tự sửa lỗi: SQL bị chặn, lỗi hoặc quá giờ thì đưa lỗi lại cho model viết lại.

Không đọc đáp án. SQL chạy được mà rỗng hay sai thì ở đây không biết, nên không sửa.
"""

import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from text2sql.config import DataConfig, RepairConfig, RunConfig, ScoringConfig
from text2sql.executor import TOO_MANY_ROWS, run_sql
from text2sql.inference.base import Generator
from text2sql.pipeline import fit_schemas, load_questions, make_batches
from text2sql.prepare import Workspace
from text2sql.prompting import build_repair_messages, extract_sql
from text2sql.runs import (
    append_line,
    append_prediction,
    create_run,
    read_json,
    read_lines,
    write_json,
)
from text2sql.tokens import TokenCounter
from text2sql.types import ExecutionResult

BROKEN = ("blocked", "error", "timeout")
Log = Callable[[str], None]


def feedback(status: str, error: str | None, timeout_s: float) -> str:
    """Lời báo lỗi bằng tiếng Anh như phần còn lại của prompt. Lỗi của SQLite thì giữ nguyên."""
    if status == "blocked":
        return "The query was rejected: it must be one valid, read-only SQLite SELECT statement."
    if status == "timeout":
        return f"The query was stopped because it ran longer than {timeout_s:g} seconds."
    if (error or "").startswith(TOO_MANY_ROWS):
        return "The query returned too many rows."
    return error or "Unknown error"


def execute_all(jobs: list[tuple[Path, str]], scoring: ScoringConfig) -> list[ExecutionResult]:
    """Chạy song song. Câu quá giờ thì chạy lại một mình, vì có thể chỉ do tranh CPU."""

    def run(job: tuple[Path, str]) -> ExecutionResult:
        return run_sql(*job, scoring.timeout_s, None, scoring.row_limit)

    with ThreadPoolExecutor(scoring.workers) as pool:
        results = list(pool.map(run, jobs))
    return [
        run(job) if result.status == "timeout" else result
        for job, result in zip(jobs, results, strict=True)
    ]


def record(folder: Path, question: dict, attempt: int, result: ExecutionResult, **extra) -> dict:
    row = {
        "id": question["id"],
        "db_id": question["db_id"],
        "attempt": attempt,
        "status": result.status,
        "error": result.error,
        **extra,
    }
    append_line(folder / "attempts.jsonl", row)
    return row


def should_repair(history: list[dict], max_attempts: int) -> bool:
    """Lặp lại đúng câu cũ thì dừng: greedy với cùng prompt chỉ cho ra câu đó mãi."""
    last = history[-1]
    if last["status"] not in BROKEN or last["attempt"] >= max_attempts:
        return False
    return len(history) < 2 or last["sql"] != history[-2]["sql"]


def repair_run(
    source: Path,
    folder: Path | None,
    runs_dir: Path,
    config: RepairConfig,
    run_config: RunConfig,
    scoring: ScoringConfig,
    data: DataConfig,
    space: Workspace,
    tokens: TokenCounter,
    make_generator: Callable[[], Generator],
    log: Log,
    limit: int | None = None,
) -> Path:
    split = read_json(source / "meta.json")["split"]
    questions = {q["id"]: q for q in load_questions(space, split)}
    first = {r["id"]: r for r in read_lines(source / "predictions.jsonl")}
    if missing := questions.keys() - first.keys():
        raise ValueError(f"{source} còn thiếu {len(missing)} dự đoán")
    settings = {**config.model_dump(), "run": run_config.model_dump()}
    meta = {"split": split, "source": str(source), "limit": limit}
    if folder is None:
        name = f"{run_config.name}_{config.name}_{split}"
        folder = create_run(runs_dir, name, settings, meta)
    elif {k: read_json(folder / "meta.json").get(k) for k in meta} != meta:
        raise ValueError(f"{folder} sửa lỗi cho run khác, không chạy tiếp được")

    history: dict[str, list[dict]] = defaultdict(list)
    for row in read_lines(folder / "attempts.jsonl"):
        history[row["id"]].append(row)

    def database(question: dict) -> Path:
        return space.database(split, question["db_id"])

    started = time.monotonic()
    fresh = [q for q in questions.values() if q["id"] not in history]
    results = execute_all([(database(q), first[q["id"]]["sql"] or "") for q in fresh], scoring)
    for question, result in zip(fresh, results, strict=True):
        row = first[question["id"]]
        history[question["id"]].append(
            record(folder, question, 1, result, sql=row["sql"] or "", raw=row["raw"], seconds=0.0)
        )
    log(f"Kiểm tra lần viết đầu: {time.monotonic() - started:.0f} giây")

    broken = [i for i, rows in history.items() if rows[0]["status"] in BROKEN][:limit]
    texts = dict(
        zip(
            broken,
            fit_schemas([questions[i] for i in broken], space, data, run_config, tokens),
            strict=True,
        )
    )
    generator = None
    while todo := [i for i in broken if should_repair(history[i], config.max_attempts)]:
        # Theo từng lần thử, để câu sửa lần 2 không lẫn với câu sửa lần 3 khi chạy tiếp
        attempt = min(history[i][-1]["attempt"] for i in todo) + 1
        prompts = []
        for i in todo:
            question, last = questions[i], history[i][-1]
            if last["attempt"] + 1 != attempt:
                continue
            messages = build_repair_messages(
                texts[i],
                question["evidence"],
                question["question"],
                last["sql"],
                feedback(last["status"], last["error"], scoring.timeout_s),
                config.prompt,
            )
            prompts.append((question, messages, tokens.prompt(messages)))
        prompts.sort(key=lambda p: (-p[2], p[0]["id"]))
        generator = generator or make_generator()
        finished, begun = 0, time.monotonic()
        for batch in make_batches(
            prompts, run_config.batch_size, run_config.batch_tokens, run_config.max_new_tokens
        ):
            answers = generator.generate([m for _, m, _ in batch])
            sqls = [extract_sql(a.text) for a in answers]
            outcomes = execute_all(
                [(database(q), sql) for (q, _, _), sql in zip(batch, sqls, strict=True)], scoring
            )
            for (question, _, _), answer, sql, result in zip(
                batch, answers, sqls, outcomes, strict=True
            ):
                history[question["id"]].append(
                    record(
                        folder,
                        question,
                        attempt,
                        result,
                        sql=sql,
                        raw=answer.text,
                        seconds=round(answer.seconds + result.seconds, 3),
                    )
                )
            finished += len(batch)
            log(
                f"Lần {attempt}: {finished}/{len(prompts)} câu, {time.monotonic() - begun:.0f} giây"
            )
    write_predictions(folder, first, history)
    meta = read_json(folder / "meta.json")
    meta["seconds"] = round(meta.get("seconds", 0) + time.monotonic() - started, 1)
    write_json(folder / "meta.json", {**meta, **(generator.describe() if generator else {})})
    return folder


def write_predictions(folder: Path, first: dict[str, dict], history: dict[str, list[dict]]) -> None:
    """Ghi lại từ đầu mỗi lần, từ attempts.jsonl, nên chạy tiếp không bị trùng dòng."""
    (folder / "predictions.jsonl").unlink(missing_ok=True)
    for i, rows in history.items():
        append_prediction(
            folder,
            {
                "id": i,
                "db_id": rows[0]["db_id"],
                "sql": rows[-1]["sql"],
                "raw": rows[-1]["raw"],
                "new_tokens": first[i].get("new_tokens"),
                "seconds": round(first[i]["seconds"] + sum(r["seconds"] for r in rows), 3),
                "attempts": len(rows),
            },
        )


def error_kind(row: dict) -> str:
    if row["status"] != "error":
        return row["status"]
    text = row["error"] or ""
    for kind in ("no such column", "no such table", "no such function", "ambiguous column"):
        if text.startswith(kind):
            return kind
    return "other error"


def repair_report(folder: Path) -> dict:
    """So với lần viết đầu, chỉ đếm từ eval.jsonl và attempts.jsonl đã có."""
    source = Path(read_json(folder / "meta.json")["source"])
    before, after = (
        {r["id"]: r for r in read_lines(path / "eval.jsonl")} for path in (source, folder)
    )
    if before.keys() != after.keys() or not after:
        raise ValueError("Chấm cả hai run bằng text2sql eval trước")
    history = defaultdict(list)
    for row in read_lines(folder / "attempts.jsonl"):
        history[row["id"]].append(row)

    def outcome(i: str) -> str:
        if after[i]["correct"]:
            return "fixed"
        return "still broken" if after[i]["status"] in BROKEN else "runs but wrong"

    tried = {i: rows for i, rows in history.items() if len(rows) > 1}
    by_kind, by_attempt, by_database = (defaultdict(Counter) for _ in range(3))
    for i, rows in tried.items():
        by_kind[error_kind(rows[0])][outcome(i)] += 1
        by_attempt[str(len(rows))][outcome(i)] += 1
        by_database[rows[0]["db_id"]][outcome(i)] += 1
    total, extra = len(after), sum(r["seconds"] for rows in tried.values() for r in rows)
    gain = sum(after[i]["correct"] and not before[i]["correct"] for i in after)
    harm = sum(before[i]["correct"] and not after[i]["correct"] for i in after)
    return {
        "questions": total,
        "tried": len(tried),
        "repair_gain": gain,
        "repair_harm": harm,
        "gain_rate": gain / total,
        "harm_rate": harm / total,
        "outcome": Counter(outcome(i) for i in tried),
        "repeated_same_sql": sum(
            any(a["sql"] == b["sql"] for a, b in zip(rows, rows[1:], strict=False))
            for rows in tried.values()
        ),
        "extra_seconds_per_tried_question": extra / len(tried) if tried else 0.0,
        "by_first_error": by_kind,
        "by_attempts_used": by_attempt,
        "by_database": by_database,
    }
