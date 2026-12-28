import json

import pytest

from text2sql import repair
from text2sql.config import DataConfig, RepairConfig, RunConfig, ScoringConfig, load_config
from text2sql.inference.base import Generation
from text2sql.paths import PROJECT_ROOT
from text2sql.prepare import Workspace
from text2sql.runs import append_line, read_json, read_lines, write_run
from text2sql.schema import read_schema
from text2sql.tokens import TokenCounter
from text2sql.types import ExecutionResult

CONFIGS = PROJECT_ROOT / "configs"
TOKENS = TokenCounter(text=lambda t: len(t.split()), prompt=lambda m: len(m[0]["content"].split()))
SECRET = "SELECT 'đáp án'"
GOOD = "SELECT name FROM city"
BAD = "SELECT nme FROM city"


class Scripted:
    """Trả lần lượt các câu trả lời đã định, ghi lại prompt đã nhận."""

    def __init__(self, *answers, fail_at=None):
        self.answers, self.seen, self.fail_at = list(answers), [], fail_at

    def generate(self, batch):
        if self.fail_at is not None and len(self.seen) >= self.fail_at:
            raise KeyboardInterrupt
        self.seen += [m[0]["content"] for m in batch]
        return [Generation(f"```sql\n{self.answers.pop(0)}\n```", 5, 0.1) for _ in batch]

    def describe(self):
        return {"gpu": "giả"}


@pytest.fixture
def start(tmp_path, shop_db):
    """Dựng một run có lần viết đầu là `sqls`, trả hàm chạy vòng sửa."""
    space = Workspace(tmp_path / "data", tmp_path / "splits.yaml")
    space.schemas.mkdir(parents=True)
    schema = read_schema("shop", shop_db, shop_db.parent / "database_description")
    (space.schemas / "shop.json").write_text(schema.model_dump_json(), encoding="utf-8")
    space.database = lambda split, db_id: shop_db
    run_config = load_config(CONFIGS / "eval" / "m1.yaml", RunConfig)
    run_config = run_config.model_copy(update={"batch_size": 1})
    scoring = load_config(CONFIGS / "scoring.yaml", ScoringConfig)
    source = tmp_path / "first"

    def run(sqls, generator, folder=None, scoring=scoring, limit=None):
        rows = [
            {"id": f"q{n}", "db_id": "shop", "question": f"Q{n}?", "evidence": "", "sql": SECRET}
            for n in range(len(sqls))
        ]
        path = space.processed / "val.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        if not source.exists():
            write_run(source, "first", run_config.model_dump(), {"split": "val"})
            for row, sql in zip(rows, sqls, strict=True):
                line = {"id": row["id"], "db_id": "shop", "sql": sql, "raw": sql}
                append_line(source / "predictions.jsonl", {**line, "new_tokens": 5, "seconds": 0.1})
        return repair.repair_run(
            source,
            folder,
            tmp_path / "runs",
            load_config(CONFIGS / "repair.yaml", RepairConfig),
            run_config,
            scoring,
            load_config(CONFIGS / "data.yaml", DataConfig),
            space,
            TOKENS,
            lambda: generator,
            print,
            limit,
        )

    return run


def final(folder):
    return {r["id"]: (r["sql"], r["attempts"]) for r in read_lines(folder / "predictions.jsonl")}


def test_fixed_on_second_attempt_and_answer_never_shown(start):
    model = Scripted(GOOD)
    folder = start([BAD], model)
    assert final(folder) == {"q0": (GOOD, 2)}
    assert BAD in model.seen[0] and "no such column: nme" in model.seen[0]
    assert "name TEXT" in model.seen[0]
    assert SECRET not in model.seen[0]
    assert SECRET not in (folder / "attempts.jsonl").read_text(encoding="utf-8")


def test_stops_after_three_attempts(start):
    model = Scripted("SELECT a FROM city", "SELECT b FROM city", GOOD)
    folder = start([BAD], model)
    assert final(folder) == {"q0": ("SELECT b FROM city", 3)}
    assert "no such column: a" in model.seen[1]


def test_stops_when_model_repeats_itself(start):
    model = Scripted(BAD, GOOD)
    assert final(start([BAD], model)) == {"q0": (BAD, 2)}
    assert len(model.seen) == 1


def test_working_or_empty_sql_is_left_alone(start):
    empty = "SELECT name FROM city WHERE id = 99"
    folder = start([GOOD, empty], None)  # Không cần model
    assert final(folder) == {"q0": (GOOD, 1), "q1": (empty, 1)}


def test_blocked_sql_goes_back_without_running(start, shop_db):
    size = shop_db.stat().st_size
    model = Scripted(GOOD)
    folder = start(["DROP TABLE city"], model)
    assert final(folder) == {"q0": (GOOD, 2)}
    assert "read-only SQLite SELECT" in model.seen[0]
    assert shop_db.stat().st_size == size


def test_timeout_is_repaired(start, monkeypatch):
    real, slow = repair.run_sql, "SELECT id FROM city"

    def fake(path, sql, *rest):
        return ExecutionResult("timeout", error="Quá") if sql == slow else real(path, sql, *rest)

    monkeypatch.setattr(repair, "run_sql", fake)
    model = Scripted(GOOD)
    assert final(start([slow], model)) == {"q0": (GOOD, 2)}
    assert "longer than 30 seconds" in model.seen[0]


def test_resume_does_not_ask_twice(start, tmp_path):
    first = Scripted("SELECT a FROM city", GOOD, fail_at=1)
    with pytest.raises(KeyboardInterrupt):
        start([BAD, BAD], first)
    folder = next((tmp_path / "runs").iterdir())
    second = Scripted(GOOD, GOOD)
    start([BAD, BAD], second, folder=folder)
    assert sorted(attempts for _, attempts in final(folder).values()) == [2, 3]
    assert read_json(folder / "meta.json")["gpu"] == "giả"


def test_limit_only_repairs_some(start):
    folder = start([BAD, BAD], Scripted(GOOD), limit=1)
    assert sorted(attempts for _, attempts in final(folder).values()) == [1, 2]


def test_report_counts_gain_harm_and_kinds(tmp_path):
    source, folder = tmp_path / "a", tmp_path / "b"
    write_run(source, "a", {}, {"split": "val"})
    write_run(folder, "b", {}, {"split": "val", "source": str(source)})

    def scored(path, i, correct, status):
        append_line(path / "eval.jsonl", {"id": i, "correct": correct, "status": status})

    def tried(i, attempt, status, error=None, sql="x"):
        row = {"id": i, "db_id": "d", "attempt": attempt, "status": status, "error": error}
        append_line(folder / "attempts.jsonl", {**row, "sql": sql, "seconds": 1.0})

    scored(source, "1", False, "error"), scored(folder, "1", True, "ok")
    tried("1", 1, "error", "no such column: a", "a"), tried("1", 2, "ok", None, "b")
    scored(source, "2", False, "timeout"), scored(folder, "2", False, "ok")
    tried("2", 1, "timeout", "Quá", "a"), tried("2", 2, "ok", None, "b")
    scored(source, "3", True, "ok"), scored(folder, "3", True, "ok")
    tried("3", 1, "ok")
    report = repair.repair_report(folder)
    assert (report["tried"], report["repair_gain"], report["repair_harm"]) == (2, 1, 0)
    assert report["by_first_error"] == {
        "no such column": {"fixed": 1},
        "timeout": {"runs but wrong": 1},
    }
