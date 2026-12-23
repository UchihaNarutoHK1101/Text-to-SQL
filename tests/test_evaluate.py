import json
import shutil

import pytest

from text2sql import evaluate, runs
from text2sql.config import ScoringConfig, load_config
from text2sql.evaluate import is_correct, summarize
from text2sql.paths import PROJECT_ROOT
from text2sql.prepare import Workspace
from text2sql.report import bootstrap_mean, compare_results
from text2sql.types import ExecutionResult

CONFIG = load_config(PROJECT_ROOT / "configs" / "scoring.yaml", ScoringConfig)
SECRET = "SELECT name FROM city WHERE id = 1"


@pytest.fixture
def space(tmp_path, shop_db):
    space = Workspace(tmp_path / "data", tmp_path / "splits.yaml")
    for split in ("test", "val"):
        target = space.database(split, "shop")
        target.parent.mkdir(parents=True)
        shutil.copy(shop_db, target)
    dev = [
        {"question_id": 0, "db_id": "shop", "SQL": SECRET, "difficulty": "simple"},
        {"question_id": 1, "db_id": "shop", "SQL": "SELECT nope", "difficulty": "moderate"},
    ]
    (space.dev / "dev.json").write_text(json.dumps(dev), encoding="utf-8")
    space.processed.mkdir()
    val = [
        {"id": "train-1", "db_id": "shop", "sql": "SELECT id FROM city"},
        {"id": "train-2", "db_id": "shop", "sql": SECRET},
        {"id": "train-3", "db_id": "shop", "sql": "SELECT count(*) FROM city"},
    ]
    (space.processed / "val.jsonl").write_text("\n".join(map(json.dumps, val)), encoding="utf-8")
    return space


def make_run(tmp_path, split, predictions):
    folder = runs.create_run(tmp_path / "runs", "t", {"a": 1}, {"split": split})
    for i, sql in predictions.items():
        runs.append_prediction(folder, {"id": i, "db_id": "shop", "sql": sql})
    return folder


@pytest.mark.parametrize(
    ("predicted", "gold", "expected"),
    [
        ([(1,), (2,)], [(2,), (1,), (1,)], True),  # Thứ tự và dòng lặp không tính
        ([(1.0,)], [(1,)], True),
        ([("1",)], [(1,)], False),
        ([(1, 2)], [(2, 1)], False),
        ([], [], True),
        ([(None,)], [], False),
    ],
)
def test_is_correct(predicted, gold, expected):
    wrap = lambda rows: ExecutionResult("ok" if rows else "empty", rows)  # noqa: E731
    assert is_correct(wrap(predicted), wrap(gold)) is expected


def test_failures_never_match_each_other():
    failed = ExecutionResult("error")
    assert not is_correct(failed, failed)
    assert not is_correct(ExecutionResult("empty"), failed)
    assert not is_correct(failed, ExecutionResult("empty"))


def test_evaluate_run(space, tmp_path):
    folder = make_run(
        tmp_path,
        "val",
        {"train-1": "SELECT id FROM city ORDER BY id DESC", "train-2": "SELECT 1", "train-3": ""},
    )
    summary = evaluate.evaluate_run(folder, space, CONFIG)
    assert summary["ex"] == summary["silent_error_rate"] == pytest.approx(1 / 3)
    assert summary["valid_rate"] == pytest.approx(2 / 3)
    assert summary["status"] == {"ok": 2, "blocked": 1}
    assert runs.read_json(folder / "summary.json") == summary
    assert sorted(p.name for p in folder.iterdir()) == [
        "config.yaml", "eval.jsonl", "meta.json", "predictions.jsonl", "summary.json",
    ]  # fmt: skip


def test_evaluation_resumes_and_rescans_changed_sql(space, tmp_path, monkeypatch):
    folder = make_run(tmp_path, "val", {f"train-{i}": "SELECT 1" for i in (1, 2, 3)})
    evaluate.evaluate_run(folder, space, CONFIG)
    with (folder / "eval.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"id": "dở')  # Bị ngắt giữa dòng
    runs.append_prediction(folder, {"id": "train-2", "db_id": "shop", "sql": SECRET})
    real, scored = evaluate.score_one, []

    def spy(gold, sql, config):
        scored.append(gold.id)
        return real(gold, sql, config)

    monkeypatch.setattr(evaluate, "score_one", spy)
    summary = evaluate.evaluate_run(folder, space, CONFIG)
    assert scored == ["train-2"]
    assert summary["ex"] == pytest.approx(1 / 3)


def test_missing_prediction_is_refused(space, tmp_path):
    folder = make_run(tmp_path, "val", {"train-1": "SELECT 1"})
    with pytest.raises(ValueError, match="thiếu 2"):
        evaluate.evaluate_run(folder, space, CONFIG)


def test_scorer_check_and_broken_gold(space):
    gold = evaluate.check_scorer("test", "gold", space, CONFIG)
    assert gold["ex"] == 0.5
    assert gold["broken_gold"] == [{"id": "test-1", "status": "error"}]
    assert gold["by_difficulty"]["simple"] == {"questions": 1, "ex": 1.0}
    assert evaluate.check_scorer("val", "gold", space, CONFIG)["ex"] == 1.0
    assert evaluate.check_scorer("val", "select1", space, CONFIG)["ex"] == 0.0


def test_test_answers_never_reach_the_run_folder(space, tmp_path):
    folder = make_run(tmp_path, "test", {"test-0": "SELECT 1", "test-1": "SELECT 1"})
    evaluate.evaluate_run(folder, space, CONFIG)
    assert all(SECRET not in p.read_text(encoding="utf-8") for p in folder.iterdir())
    for field in ("gold", "gold_sql", "SQL"):
        with pytest.raises(ValueError):
            runs.append_prediction(folder, {"id": "x", "db_id": "shop", "sql": "", field: SECRET})


def test_only_evaluate_reads_test_answers():
    """Không module nào khác mở dev.json rồi lấy trường SQL, trừ chỗ load rồi bỏ ngay."""
    source = PROJECT_ROOT / "src" / "text2sql"
    readers = {p.name for p in source.rglob("*.py") if "dev.json" in p.read_text(encoding="utf-8")}
    assert readers == {"evaluate.py", "prepare.py"}  # prepare dùng load_bird(..., "test")


def row(i, correct, db="a"):
    return {"id": str(i), "db_id": db, "correct": correct}


def test_bootstrap_is_fixed_and_contains_the_mean():
    values = [1.0] * 30 + [0.0] * 70
    low, high = bootstrap_mean(values, 1000, 42)
    assert (low, high) == bootstrap_mean(values, 1000, 42)
    assert 0.18 < low < 0.3 < high < 0.42
    assert bootstrap_mean([1.0] * 5, 100, 1) == (1.0, 1.0)


def test_compare_is_paired():
    first = [row(i, i < 40) for i in range(100)]
    second = [row(i, i < 60) for i in range(100)]
    result = compare_results(first, second[::-1], 1000, 42)
    assert result["difference"] == pytest.approx(0.2)
    assert result["significant"]
    assert (result["only_first_correct"], result["only_second_correct"]) == (0, 20)
    assert not compare_results(first, first, 1000, 42)["significant"]
    with pytest.raises(ValueError):
        compare_results(first, second[:-1], 1000, 42)


def test_database_mean_is_not_swayed_by_big_databases():
    base = {"difficulty": None, "status": "ok", "gold_status": "ok"}
    rows = [row(i, True, "big") | base for i in range(90)]
    rows += [row(100 + i, False, "small") | base for i in range(10)]
    summary = summarize(rows, CONFIG)
    assert (summary["ex"], summary["ex_database_mean"]) == (0.9, 0.5)
