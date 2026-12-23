import json

import pytest

from text2sql import dataset
from text2sql.prompting import build_messages, format_answer


def raw(db="a", question="Q?", sql="SELECT 1;", **more):
    return {"db_id": db, "question": question, "evidence": "", "SQL": sql, **more}


def load(tmp_path, rows, split):
    path = tmp_path / "x.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return dataset.load_bird(path, split)


def test_load_normalises(tmp_path):
    (example,) = load(tmp_path, [raw(question="  How\n many? ")], "train")
    assert (example.id, example.question, example.sql) == ("train-0", "How many?", "SELECT 1")


def test_test_split_never_carries_sql(tmp_path):
    examples = load(tmp_path, [raw(question_id=7, difficulty="simple")], "test")
    assert examples[0].sql is None
    rows = dataset.rows_without_answers(examples)
    assert "SELECT" not in json.dumps(rows)
    assert rows[0]["id"] == "test-7"
    with pytest.raises(ValueError):
        dataset.rows_without_answers(load(tmp_path, [raw()], "train"))


def test_duplicates_keep_the_first(tmp_path):
    rows = [raw(), raw(question=" q "), raw(db="b"), raw(question="other")]
    assert dataset.find_duplicates(load(tmp_path, rows, "train")) == {"train-1"}


def test_disjoint_checks_databases_and_questions():
    dataset.check_disjoint(train=[("a", "one")], val=[("b", "two")], test=[("c", "three")])
    with pytest.raises(ValueError, match="db_id"):
        dataset.check_disjoint(train=[("a", "one")], val=[("a", "two")])
    with pytest.raises(ValueError, match="câu hỏi"):
        dataset.check_disjoint(train=[("a", "One?")], test=[("b", "one")])


def test_choose_splits_is_fixed_and_respects_limits():
    counts = {f"db{i}": 80 + i for i in range(60)} | {"huge": 100}
    sizes = {name: 0.05 for name in counts} | {"huge": 3.0, "db1": 0.5}
    options = {
        "seed": 1, "val_databases": 7, "val_fraction": 0.1, "val_max_db_gb": 1.0,
        "grpo_databases": 5, "grpo_max_db_gb": 0.2, "keep_max_gb": 1.5,
    }  # fmt: skip
    val, grpo = dataset.choose_splits(counts, sizes, **options)
    assert (val, grpo) == dataset.choose_splits(counts, sizes, **options)
    assert len(val) == 7 and len(grpo) == 5
    assert "huge" not in val and not set(val) & set(grpo)
    assert abs(sum(counts[d] for d in val) / sum(counts.values()) - 0.1) < 0.006


def test_prompt_uses_the_shared_template():
    (message,) = build_messages("Table t\n  {x} TEXT", "", "How many?")
    assert "Table t\n  {x} TEXT" in message["content"]
    assert "External knowledge:\nNone" in message["content"]
    assert format_answer("SELECT 1") == "```sql\nSELECT 1\n```"
