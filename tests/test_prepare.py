import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from text2sql import dataset, prepare
from text2sql.config import DataConfig, load_config
from text2sql.paths import PROJECT_ROOT
from text2sql.tokens import TokenCounter

TOKENS = TokenCounter(
    text=lambda text: len(text.split()),
    prompt=lambda messages: sum(len(m["content"].split()) for m in messages),
)


def make_db(path: Path) -> bytes:
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);")
    conn.execute("INSERT INTO t VALUES (1, 'x')")
    conn.commit()
    conn.close()
    return path.read_bytes()


def nested_zip(split: str, folder: str, databases: list[str], questions: list[dict], db: bytes):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for name in databases:
            z.writestr(f"{split}_databases/{name}/{name}.sqlite", db)
            z.writestr(f"{split}_databases/{name}/database_description/t.csv", "a,b\n")
        z.writestr(f"__MACOSX/{split}_databases/x", "rác")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr(f"{folder}/{split}.json", json.dumps(questions))
        z.writestr(f"{folder}/{split}_databases.zip", inner.getvalue())
    return outer.getvalue()


def ask(db, question, sql="SELECT name FROM t", **more):
    return {"db_id": db, "question": question, "evidence": "", "SQL": sql, **more}


@pytest.fixture
def space(tmp_path):
    space = prepare.Workspace(tmp_path / "data", tmp_path / "splits.yaml")
    db = make_db(tmp_path / "seed.sqlite")
    dev = [ask("d1", "Shared?", question_id=0, difficulty="simple")]
    names = [f"t{i}" for i in range(6)]
    train = [ask(name, f"Question {name}?") for name in names]
    train += [
        ask("t0", "Question t0"),
        ask("t0", "Broken?", "SELECT nope FROM t"),
        ask("t0", "Write?", "DELETE FROM t"),
        ask("t0", "Nothing?", "SELECT name FROM t WHERE id = 5"),
        ask("t0", "shared"),
        ask("t0", "Long?", "SELECT " + "1 + " * 300 + "1"),
    ]
    for folder, data in (
        (space.dev / "dev.zip", nested_zip("dev", "dev_1", ["d1"], dev, db)),
        (space.train / "train.zip", nested_zip("train", "train", names, train, db)),
    ):
        folder.parent.mkdir(parents=True)
        folder.write_bytes(data)
    space.splits_file.write_text(
        "seed: 1\nval: [t1]\ngrpo: [t0]\nsmoke_ids: [train-1]\n", encoding="utf-8"
    )
    return space


@pytest.fixture
def config():
    config = load_config(PROJECT_ROOT / "configs" / "data.yaml", DataConfig)
    return config.model_copy(update={"min_free_gb": 0.0, "max_seq_len": 300})


def test_full_run(space, config):
    prepare.prepare_dev(space, config, TOKENS, print)
    prepare.prepare_train(space, config, TOKENS, print)

    test = dataset.read_jsonl(space.processed / "test.jsonl")
    assert "sql" not in test[0] and "SQL" not in test[0]
    train = dataset.read_jsonl(space.processed / "train.jsonl")
    val = dataset.read_jsonl(space.processed / "val.jsonl")
    dataset.check_disjoint(
        **{n: [(r["db_id"], r["question"]) for r in rows]
           for n, rows in (("train", train), ("val", val), ("test", test))}
    )  # fmt: skip
    assert [r["id"] for r in val] == ["train-1"]
    dropped = dataset.read_jsonl(space.processed / "dropped.jsonl")
    assert dataset.count_by(dropped, "reason") == {
        "trùng trong train": 1,
        "SQL chuẩn error": 1,
        "SQL chuẩn blocked": 1,
        "trùng câu hỏi với val/test": 1,
        "quá dài": 1,
    }
    # Mẫu rỗng vẫn dùng cho SFT nhưng không dùng cho GRPO.
    grpo = {r["question"]: r["grpo"] for r in train}
    assert grpo == {"Question t0?": True, "Nothing?": False} | {
        f"Question t{i}?": False for i in range(2, 6)
    }
    # Chỉ giữ database của val và GRPO; hai file nén không bị xóa.
    assert sorted(p.name for p in space.train_databases.iterdir()) == ["t0", "t1"]
    assert {"train.zip", "train_databases.zip"} <= {p.name for p in space.train.iterdir()}

    stats = prepare.collect_stats(space, config, TOKENS)
    assert stats["val"]["schema_recall"] == 1.0
    assert stats["test"]["difficulty"] == {"simple": 1}


def test_resume_skips_finished_databases(space, config, monkeypatch):
    prepare.prepare_dev(space, config, TOKENS, print)
    real, calls = prepare.run_gold, []

    def crash_on_third(examples, db_path, config):
        calls.append(examples[0].db_id)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(examples, db_path, config)

    monkeypatch.setattr(prepare, "run_gold", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        prepare.prepare_train(space, config, TOKENS, print)
    prepare.prepare_train(space, config, TOKENS, print)
    assert calls == ["t0", "t1", "t2", "t2", "t3", "t4", "t5"]


def test_database_too_big_is_skipped_and_recorded(space, config, monkeypatch):
    prepare.prepare_dev(space, config, TOKENS, print)
    prepare.open_train(space, config).close()
    monkeypatch.setattr(prepare, "free_gb", lambda path: 0.0)
    prepare.prepare_train(space, config, TOKENS, print)
    assert dataset.load_splits(space.splits_file).skipped == [f"t{i}" for i in range(6)]


def test_unsafe_paths_are_rejected(tmp_path):
    for name in ("../x", "a/../../x", "C:/x", "/x"):
        with pytest.raises(ValueError):
            prepare.target_path(tmp_path, name)


def test_remove_extracted_leaves_other_files(tmp_path):
    root = tmp_path / "train"
    mine, other = root / "dbs" / "a" / "a.sqlite", root / "dbs" / "a" / "note.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("1")
    other.write_text("2")
    prepare.remove_extracted([mine.resolve()], root)
    assert not mine.exists() and other.exists()
    with pytest.raises(ValueError):
        prepare.remove_extracted([tmp_path / "ngoài.txt"], root)


def test_missing_columns_reports_what_was_dropped(tmp_path):
    path = tmp_path / "s.sqlite"
    make_db(path)
    schema = prepare.read_schema("s", path, tmp_path)
    assert prepare.missing_columns("SELECT NAME FROM T", path, schema, {("t", "id")}) == ["t.name"]
    assert prepare.missing_columns("SELECT count(*) FROM t", path, schema, set()) == []
