import json

import pytest

from text2sql import pipeline
from text2sql.config import DataConfig, RunConfig, load_config
from text2sql.inference.base import Generation
from text2sql.paths import PROJECT_ROOT
from text2sql.prepare import Workspace
from text2sql.prompting import extract_sql, has_closed_sql
from text2sql.runs import read_json, read_lines
from text2sql.schema import read_schema, render_schema
from text2sql.tokens import TokenCounter

TOKENS = TokenCounter(text=lambda t: len(t.split()), prompt=lambda m: len(m[0]["content"].split()))
CONFIGS = PROJECT_ROOT / "configs"
RUN_CONFIGS = sorted((CONFIGS / "eval").glob("*.yaml"))
SECRET = "SELECT 'đáp án'"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("Nháp:\n```sql\nSELECT 1\n```\nSửa:\n```SQL\nSELECT 2;\n```\nxong", "SELECT 2;"),
        ("```sql\nSELECT 1 FROM", "SELECT 1 FROM"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("```sql SELECT 1```", "SELECT 1"),
        ("  SELECT 1 ", "SELECT 1"),
        ("```sql\nSELECT 1\n```\n```\nkết quả\n```", "SELECT 1"),
        ("", ""),
    ],
)
def test_extract_sql(text, expected):
    assert extract_sql(text) == expected


@pytest.mark.parametrize("path", RUN_CONFIGS, ids=lambda p: p.stem)
def test_every_run_config_is_greedy_without_penalty(path):
    config = load_config(path, RunConfig)
    assert config.do_sample is False
    assert config.repetition_penalty == 1.0


def test_model_defaults_cannot_leak_into_generation():
    pytest.importorskip("transformers")
    from text2sql.inference.local import generation_config

    built = generation_config(load_config(RUN_CONFIGS[0], RunConfig), [5, 6], 7)
    assert (built.do_sample, built.repetition_penalty) == (False, 1.0)
    assert (built.eos_token_id, built.pad_token_id) == ([5, 6], 7)
    assert built.top_k is None and built.temperature is None


def test_closed_block_is_detected():
    assert not has_closed_sql("Ta cần:\n```sql\nSELECT 1")
    assert not has_closed_sql("```\nghi chú\n```\n```sql\nSELECT")
    assert has_closed_sql("Ta cần:\n```sql\nSELECT 1\n```")


class FakeGenerator:
    def __init__(self, fail_after=None):
        self.seen, self.fail_after = [], fail_after

    def generate(self, batch):
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise KeyboardInterrupt
        self.seen += [m[0]["content"] for m in batch]
        return [Generation("```sql\nSELECT 1\n```", 5, 0.1) for _ in batch]

    def describe(self):
        return {"gpu": "giả"}


@pytest.fixture
def setup(tmp_path, shop_db):
    space = Workspace(tmp_path / "data", tmp_path / "splits.yaml")
    space.schemas.mkdir(parents=True)
    schema = read_schema("shop", shop_db, shop_db.parent / "database_description")
    (space.schemas / "shop.json").write_text(schema.model_dump_json(), encoding="utf-8")
    rows = [
        {"id": f"train-{i}", "db_id": "shop", "question": f"Q{i}?", "evidence": "", "sql": SECRET}
        for i in range(5)
    ]
    (space.processed / "val.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = load_config(RUN_CONFIGS[0], RunConfig)
    data = load_config(CONFIGS / "data.yaml", DataConfig)

    def prompts(run_config=config):
        questions = pipeline.load_questions(space, "val")
        return pipeline.build_prompts(questions, space, data, run_config, TOKENS)

    return tmp_path / "runs", config, prompts


def test_run_never_sees_answers_and_resumes(setup):
    runs, config, prompts = setup
    small = config.model_copy(update={"batch_size": 2})
    folder = pipeline.start_or_resume(runs, config, "val", None)
    first = FakeGenerator(fail_after=2)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_predictions(folder, prompts(), first, small, print)
    second = FakeGenerator()
    assert pipeline.start_or_resume(runs, config, "val", folder) == folder
    pipeline.run_predictions(folder, prompts(), second, small, print)

    assert (len(first.seen), len(second.seen)) == (2, 3)
    assert not any(SECRET in prompt for prompt in first.seen + second.seen)
    rows = read_lines(folder / "predictions.jsonl")
    assert sorted(r["id"] for r in rows) == [f"train-{i}" for i in range(5)]
    assert all(r["sql"] == "SELECT 1" for r in rows)
    assert SECRET not in (folder / "predictions.jsonl").read_text(encoding="utf-8")
    assert read_json(folder / "meta.json")["gpu"] == "giả"


def test_resume_refuses_another_config(setup):
    runs, config, _ = setup
    folder = pipeline.start_or_resume(runs, config, "val", None)
    other = config.model_copy(update={"max_new_tokens": 1})
    with pytest.raises(ValueError):
        pipeline.start_or_resume(runs, other, "val", folder)


def test_test_split_is_closed(tmp_path):
    with pytest.raises(ValueError, match="Phase 7"):
        pipeline.load_questions(Workspace(tmp_path, tmp_path / "s.yaml"), "test")


def test_schema_formats_add_detail_step_by_step(setup, shop_db):
    schema = read_schema("shop", shop_db, shop_db.parent / "database_description")
    names, described, full = (
        render_schema(pipeline.keep_details(schema, *flags))
        for flags in ((False, False), (True, False), (True, True))
    )
    assert "  name TEXT\n" in names and "references city.id" in names
    assert "the name of the city" in described and "examples" not in described
    assert full == render_schema(schema)


def test_batches_respect_token_room():
    prompts = [("q", "m", n) for n in (900, 900, 400, 100, 100, 100, 100)]
    sizes = [len(b) for b in pipeline.make_batches(prompts, 3, 2000, 100)]
    assert sizes == [2, 3, 2]
    assert [len(b) for b in pipeline.make_batches(prompts[:2], 3, 10, 100)] == [1, 1]
