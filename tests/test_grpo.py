import json
from pathlib import Path

import pytest

from text2sql import reward
from text2sql.config import GrpoConfig, load_config
from text2sql.dataset import Splits, load_splits
from text2sql.inference.base import Generation
from text2sql.paths import PROJECT_ROOT
from text2sql.prepare import Workspace
from text2sql.reward import Target
from text2sql.runs import append_line, read_json, read_lines, write_json
from text2sql.training import grpo, sft
from text2sql.types import ExecutionResult

CONFIG = load_config(PROJECT_ROOT / "configs" / "grpo_0.5b.yaml", GrpoConfig)
NAMES = "SELECT name FROM city WHERE name <> ''"


def fenced(sql):
    return f"```sql\n{sql}\n```"


def score(shop_db, text, gold=(("Hà Nội",), ("Huế",))):
    result = reward.score_completion(text, Target(shop_db, list(gold)), CONFIG.reward)
    return result.reward, result.status


def test_plan_reward_values():
    assert reward.sql_reward([(1,), (2,)], [(2,), (1,)]) == 1.0
    assert reward.sql_reward([(1,), (3,)], [(1,), (2,)]) == pytest.approx(0.1)
    assert reward.sql_reward([(3,)], [(1,)]) == 0.0
    assert reward.sql_reward(None, [(1,)]) == 0.0
    assert reward.sql_reward([], [(1,)]) == 0.0


def test_correct_partial_and_wrong(shop_db):
    assert score(shop_db, fenced(NAMES)) == (1.0, "ok")
    partial, status = score(shop_db, fenced("SELECT name FROM city"))
    assert 0 < partial < 0.2 and status == "ok"
    assert score(shop_db, fenced("SELECT id FROM city")) == (0.0, "ok")
    assert score(shop_db, fenced("SELECT name FROM city WHERE id = 99")) == (0.0, "empty")


def test_broken_blocked_and_missing_sql(shop_db):
    size = shop_db.stat().st_size
    assert score(shop_db, fenced("SELECT nme FROM city")) == (0.0, "error")
    assert score(shop_db, fenced("DROP TABLE city")) == (0.0, "blocked")
    assert score(shop_db, "Tôi không biết.")[0] == 0.0
    assert score(shop_db, "")[0] == 0.0
    assert shop_db.stat().st_size == size


def test_timeout_and_huge_results_get_nothing(shop_db):
    config = CONFIG.reward.model_copy(update={"timeout_s": 0.2, "row_limit": 1000})
    endless = "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT {} FROM t"
    target = Target(shop_db, [(1,)])
    counted = reward.score_batch([fenced(endless.format("COUNT(n)"))], [target], config)
    assert (counted[0].reward, counted[0].status) == (0.0, "timeout")
    listed = reward.score_batch([fenced(endless.format("n"))], [target], config)
    assert listed[0].reward == 0.0


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 5",
        "SELECT 5 FROM city LIMIT 1",
        "SELECT 2 + 3 AS n FROM city",
        "SELECT 5 UNION SELECT 5",
        "SELECT CASE WHEN 1 THEN 5 END",
    ],
)
def test_guessing_the_answer_as_a_constant_is_not_rewarded(shop_db, sql):
    assert score(shop_db, fenced(sql), [(5,)]) == (0.0, "constant")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM city",
        "SELECT (SELECT COUNT(*) FROM city)",
        "SELECT CASE WHEN COUNT(id) > 1 THEN 5 END FROM city",
        "SELECT MAX(id) FROM city UNION SELECT 5",
    ],
)
def test_real_queries_with_one_number_are_rewarded(shop_db, sql):
    assert score(shop_db, fenced(sql), [(5,)]) == (1.0, "ok")


def test_reward_function_matches_trl_and_logs(shop_db):
    saved = []
    function = reward.make_reward(
        {"a": Target(shop_db, [("Hà Nội",), ("Huế",)])}, CONFIG.reward, saved.append
    )
    answers = [[{"role": "assistant", "content": fenced(s)}] for s in (NAMES, "SELECT 1")]
    assert function(prompts=[], completions=answers, id=["a", "a"], completion_ids=[]) == [1.0, 0.0]
    assert [r["status"] for r in saved] == ["ok", "constant"]
    json.dumps(saved)


def test_timeout_is_checked_again_alone(shop_db, monkeypatch):
    outcomes = iter([ExecutionResult("timeout", error="x"), ExecutionResult("ok", [(5,)])])
    monkeypatch.setattr(reward, "run_sql", lambda *a: next(outcomes))
    done = reward.score_batch(
        [fenced("SELECT COUNT(*) FROM city")], [Target(shop_db, [(5,)])], CONFIG.reward
    )
    assert done[0].reward == 1.0


def test_only_train_databases_are_used(tmp_path):
    space = Workspace(tmp_path, tmp_path / "splits.yaml")
    space.processed.mkdir(parents=True)

    def row(i, db, **changes):
        base = {"id": i, "db_id": db, "sql": NAMES, "grpo": True, "gold_rows": 2}
        return {**base, "gold_seconds": 0.1, **changes}

    rows = [
        row("ok", "shop"),
        row("val", "books"),
        row("other", "far"),
        row("flag", "shop", grpo=False),
        row("empty", "shop", gold_rows=0),
        row("huge", "shop", gold_rows=10**6),
        row("slow", "shop", gold_seconds=4.0),
        row("constant", "shop", sql="SELECT 'a' FROM city"),
    ]
    path = space.processed / "train.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    splits = Splits(seed=1, val=["books"], grpo=["shop", "books"])
    assert [r["id"] for r in grpo.candidate_rows(CONFIG, space, splits)] == ["ok"]


def test_real_split_keeps_val_out():
    splits = load_splits(PROJECT_ROOT / "configs" / "splits.yaml")
    assert not set(splits.grpo) & set(splits.val)


def test_config_follows_the_plan():
    train = CONFIG.train
    assert train.generations == 4 and 200 <= train.steps <= 300
    assert 500 <= CONFIG.pool.max_questions <= 1000
    assert (CONFIG.pool.samples, CONFIG.pool.min_correct, CONFIG.pool.max_correct) == (8, 1, 7)
    assert CONFIG.reward.timeout_s == 5 and CONFIG.select.split == "val"
    assert "0.5B" in CONFIG.model and "s1-train/best" in CONFIG.adapter


class Sampler:
    def __init__(self, fail_after=None):
        self.count, self.fail_after = 0, fail_after

    def generate(self, batch):
        if self.fail_after is not None and self.count >= self.fail_after:
            raise KeyboardInterrupt
        self.count += len(batch)
        return [Generation(fenced(NAMES), 5, 0.1) for _ in batch]


def test_sampling_resumes_without_extra_samples(tmp_path, shop_db):
    config = CONFIG.model_copy(update={"pool": CONFIG.pool.model_copy(update={"batch_size": 3})})
    targets = {i: Target(shop_db, [("Hà Nội",), ("Huế",)]) for i in ("a", "b")}
    prompts = [({"id": i}, [], 10) for i in targets]
    with pytest.raises(KeyboardInterrupt):
        grpo.sample_answers(tmp_path, prompts, targets, Sampler(6), config, print)
    second = Sampler()
    grpo.sample_answers(tmp_path, prompts, targets, second, config, print)
    rows = read_lines(tmp_path / "samples.jsonl")
    assert second.count == 10
    assert sorted(r["id"] for r in rows) == ["a"] * 8 + ["b"] * 8


def test_pool_keeps_questions_between_always_wrong_and_always_right():
    def samples(i, correct, count=8):
        done = [{"id": i, "reward": 1.0, "status": "ok"}] * correct
        return done + [{"id": i, "reward": 0.1, "status": "ok"}] * (count - correct)

    rows = samples("never", 0) + samples("one", 1) + samples("seven", 7) + samples("all", 8)
    pool = grpo.choose_pool(rows + samples("unfinished", 2, 5), CONFIG)
    assert pool["ids"] == ["one", "seven"]
    assert (pool["questions"], pool["always_wrong"], pool["always_right"]) == (4, 1, 1)


def test_lines_after_the_checkpoint_are_dropped(tmp_path):
    for step in (1, 2, 3):
        append_line(tmp_path / "completions.jsonl", {"step": step})
    grpo.drop_after(tmp_path, 2)
    assert [r["step"] for r in read_lines(tmp_path / "completions.jsonl")] == [1, 2]


class FakeCommands:
    def __init__(self, scores, fail_at=None):
        self.scores, self.calls, self.fail_at = iter(scores), [], fail_at

    def __call__(self, arguments):
        self.calls.append(arguments)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("mất điện")
        if arguments[:2] == ["train", "grpo-segment"]:
            folder = Path(arguments[2]) / "checkpoints" / f"checkpoint-{arguments[3]}"
            folder.mkdir(parents=True)
            for name in (*sft.CHECKPOINT_FILES, "adapter_config.json"):
                (folder / name).write_text(arguments[3])
        elif arguments[0] == "eval":
            write_json(
                Path(arguments[2]) / "summary.json", {"ex": next(self.scores), "valid_rate": 1}
            )


def test_best_step_is_kept_and_falling_val_stops_training(tmp_path):
    folder = tmp_path / "run"
    command = FakeCommands([0.36, 0.38, 0.35, 0.33])
    result = grpo.train_and_select(CONFIG, tmp_path / "pool", folder, print, command)
    assert result["scores"] == [0.36, 0.38, 0.35, 0.33] and result["best_step"] == 100
    assert (folder / "best" / "adapter_model.safetensors").read_text() == "100"


def test_training_continues_after_a_crash(tmp_path):
    folder, pool = tmp_path / "run", tmp_path / "pool"
    with pytest.raises(RuntimeError):
        grpo.train_and_select(CONFIG, pool, folder, print, FakeCommands([0.3], fail_at=5))
    rest = FakeCommands([0.4, 0.5, 0.6, 0.7])
    assert len(grpo.train_and_select(CONFIG, pool, folder, print, rest)["scores"]) == 5
    assert rest.calls[0][0] == "run"
    assert read_json(folder / "meta.json")["pool"] == str(pool)
    with pytest.raises(ValueError):
        grpo.train_and_select(CONFIG, tmp_path / "other", folder, print, rest)
