import json
from pathlib import Path

import pytest

from text2sql.config import NightConfig, ScoringConfig, SftConfig, load_config
from text2sql.guardrails import UNSAFE_EXIT, UnsafeError
from text2sql.paths import PROJECT_ROOT
from text2sql.runs import append_line, read_json, write_json, write_run
from text2sql.training import loop, night, sft

CONFIGS = PROJECT_ROOT / "configs"
SFT_CONFIGS = sorted(CONFIGS.glob("sft_*.yaml"))
END = 99


class FakeTokenizer:
    """Mỗi ký tự là một token."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<u>" + messages[0]["content"] + "<a>"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [1000 + ord(c) for c in text]}


def encode(sql="SELECT 1", limit=100):
    messages = [{"role": "user", "content": "hỏi"}]
    return sft.encode_example(FakeTokenizer(), messages, sql, END, limit, "x")


def test_only_the_sql_and_one_end_token_are_learned():
    example = encode()
    learned = [t for t in example.labels if t != sft.IGNORED]
    assert "".join(chr(t - 1000) for t in learned[:-1]) == "```sql\nSELECT 1\n```"
    assert learned[-1] == END and example.input_ids.count(END) == 1
    prompt = len(example.labels) - len(learned)
    assert example.labels[:prompt] == [sft.IGNORED] * prompt
    assert example.input_ids[prompt:] == learned


def test_answer_loss_equals_loss_over_all_positions():
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    size = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2}
    heads = {"num_attention_heads": 2, "num_key_value_heads": 1}
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, **size, **heads))
    ids = torch.randint(0, 50, (1, 12))
    labels = ids.clone()
    labels[:, :7] = sft.IGNORED
    logits = model(input_ids=ids).logits[0, :-1]
    full = torch.nn.functional.cross_entropy(logits, labels[0, 1:], ignore_index=sft.IGNORED)
    inputs = {"input_ids": ids, "labels": labels}
    assert torch.allclose(sft.answer_loss(model, inputs), full, atol=1e-6)
    assert torch.allclose(sft.answer_loss(model, inputs, items=10), full * 5 / 10, atol=1e-6)


def test_long_example_stops_instead_of_being_cut():
    with pytest.raises(ValueError, match="Không cắt SQL"):
        encode("SELECT " + "a" * 200)


def test_subset_is_stable():
    rows = [{"id": f"{i:03}"} for i in range(100)]
    chosen = sft.choose_rows(rows, 10, 42)
    assert chosen == sft.choose_rows(rows[::-1], 10, 42) and len(chosen) == 10
    assert len(sft.choose_rows(rows, None, 42)) == 100


@pytest.mark.parametrize("path", SFT_CONFIGS, ids=lambda p: p.stem)
def test_configs_share_prompt_and_batch(path):
    config = load_config(path, SftConfig)
    assert config.prompt == "generate_v2"
    assert config.train.per_device_batch_size * config.train.gradient_accumulation == 16
    assert config.train.max_seq_len == 3072 and config.select.split == "val"


def test_schema_trials_differ_only_in_examples():
    first, second = (
        load_config(CONFIGS / name, SftConfig).model_dump()
        for name in load_config(CONFIGS / "night.yaml", NightConfig).schema_trials
    )
    changed = {key for key in first if first[key] != second[key]}
    assert changed == {"name", "schema_format"}
    assert first["schema_format"]["descriptions"] == second["schema_format"]["descriptions"]


def test_half_written_checkpoint_is_ignored(tmp_path):
    for step, files in ((100, sft.CHECKPOINT_FILES), (200, sft.CHECKPOINT_FILES[:2])):
        folder = tmp_path / "checkpoints" / f"checkpoint-{step}"
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_text("x")
    assert sft.latest_checkpoint(tmp_path)[0] == 100
    assert sft.latest_checkpoint(tmp_path / "none") == (0, None)


def test_evaluation_points_and_early_stop():
    assert loop.evaluation_steps(1527, 3, 0.5) == [254, 509, 764, 1018, 1272, 1527]
    assert not loop.should_stop([0.3, 0.2], 2)
    assert loop.should_stop([0.3, 0.2, 0.1], 2)
    assert not loop.should_stop([0.3, 0.1, 0.2], 2)


class FakeCommands:
    """Thay cho tiến trình thật: ghi checkpoint và điểm theo kịch bản."""

    def __init__(self, scores, fail_at=None):
        self.scores, self.calls, self.fail_at = iter(scores), [], fail_at

    def __call__(self, arguments):
        self.calls.append(arguments)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("mất điện")
        if arguments[:2] == ["train", "segment"]:
            folder = Path(arguments[2]) / "checkpoints" / f"checkpoint-{arguments[3]}"
            folder.mkdir(parents=True)
            for name in (*sft.CHECKPOINT_FILES, "adapter_config.json"):
                (folder / name).write_text(arguments[3])
        elif arguments[0] == "eval":
            folder, score = Path(arguments[2]), next(self.scores)
            for i in range(20):
                row = {"id": str(i), "db_id": "d", "correct": i < score * 20}
                append_line(folder / "eval.jsonl", row)
            write_json(folder / "summary.json", {"ex": score, "valid_rate": 1.0})


def run_loop(tmp_path, command, config=None):
    config = config or load_config(CONFIGS / "sft_0.5b.yaml", SftConfig)
    folder = tmp_path / "run"
    return loop.train_and_select(config, tmp_path, folder, print, command, 160), folder


def test_best_checkpoint_is_kept_and_training_stops_early(tmp_path):
    result, folder = run_loop(tmp_path, FakeCommands([0.3, 0.5, 0.4, 0.2, 0.9, 0.9]))
    assert result["scores"] == [0.3, 0.5, 0.4, 0.2]
    assert result["best_step"] == 10
    assert (folder / "best" / "adapter_model.safetensors").read_text() == "10"


def test_loop_continues_after_a_crash(tmp_path):
    broken = FakeCommands([0.3], fail_at=5)  # Hỏng khi sinh SQL ở điểm chấm thứ hai
    with pytest.raises(RuntimeError):
        run_loop(tmp_path, broken)
    rest = FakeCommands([0.4, 0.5, 0.6, 0.7, 0.8])
    result, _ = run_loop(tmp_path, rest)
    assert result["scores"] == [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    assert rest.calls[0][0] == "run"  # Không train lại đoạn đã xong
    other = load_config(CONFIGS / "sft_1.5b.yaml", SftConfig)
    with pytest.raises(ValueError, match="config khác"):
        run_loop(tmp_path, rest, other)


def make_night(tmp_path, command):
    base = tmp_path / "m0"
    write_run(base, "m0", {}, {"split": "val"})
    write_json(base / "summary.json", {"ex": 0.2})
    for i in range(20):
        append_line(base / "eval.jsonl", {"id": str(i), "db_id": "d", "correct": i < 4})
    config = load_config(CONFIGS / "night.yaml", NightConfig)
    config = config.model_copy(update={"large_base_runs": [str(base)] * 2})
    scoring = load_config(CONFIGS / "scoring.yaml", ScoringConfig)
    folder = tmp_path / "night"
    night.run_night(config, folder, scoring, command, train_size=160)
    return folder


def test_night_keeps_first_schema_without_clear_gain(tmp_path):
    scores = [0.1, 0.3, 0.3, 0.3, 0.35] + [0.4] * 6 + [0.8] * 6
    folder = make_night(tmp_path, FakeCommands(scores))
    assert read_json(folder / "chosen-schema.json")["chosen"] == 0
    assert read_json(folder / "m1-compare.json")["significant"]
    assert not (folder / "s0-1.json").exists()


def test_night_switches_schema_on_a_clear_gain(tmp_path):
    folder = make_night(tmp_path, FakeCommands([0.1, 0.2, 0.2, 0.9, 0.9, 0.1] + [0.4] * 12))
    assert read_json(folder / "chosen-schema.json")["chosen"] == 1
    config = (folder / "m1-train" / "config.yaml").read_text(encoding="utf-8")
    assert "examples: true" in config


def test_night_records_failures_and_goes_on(tmp_path):
    def always_fails(arguments):
        raise RuntimeError("hỏng")

    folder = make_night(tmp_path, always_fails)
    lines = [json.loads(x) for x in (folder / "night.jsonl").open(encoding="utf-8")]
    assert lines[-1]["text"] == "Hết chuỗi"
    assert not (folder / "m1.json").exists()


def test_memory_pauses_do_not_use_up_the_attempts(tmp_path):
    outcomes = iter([UnsafeError("thiếu RAM")] * 5 + [{"ok": True}])

    def work():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert night.Night(tmp_path, lambda _: None).step("s1", work) == {"ok": True}


def test_guard_stop_is_told_apart_from_a_crash(monkeypatch):
    for code, expected in ((UNSAFE_EXIT, UnsafeError), (1, loop.subprocess.CalledProcessError)):
        done = loop.subprocess.CompletedProcess([], code)
        monkeypatch.setattr(loop.subprocess, "run", lambda *a, done=done, **k: done)
        with pytest.raises(expected):
            loop.run_command(["eval"])
