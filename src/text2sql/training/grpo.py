"""Học tăng cường (GRPO) từ bản đã SFT. Thưởng lấy từ database của tập train, val chỉ để chọn bản.

LoRA của bản SFT được học tiếp luôn, nên adapter lưu ra dùng thẳng với model gốc như mọi bản khác.
"""

import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml

from text2sql.config import DataConfig, GrpoConfig, RunConfig, load_config
from text2sql.dataset import Splits, load_splits, read_jsonl
from text2sql.executor import run_sql
from text2sql.guardrails import UnsafeError, Watchdog, limit_process, load_safety, wait_until_safe
from text2sql.inference.base import Generator
from text2sql.paths import PROJECT_ROOT, free_gb, require_free_space
from text2sql.pipeline import QUESTION_FIELDS, build_prompts, make_batches
from text2sql.prepare import Workspace
from text2sql.reward import Target, is_constant, make_reward, score_batch
from text2sql.runs import append_line, read_json, read_lines, write_json, write_run
from text2sql.tokens import load_token_counter
from text2sql.training.loop import evaluate, keep_best, run_command, should_stop
from text2sql.training.sft import CHECKPOINT_GB, latest_checkpoint, load_tokenizer

Log = Callable[[str], None]


def workspace() -> Workspace:
    return Workspace(PROJECT_ROOT / "data", PROJECT_ROOT / "configs" / "splits.yaml")


def candidate_rows(config: GrpoConfig, space: Workspace, splits: Splits) -> list[dict]:
    """Câu của tập train có database còn trên đĩa, đáp án không rỗng, không quá dài hay chậm."""
    allowed = set(splits.grpo) - set(splits.val)
    return sorted(
        (
            row
            for row in read_jsonl(space.processed / "train.jsonl")
            if row["grpo"]
            and row["db_id"] in allowed
            and 0 < row["gold_rows"] <= config.pool.max_gold_rows
            and row["gold_seconds"] <= config.pool.max_gold_seconds
            and not is_constant(row["sql"])
        ),
        key=lambda r: r["id"],
    )


def load_targets(rows: list[dict], config: GrpoConfig, space: Workspace) -> dict[str, Target]:
    """Chạy SQL chuẩn của tập train một lần, giữ kết quả để so."""
    targets = {}
    for row in rows:
        path = space.database("train", row["db_id"])
        result = run_sql(path, row["sql"], config.reward.timeout_s, None, config.reward.row_limit)
        if result.status == "ok":
            targets[row["id"]] = Target(path, result.rows)
    return targets


def load_pool_inputs(config: GrpoConfig) -> tuple[list[dict], dict[str, Target], list[tuple]]:
    space = workspace()
    splits = load_splits(space.splits_file)
    rows = candidate_rows(config, space, splits)
    targets = load_targets(rows, config, space)
    questions = [{f: r[f] for f in QUESTION_FIELDS} for r in rows if r["id"] in targets]
    data = load_config(PROJECT_ROOT / "configs" / "data.yaml", DataConfig)
    prompts = build_prompts(questions, space, data, config, load_token_counter(config.model))
    return questions, targets, prompts


def sampling_config(config: GrpoConfig) -> RunConfig:
    return RunConfig(
        name=f"{config.name}_pool",
        model=config.model,
        adapter=config.adapter,
        precision="bf16",
        batch_size=config.pool.batch_size,
        batch_tokens=config.pool.batch_tokens,
        max_new_tokens=config.train.max_new_tokens,
        do_sample=True,
        repetition_penalty=1.0,
        stop_after_sql=True,
        prompt=config.prompt,
        schema_format=config.schema_format,
    )


def sample_answers(
    folder: Path,
    prompts: list[tuple[dict, list[dict], int]],
    targets: dict[str, Target],
    generator: Generator,
    config: GrpoConfig,
    log: Log,
) -> None:
    """Viết thử mỗi câu `samples` lần. Mỗi lần thử là một dòng, nên chạy lại chỉ làm phần thiếu."""
    path = folder / "samples.jsonl"
    done = Counter(r["id"] for r in read_lines(path))
    todo = [p for p in prompts for _ in range(config.pool.samples - done[p[0]["id"]])]
    batches = make_batches(
        todo, config.pool.batch_size, config.pool.batch_tokens, config.train.max_new_tokens
    )
    started, finished = time.monotonic(), 0
    for number, batch in enumerate(batches, 1):
        texts = [a.text for a in generator.generate([m for _, m, _ in batch])]
        ids = [q["id"] for q, _, _ in batch]
        scores = score_batch(texts, [targets[i] for i in ids], config.reward)
        for i, score in zip(ids, scores, strict=True):
            append_line(path, {"id": i, **score.__dict__})
        finished += len(batch)
        if number % 10 == 0 or finished == len(todo):
            spent = time.monotonic() - started
            left = spent / finished * (len(todo) - finished) / 60
            log(f"{finished}/{len(todo)} lần viết, {spent:.0f} giây, còn {left:.1f} phút")


def choose_pool(samples: list[dict], config: GrpoConfig) -> dict:
    """Câu luôn đúng hoặc luôn sai cho rất ít tín hiệu học, nên bỏ."""
    correct = defaultdict(list)
    for row in samples:
        correct[row["id"]].append(row["reward"] == 1.0)
    full = {i: sum(v) for i, v in sorted(correct.items()) if len(v) == config.pool.samples}
    kept = [i for i, n in full.items() if config.pool.min_correct <= n <= config.pool.max_correct]
    if len(kept) > config.pool.max_questions:
        kept = sorted(random.Random(config.seed).sample(kept, config.pool.max_questions))
    return {
        "questions": len(full),
        "always_wrong": sum(n == 0 for n in full.values()),
        "always_right": sum(n == config.pool.samples for n in full.values()),
        "sample_accuracy": sum(full.values()) / max(1, len(full) * config.pool.samples),
        "status": Counter(r["status"] for r in samples),
        "kept": len(kept),
        "ids": kept,
    }


def build_pool(config: GrpoConfig, folder: Path, limit: int | None, log: Log) -> dict:
    from text2sql.inference.local import LocalGenerator

    folder.mkdir(parents=True, exist_ok=True)
    questions, targets, prompts = load_pool_inputs(config)
    log(f"{len(questions)} câu của tập train có thể dùng")
    if limit is not None:
        chosen = {q["id"] for q in random.Random(config.seed).sample(questions, limit)}
        prompts = [p for p in prompts if p[0]["id"] in chosen]
    generator = LocalGenerator(sampling_config(config))
    from transformers import set_seed  # Sau LocalGenerator, vì nơi đó đặt cache của dự án

    set_seed(config.seed)
    sample_answers(folder, prompts, targets, generator, config, log)
    pool = {
        "config": config.model_dump(),
        **choose_pool(read_lines(folder / "samples.jsonl"), config),
    }
    write_json(folder / "pool.json", pool)
    return {k: v for k, v in pool.items() if k not in ("ids", "config")}


# --- Train --------------------------------------------------------------------


def make_trainer(
    config: GrpoConfig,
    pool: Path,
    folder: Path,
    on_log: Callable[[dict], None],
    stop_at: int,
    save: bool = True,
):
    wait_until_safe(load_safety(), print)
    tokenizer = load_tokenizer(config.model)  # Đặt cache trước khi import transformers
    tokenizer.padding_side = "left"
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    settings, safety = config.train, load_safety()
    limit_process(safety)
    watchdog = Watchdog(safety)
    kept = set(read_json(pool / "pool.json")["ids"])
    _, targets, prompts = load_pool_inputs(config)
    rows = [{"id": q["id"], "prompt": m} for q, m, _ in prompts if q["id"] in kept]
    if len(rows) != len(kept):
        raise ValueError(f"Chỉ tìm thấy {len(rows)} trên {len(kept)} câu đã chọn")
    if not rows:
        raise ValueError("Không có câu nào để học")

    generation = {}

    def release() -> int:
        """Trả VRAM giữ thừa cho Windows, vì phần đó cũng tính vào bộ nhớ cấp phát của máy."""
        peak = round(torch.cuda.max_memory_allocated() / 1024**2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return peak

    class Progress(TrainerCallback):
        unsafe = None

        def on_step_begin(self, args, state, control, **kwargs):
            self.begun = time.perf_counter()

        def on_train_begin(self, args, state, control, **kwargs):
            self.started, self.first = time.perf_counter(), state.global_step

        def on_train_end(self, args, state, control, **kwargs):
            if self.unsafe:
                raise UnsafeError(f"Dừng ở bước {state.global_step}: {self.unsafe}")

        def watch(self):
            self.unsafe = self.unsafe or watchdog.check(time.monotonic())

        def on_substep_end(self, args, state, control, **kwargs):
            torch.cuda.empty_cache()
            self.watch()

        def on_step_end(self, args, state, control, **kwargs):
            self.reserved = round(torch.cuda.max_memory_reserved() / 1024**2)
            self.train_peak = release()
            self.watch()
            if self.unsafe or state.global_step >= stop_at:
                control.should_save = save
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if "loss" not in (logs or {}):
                return
            if not math.isfinite(logs["loss"]):
                raise RuntimeError(f"Loss hỏng ở bước {state.global_step}: {logs['loss']}")
            spent = time.perf_counter() - self.started
            on_log(
                {
                    "step": state.global_step,
                    **{k: v for k, v in logs.items() if isinstance(v, int | float)},
                    "seconds_per_step": round(spent / (state.global_step - self.first), 2),
                    "peak_vram_mb": max(self.reserved, generation["reserved_mb"]),
                    "peak_generate_mb": generation["peak_mb"],
                    "peak_train_mb": self.train_peak,
                    "generate_seconds": round(generation["ended"] - self.begun, 1),
                }
            )

    score = make_reward(
        targets, config.reward, lambda row: append_line(folder / "completions.jsonl", row)
    )

    def execution_reward(**kwargs) -> list[float]:
        generation["ended"] = time.perf_counter()
        generation["reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2)
        generation["peak_mb"] = release()
        return score(**kwargs)

    sequences = settings.prompts_per_step * settings.generations
    if sequences % settings.per_device_batch_size:
        raise ValueError("prompts_per_step x generations phải chia hết cho per_device_batch_size")
    arguments = GRPOConfig(
        output_dir=str(folder / "checkpoints"),
        seed=config.seed,
        max_steps=settings.steps,
        per_device_train_batch_size=settings.per_device_batch_size,
        gradient_accumulation_steps=sequences // settings.per_device_batch_size,
        num_generations=settings.generations,
        max_completion_length=settings.max_new_tokens,
        temperature=settings.temperature,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        beta=0.0,
        loss_type="dapo",
        scale_rewards="group",
        disable_dropout=True,
        pad_to_multiple_of=None,
        learning_rate=settings.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=settings.warmup_steps,
        weight_decay=0.0,
        max_grad_norm=settings.max_grad_norm,
        optim="adamw_torch_fused",
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={
            "use_reentrant": False,
            "every_n_layers": settings.checkpoint_every_n_layers,
        },
        logging_steps=1,
        save_strategy="steps" if save else "no",
        save_steps=settings.save_steps,
        save_total_limit=1,
        report_to="none",
    )
    base = AutoModelForCausalLM.from_pretrained(
        config.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, config.adapter, is_trainable=True)
    return GRPOTrainer(
        model=model,
        reward_funcs=execution_reward,
        args=arguments,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        callbacks=[Progress()],
    )


def drop_after(folder: Path, step: int) -> None:
    """Bỏ các dòng ghi sau checkpoint cuối, vì chạy tiếp sẽ ghi lại những bước đó."""
    for name in ("completions.jsonl", "train_log.jsonl"):
        path = folder / name
        rows = read_lines(path)
        if any(r["step"] > step for r in rows):
            path.unlink()
            for row in rows:
                if row["step"] <= step:
                    append_line(path, row)


def show_step(row: dict, until: int) -> str:
    return (
        f"bước {row['step']}/{until}, thưởng {row.get('reward', 0):.3f}, "
        f"{row['seconds_per_step']:.1f} giây/bước, VRAM {row['peak_vram_mb']} MB"
    )


def train_until(config: GrpoConfig, folder: Path, until: int, log: Log) -> None:
    step, checkpoint = latest_checkpoint(folder)
    if step >= until:
        log(f"Đã có checkpoint ở bước {step}")
        return
    require_free_space(CHECKPOINT_GB)
    drop_after(folder, step)

    def on_log(row: dict) -> None:
        append_line(folder / "train_log.jsonl", row)
        log(show_step(row, until))

    pool = Path(read_json(folder / "meta.json")["pool"])
    trainer = make_trainer(config, pool, folder, on_log, until)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if latest_checkpoint(folder)[0] < until:
        raise RuntimeError(f"Train xong mà chưa có checkpoint ở bước {until}")
    log(f"Xong bước {until}, ổ đĩa còn {free_gb(folder):.1f} GB")


def evaluation_config(config: GrpoConfig, adapter: Path, name: str) -> RunConfig:
    return RunConfig(
        name=name,
        model=config.model,
        adapter=str(adapter),
        precision="bf16",
        batch_size=config.select.batch_size,
        batch_tokens=config.select.batch_tokens,
        max_new_tokens=config.select.max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        stop_after_sql=True,
        prompt=config.prompt,
        schema_format=config.schema_format,
    )


def train_and_select(
    config: GrpoConfig,
    pool: Path,
    folder: Path,
    log: Log,
    command: Callable[[list[str]], None] = run_command,
) -> dict:
    settings = config.model_dump()
    if not (folder / "meta.json").exists():
        write_run(folder, config.name, settings, {"split": "train", "pool": str(pool)})
    elif yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) != settings or (
        read_json(folder / "meta.json")["pool"] != str(pool)
    ):
        raise ValueError(f"{folder} dùng config hoặc bộ câu khác, không chạy tiếp được")
    if (folder / "result.json").exists():
        return read_json(folder / "result.json")

    points = list(
        range(config.select.every_steps, config.train.steps + 1, config.select.every_steps)
    )
    if not points or points[-1] != config.train.steps:
        points.append(config.train.steps)
    state_path = folder / "state.json"
    state = read_json(state_path) if state_path.exists() else {"scores": [], "best_step": None}
    for step in points[len(state["scores"]) :]:
        started = time.monotonic()
        if latest_checkpoint(folder)[0] < step:
            command(["train", "grpo-segment", str(folder), str(step)])
        checkpoint = folder / "checkpoints" / f"checkpoint-{step}"
        trained = time.monotonic()
        summary = evaluate(
            evaluation_config(config, checkpoint, f"{config.name}_step{step}"),
            config.select.split,
            folder / "evals" / f"step-{step:05d}",
            command,
        )
        if not state["scores"] or summary["ex"] > max(state["scores"]):
            keep_best(checkpoint, folder / "best")
            state["best_step"] = step
        state["scores"].append(summary["ex"])
        write_json(state_path, state)
        log(
            f"{config.name} bước {step}/{config.train.steps}: EX {summary['ex']:.4f}, "
            f"valid {summary['valid_rate']:.4f}. Train {trained - started:.0f} giây, "
            f"chấm {time.monotonic() - trained:.0f} giây"
        )
        if should_stop(state["scores"], config.select.stop_after_drops):
            log(f"EX giảm {config.select.stop_after_drops} lần liên tiếp, dừng sớm")
            break
    result = {
        "steps": points[: len(state["scores"])],
        "scores": state["scores"],
        "best_step": state["best_step"],
        "best_ex": max(state["scores"]),
        "best_eval": str(folder / "evals" / f"step-{state['best_step']:05d}"),
    }
    write_json(folder / "result.json", result)
    return result


def probe(config: GrpoConfig, pool: Path, folder: Path, steps: int, log: Log) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def on_log(row: dict) -> None:
        rows.append(row)
        append_line(folder / "train_log.jsonl", row)
        log(show_step(row, steps))

    trainer = make_trainer(config, pool, folder, on_log, steps, save=False)
    trainer.train()
    return {
        "steps": rows[-1]["step"],
        "seconds_per_step": rows[-1]["seconds_per_step"],
        "peak_vram_mb": max(r["peak_vram_mb"] for r in rows),
        "peak_generate_mb": max(r["peak_generate_mb"] for r in rows),
        "peak_train_mb": max(r["peak_train_mb"] for r in rows),
        "reward": [round(r.get("reward", 0), 3) for r in rows],
        "status": Counter(r["status"] for r in read_lines(folder / "completions.jsonl")),
    }
