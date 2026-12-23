"""Train từng đoạn, chấm sau mỗi đoạn, giữ bản có EX cao nhất.

Mỗi đoạn train và mỗi lần chấm là một tiến trình riêng, nên VRAM được trả hết giữa hai việc và
chạy lại lệnh sẽ đi tiếp từ chỗ dở.
"""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import yaml

from text2sql.config import RunConfig, SftConfig
from text2sql.dataset import read_jsonl
from text2sql.guardrails import UNSAFE_EXIT, UnsafeError
from text2sql.paths import PROJECT_ROOT
from text2sql.runs import create_run, read_json, write_json, write_run
from text2sql.training.sft import latest_checkpoint, total_steps

Command = Callable[[list[str]], None]


def run_command(arguments: list[str]) -> None:
    """Gọi lại chính lệnh text2sql trong tiến trình mới, không ra mạng."""
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "USE_HUB_KERNELS": "NO",
    }
    done = subprocess.run(
        [sys.executable, "-m", "text2sql.cli", *arguments],
        cwd=PROJECT_ROOT,
        env=environment,
    )
    if done.returncode == UNSAFE_EXIT:
        raise UnsafeError("Máy thiếu bộ nhớ hoặc ổ đĩa, đã dừng để máy không đơ")
    done.check_returncode()


def evaluation_steps(total: int, epochs: float, fraction: float) -> list[int]:
    count = round(epochs / fraction)
    return sorted({max(1, round(total * (i + 1) / count)) for i in range(count)})


def should_stop(scores: list[float], drops: int) -> bool:
    """EX giảm `drops` lần liên tiếp."""
    recent = scores[-drops - 1 :]
    return len(recent) == drops + 1 and all(
        after < before for before, after in zip(recent, recent[1:], strict=False)
    )


def evaluation_config(config: SftConfig, adapter: Path | None, name: str) -> RunConfig:
    return RunConfig(
        name=name,
        model=config.model,
        adapter=str(adapter) if adapter else None,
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


def evaluate(run_config: RunConfig, split: str, folder: Path, command: Command) -> dict:
    """Sinh và chấm vào đúng `folder`. Đã có summary.json thì không làm lại."""
    if not (folder / "summary.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "run.yaml"
        path.write_text(
            yaml.safe_dump(run_config.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        command(["run", "--config", str(path), "--split", split, "--resume", str(folder)])
        command(["eval", "--run", str(folder)])
    return read_json(folder / "summary.json")


def keep_best(checkpoint: Path, best: Path) -> None:
    """Chép riêng adapter. Ghi vào thư mục tạm trước để không bao giờ có bản best dở dang."""
    fresh = best.with_name("best.new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(checkpoint / name, fresh / name)
    shutil.rmtree(best, ignore_errors=True)
    fresh.rename(best)


def train_and_select(
    config: SftConfig,
    runs_dir: Path,
    folder: Path | None,
    log: Callable[[str], None],
    command: Command = run_command,
    train_size: int | None = None,
) -> dict:
    settings = config.model_dump()
    if folder is None:
        folder = create_run(runs_dir, config.name, settings, {"split": "train"})
    elif not (folder / "meta.json").exists():
        write_run(folder, config.name, settings, {"split": "train"})
    elif yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) != settings:
        raise ValueError(f"{folder} dùng config khác, không chạy tiếp được")
    if (folder / "result.json").exists():
        return read_json(folder / "result.json")

    size = train_size or config.train.samples
    if size is None:
        size = len(read_jsonl(PROJECT_ROOT / "data" / "processed" / "train.jsonl"))
    total = total_steps(config, size)
    points = evaluation_steps(total, config.train.epochs, config.select.every_epoch_fraction)
    state_path = folder / "state.json"
    state = read_json(state_path) if state_path.exists() else {"scores": [], "best_step": None}
    for step in points[len(state["scores"]) :]:
        started = time.monotonic()
        if latest_checkpoint(folder)[0] < step:
            command(["train", "segment", str(folder), str(step)])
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
            f"{config.name} bước {step}/{total}: EX {summary['ex']:.4f}, "
            f"valid {summary['valid_rate']:.4f}, bản tốt nhất ở bước {state['best_step']}. "
            f"Train {trained - started:.0f} giây, chấm {time.monotonic() - trained:.0f} giây"
        )
        if should_stop(state["scores"], config.select.stop_after_drops):
            log(f"{config.name}: EX giảm {config.select.stop_after_drops} lần liên tiếp, dừng sớm")
            break
    result = {
        "folder": str(folder),
        "steps": points[: len(state["scores"])],
        "scores": state["scores"],
        "best_step": state["best_step"],
        "best_ex": max(state["scores"]),
        "best_eval": str(folder / "evals" / f"step-{state['best_step']:05d}"),
    }
    write_json(folder / "result.json", result)
    return result
