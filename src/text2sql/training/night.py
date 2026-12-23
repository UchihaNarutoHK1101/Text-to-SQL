"""Chuỗi thí nghiệm chạy qua đêm, không cần ai bấm gì.

Mỗi bước ghi kết quả vào <folder>/<bước>.json. Chạy lại lệnh thì bước đã xong được bỏ qua, bước
dở đi tiếp từ checkpoint. Bước lỗi được thử lại hai lần, rồi ghi lại và chuyển sang bước không
phụ thuộc nó. Dừng vì máy thiếu bộ nhớ không tính là lỗi: bước đó chờ máy rảnh rồi đi tiếp.
"""

import sys
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from text2sql.config import NightConfig, RunConfig, ScoringConfig, SftConfig, load_config
from text2sql.guardrails import UnsafeError
from text2sql.paths import PROJECT_ROOT
from text2sql.report import compare_runs
from text2sql.runs import append_line, read_json, write_json
from text2sql.training.loop import Command, evaluate, run_command, train_and_select

CONFIGS = PROJECT_ROOT / "configs"
MAX_PAUSES = 50


def keep_awake() -> None:
    """Không cho Windows tự ngủ khi tiến trình này còn chạy. Thoát là hết, không đổi cài đặt."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def choose_format(results: list[dict], samples: int, seed: int) -> tuple[int, list[dict]]:
    """Giữ cách đầu tiên, trừ khi cách sau hơn nó rõ ràng theo bootstrap từng cặp."""
    chosen, comparisons = 0, []
    for index in range(1, len(results)):
        compared = compare_runs(
            Path(results[chosen]["best_eval"]), Path(results[index]["best_eval"]), samples, seed
        )
        comparisons.append(compared)
        if compared["significant"] and compared["difference"] > 0:
            chosen = index
    return chosen, comparisons


class Night:
    def __init__(self, folder: Path, echo: Callable[[str], None] = print):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.echo = folder, echo

    def log(self, text: str) -> None:
        now = datetime.now()
        self.echo(f"{now:%H:%M:%S} {text}")
        append_line(self.folder / "night.jsonl", {"time": f"{now:%Y-%m-%d %H:%M:%S}", "text": text})

    def step(self, name: str, work: Callable[[], dict]) -> dict | None:
        path = self.folder / f"{name}.json"
        if path.exists():
            self.log(f"{name}: đã xong từ trước")
            return read_json(path)
        attempt, pauses = 1, 0
        while attempt <= 3:
            started = time.monotonic()
            self.log(f"{name}: bắt đầu, lần {attempt}")
            try:
                result = work()
            except UnsafeError as error:
                pauses += 1
                self.log(f"{name}: tạm dừng lần {pauses}, {error}")
                if pauses >= MAX_PAUSES:
                    return None
                continue
            except Exception:
                self.log(f"{name}: lỗi\n{traceback.format_exc()}")
                attempt += 1
                continue
            write_json(path, result)
            self.log(f"{name}: xong sau {(time.monotonic() - started) / 60:.1f} phút")
            return result
        return None


def run_night(
    config: NightConfig,
    folder: Path,
    scoring: ScoringConfig,
    command: Command = run_command,
    configs: Path = CONFIGS,
    train_size: int | None = None,
) -> None:
    keep_awake()
    night = Night(folder)
    trials = [load_config(configs / name, SftConfig) for name in config.schema_trials]
    base = load_config(configs / config.small_base, RunConfig)
    split = trials[0].select.split

    def train(settings: SftConfig, name: str) -> dict:
        return train_and_select(settings, folder, folder / name, night.log, command, train_size)

    def base_eval(index: int) -> Callable[[], dict]:
        settings = base.model_copy(update={"schema_format": trials[index].schema_format})
        target = folder / f"s0-{index}"
        return lambda: {"folder": str(target), **evaluate(settings, split, target, command)}

    night.step("s0-0", base_eval(0))
    results = [
        night.step(f"schema-{i}", lambda t=t, i=i: train(t, f"schema-{i}-train"))
        for i, t in enumerate(trials)
    ]
    chosen = 0
    if all(results):

        def pick() -> dict:
            index, compared = choose_format(results, scoring.bootstrap_samples, scoring.seed)
            return {"chosen": index, "config": config.schema_trials[index], "compared": compared}

        picked = night.step("chosen-schema", pick)
        chosen = picked["chosen"] if picked else 0
    else:
        night.log("Thiếu kết quả thử schema, dùng cách đầu tiên")
    if chosen:
        night.step(f"s0-{chosen}", base_eval(chosen))

    formats = {"schema_format": trials[chosen].schema_format}
    for name, file, before in (
        ("s1", config.small, folder / f"s0-{chosen}"),
        ("m1", config.large, PROJECT_ROOT / config.large_base_runs[chosen]),
    ):
        settings = load_config(configs / file, SftConfig).model_copy(update=formats)
        result = night.step(name, lambda s=settings, n=name: train(s, f"{n}-train"))
        if result:
            night.step(
                f"{name}-compare",
                lambda r=result, b=before: compare_runs(
                    b, Path(r["best_eval"]), scoring.bootstrap_samples, scoring.seed
                ),
            )
    night.log("Hết chuỗi")
