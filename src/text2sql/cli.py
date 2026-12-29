"""Lệnh `text2sql`. Mỗi phase thêm lệnh của phase đó."""

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from text2sql import repair
from text2sql.config import (
    DataConfig,
    GrpoConfig,
    ModelCheckConfig,
    NightConfig,
    RepairConfig,
    RunConfig,
    ScoringConfig,
    SftConfig,
    load_config,
)
from text2sql.doctor import collect_report
from text2sql.download import download
from text2sql.evaluate import check_scorer, evaluate_run
from text2sql.guardrails import UNSAFE_EXIT, UnsafeError
from text2sql.model_check import generate_once
from text2sql.paths import PROJECT_ROOT
from text2sql.pipeline import (
    build_prompts,
    load_questions,
    run_predictions,
    start_or_resume,
)
from text2sql.prepare import (
    Workspace,
    collect_stats,
    load_schema,
    prepare_dev,
    prepare_train,
)
from text2sql.report import compare_runs
from text2sql.schema import fit_schema, line_counter, render_schema
from text2sql.tokens import load_token_counter

CONFIGS = PROJECT_ROOT / "configs"
SCORING = CONFIGS / "scoring.yaml"

app = typer.Typer(no_args_is_help=True, help="Fine-tune model nhỏ viết SQL trên BIRD.")
data_app = typer.Typer(no_args_is_help=True, help="Tải, lọc và thống kê dữ liệu BIRD.")
train_app = typer.Typer(no_args_is_help=True, help="Train và kiểm tra trước khi train.")
schema_app = typer.Typer(no_args_is_help=True, help="Xem schema đã lưu.")
app.add_typer(data_app, name="data")
app.add_typer(schema_app, name="schema")
app.add_typer(train_app, name="train")

DataConfigPath = Annotated[Path, typer.Option("--config", help="File YAML.")]


@app.callback()
def main() -> None:
    # Console Windows mặc định không phải UTF-8, in tiếng Việt sẽ lỗi.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


@app.command()
def doctor() -> None:
    """Báo GPU, VRAM, CUDA, ổ đĩa và WSL của máy này."""
    for label, value in collect_report():
        typer.echo(f"{label}: {value}")


@app.command("model-check")
def model_check(
    config: Annotated[Path, typer.Option(help="File YAML.")] = PROJECT_ROOT
    / "configs"
    / "model_check.yaml",
) -> None:
    """Tải model nhỏ và sinh thử một câu SQL."""
    result = generate_once(load_config(config, ModelCheckConfig))
    typer.echo(result.pop("text"))
    for key, value in result.items():
        typer.echo(f"{key}: {value}")


def workspace() -> Workspace:
    return Workspace(PROJECT_ROOT / "data", CONFIGS / "splits.yaml")


def check_split(split: str) -> str:
    if split not in ("dev", "train"):
        raise typer.BadParameter("Chỉ nhận dev hoặc train")
    return split


SplitOption = Annotated[str, typer.Option(callback=check_split, help="dev hoặc train.")]


@data_app.command("download")
def data_download(split: SplitOption, config: DataConfigPath = CONFIGS / "data.yaml") -> None:
    """Tải file nén của BIRD. Bị ngắt thì chạy lại để tải tiếp."""
    settings = load_config(config, DataConfig)
    source = settings.sources[split]
    typer.echo(f"{source.url}: {source.bytes / 1e9:.2f} GB")
    download(
        source.url,
        getattr(workspace(), split) / f"{split}.zip",
        source.bytes,
        connections=settings.download.connections,
        chunk_bytes=settings.download.chunk_mb * 1024**2,
    )


@data_app.command("prepare")
def data_prepare(split: SplitOption, config: DataConfigPath = CONFIGS / "data.yaml") -> None:
    """Lưu schema, chạy SQL chuẩn của train, lọc và chia tập. Phải chạy dev trước train."""
    settings = load_config(config, DataConfig)
    prepare = prepare_dev if split == "dev" else prepare_train
    prepare(workspace(), settings, load_token_counter(settings.tokenizer), typer.echo)


@data_app.command("stats")
def data_stats(config: DataConfigPath = CONFIGS / "data.yaml") -> None:
    """In số câu, lý do bỏ mẫu, độ dài schema và schema_recall trên val."""
    settings = load_config(config, DataConfig)
    stats = collect_stats(workspace(), settings, load_token_counter(settings.tokenizer))
    misses = stats.get("val", {}).pop("schema_recall_misses", [])
    typer.echo(json.dumps(stats, ensure_ascii=False, indent=2))
    if misses:
        typer.echo(f"{len(misses)} câu val thiếu cột, chi tiết ở data/processed/stats.json")


@schema_app.command("show")
def schema_show(
    db: Annotated[str, typer.Option(help="db_id.")],
    question: Annotated[str, typer.Option(help="Rút gọn schema theo câu hỏi này.")] = "",
    config: DataConfigPath = CONFIGS / "data.yaml",
) -> None:
    """In schema của một database, đúng như model nhìn thấy."""
    schema = load_schema(workspace(), db)
    if not question:
        typer.echo(render_schema(schema))
        typer.echo(f"\n{schema.full_tokens} token, chưa rút gọn")
        return
    settings = load_config(config, DataConfig)
    counter = line_counter(load_token_counter(settings.tokenizer).text)
    options = settings.schemas
    fitted = fit_schema(
        schema, question, "", options.token_budget, counter, options.short_description_chars
    )
    typer.echo(fitted.text)
    typer.echo(f"\n{fitted.tokens} token, bước rút gọn {fitted.step}")


ScoringPath = Annotated[Path, typer.Option("--config", help="File YAML.")]


def print_json(data: dict) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


@app.command("run")
def run_model(
    config: Annotated[Path, typer.Option(help="File trong configs/eval/.")],
    split: Annotated[str, typer.Option(help="val hoặc smoke.")],
    resume: Annotated[
        Path | None, typer.Option(help="Thư mục run bị ngắt hoặc muốn ghi vào.")
    ] = None,
) -> None:
    """Sinh SQL cho cả tập, ghi vào runs/<ngày-giờ>_<tên>_<tập>/."""
    from text2sql.inference.local import LocalGenerator

    settings = load_config(config, RunConfig)
    data = load_config(CONFIGS / "data.yaml", DataConfig)
    space = workspace()
    questions = load_questions(space, split)
    tokens = load_token_counter(settings.model)
    prompts = build_prompts(questions, space, data, settings, tokens)
    generator = LocalGenerator(settings)
    folder = start_or_resume(PROJECT_ROOT / "runs", settings, split, resume)
    typer.echo(f"Ghi vào {folder}")
    run_predictions(folder, prompts, generator, settings, typer.echo)


SftConfigPath = Annotated[Path, typer.Option("--config", help="File configs/sft_*.yaml.")]


@train_app.command("sft")
def train_sft(
    config: SftConfigPath,
    folder: Annotated[Path | None, typer.Option(help="Chạy tiếp hoặc ghi vào đây.")] = None,
) -> None:
    """Train, chấm mỗi phần epoch, giữ bản có EX cao nhất ở <folder>/best."""
    from text2sql.training.loop import train_and_select

    settings = load_config(config, SftConfig)
    print_json(train_and_select(settings, PROJECT_ROOT / "runs", folder, typer.echo))


@train_app.command("segment", hidden=True)
def train_segment(folder: Path, until: int) -> None:
    """Train tiếp tới đúng bước `until` rồi thoát, để trả VRAM cho lúc chấm."""
    from text2sql.training.sft import train_until

    train_until(load_config(folder / "config.yaml", SftConfig), folder, until, typer.echo)


@train_app.command("check-data")
def train_check_data(config: SftConfigPath) -> None:
    """In một mẫu đã che prompt và kiểm tra độ dài, token kết thúc của mọi mẫu."""
    from text2sql.training.sft import check_data

    check_data(load_config(config, SftConfig), typer.echo)


@train_app.command("probe")
def train_probe(config: SftConfigPath, steps: int = 20, longest: bool = False) -> None:
    """Chạy vài bước để đo giây mỗi bước và VRAM đỉnh. Không lưu gì."""
    from text2sql.training.sft import probe

    print_json(probe(load_config(config, SftConfig), steps, longest))


@train_app.command("overfit")
def train_overfit(config: SftConfigPath, count: int = 20, steps: int = 60) -> None:
    """Train trên vài mẫu rồi bắt model viết lại. Không thuộc nổi nghĩa là code có lỗi."""
    from text2sql.training.sft import overfit

    print_json(overfit(load_config(config, SftConfig), count, steps))


GrpoConfigPath = Annotated[Path, typer.Option("--config", help="File configs/grpo_*.yaml.")]


@train_app.command("grpo-pool")
def train_grpo_pool(
    config: GrpoConfigPath,
    folder: Annotated[Path, typer.Option(help="Chạy lại cùng thư mục để đi tiếp.")],
    limit: Annotated[int | None, typer.Option(help="Chỉ thử từng này câu.")] = None,
) -> None:
    """Cho model viết thử mỗi câu nhiều lần, giữ câu lúc đúng lúc sai."""
    from text2sql.training.grpo import build_pool

    print_json(build_pool(load_config(config, GrpoConfig), folder, limit, typer.echo))


@train_app.command("grpo")
def train_grpo(
    config: GrpoConfigPath,
    pool: Annotated[Path, typer.Option(help="Thư mục của grpo-pool.")],
    folder: Annotated[Path, typer.Option(help="Chạy lại cùng thư mục để đi tiếp.")],
) -> None:
    """Học tăng cường, chấm val định kỳ, giữ bản có EX cao nhất ở <folder>/best."""
    from text2sql.training.grpo import train_and_select

    print_json(train_and_select(load_config(config, GrpoConfig), pool, folder, typer.echo))


@train_app.command("grpo-segment", hidden=True)
def train_grpo_segment(folder: Path, until: int) -> None:
    """Train tiếp tới đúng bước `until` rồi thoát, để trả VRAM cho lúc chấm."""
    from text2sql.training.grpo import train_until

    train_until(load_config(folder / "config.yaml", GrpoConfig), folder, until, typer.echo)


@train_app.command("grpo-probe")
def train_grpo_probe(
    config: GrpoConfigPath,
    pool: Annotated[Path, typer.Option(help="Thư mục của grpo-pool.")],
    folder: Annotated[Path, typer.Option(help="Nơi ghi các câu model viết.")],
    steps: int = 15,
) -> None:
    """Chạy vài bước để đo thời gian, VRAM và điểm thưởng. Không lưu model."""
    from text2sql.training.grpo import probe

    print_json(probe(load_config(config, GrpoConfig), pool, folder, steps, typer.echo))


@train_app.command("night")
def train_night(
    config: Annotated[Path, typer.Option(help="File configs/night*.yaml.")],
    folder: Annotated[Path, typer.Option(help="Thư mục của chuỗi, chạy lại để đi tiếp.")],
) -> None:
    """Chạy cả chuỗi thí nghiệm. Bước đã xong thì bỏ qua."""
    from text2sql.training.night import run_night

    run_night(load_config(config, NightConfig), folder, load_config(SCORING, ScoringConfig))


@app.command("eval")
def eval_run(
    run: Annotated[Path, typer.Option(help="Thư mục runs/<tên>.")],
    config: ScoringPath = CONFIGS / "scoring.yaml",
) -> None:
    """Chấm một lần chạy, ghi eval.jsonl và summary.json."""
    print_json(evaluate_run(run, workspace(), load_config(config, ScoringConfig)))


@app.command("repair")
def repair_run(
    run: Annotated[Path, typer.Option(help="Run đã có lần viết đầu.")],
    config: Annotated[Path, typer.Option(help="File YAML.")] = CONFIGS / "repair.yaml",
    folder: Annotated[Path | None, typer.Option(help="Thư mục sửa lỗi bị ngắt, chạy tiếp.")] = None,
    limit: Annotated[int | None, typer.Option(help="Chỉ sửa từng này câu, để đo thử.")] = None,
) -> None:
    """Cho model viết lại các SQL chạy lỗi, ghi thành một run mới. Không đọc đáp án."""
    from text2sql.inference.local import LocalGenerator

    settings = load_config(run / "config.yaml", RunConfig)
    result = repair.repair_run(
        run,
        folder,
        PROJECT_ROOT / "runs",
        load_config(config, RepairConfig),
        settings,
        load_config(SCORING, ScoringConfig),
        load_config(CONFIGS / "data.yaml", DataConfig),
        workspace(),
        load_token_counter(settings.model),
        lambda: LocalGenerator(settings),
        typer.echo,
        limit,
    )
    typer.echo(f"Ghi vào {result}")


@app.command("repair-report")
def repair_report(run: Annotated[Path, typer.Option(help="Run sửa lỗi đã chấm.")]) -> None:
    """Cứu được bao nhiêu câu, làm hỏng bao nhiêu, theo loại lỗi, lần thử và database."""
    print_json(repair.repair_report(run))


@app.command()
def compare(first: Path, second: Path, config: ScoringPath = CONFIGS / "scoring.yaml") -> None:
    """So hai lần chạy đã chấm, bootstrap theo cặp trên cùng câu hỏi."""
    settings = load_config(config, ScoringConfig)
    try:
        print_json(compare_runs(first, second, settings.bootstrap_samples, settings.seed))
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error


@app.command("check-scorer")
def check_scorer_command(
    split: Annotated[str, typer.Option(help="val hoặc test.")],
    mode: Annotated[str, typer.Option(help="gold hoặc select1.")],
    config: ScoringPath = CONFIGS / "scoring.yaml",
) -> None:
    """Kiểm tra bộ chấm: SQL chuẩn phải gần 100%, SELECT 1 phải gần 0."""
    print_json(check_scorer(split, mode, workspace(), load_config(config, ScoringConfig)))


def run_cli() -> None:
    try:
        app()
    except UnsafeError as error:
        print(error, flush=True)
        sys.exit(UNSAFE_EXIT)


if __name__ == "__main__":
    run_cli()
