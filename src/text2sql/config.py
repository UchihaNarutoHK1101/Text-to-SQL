"""Đọc và kiểm tra file YAML trong configs/."""

from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

ConfigT = TypeVar("ConfigT", bound=BaseModel)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCheckConfig(StrictModel):
    name: str
    model: str
    prompt: str
    max_new_tokens: int = 128
    download_gb: float


class DownloadConfig(StrictModel):
    connections: int
    chunk_mb: int


class SourceConfig(StrictModel):
    url: str
    bytes: int


class ExecutionConfig(StrictModel):
    timeout_s: float
    workers: int
    row_limit: int


class SchemaConfig(StrictModel):
    example_values: int
    example_chars: int
    scan_rows: int
    short_description_chars: int
    token_budget: int


class SplitConfig(StrictModel):
    val_databases: int
    val_fraction: float
    val_max_db_gb: float
    smoke_questions: int
    grpo_databases: int
    grpo_max_db_gb: float
    keep_max_gb: float


class DataConfig(StrictModel):
    name: str
    seed: int
    min_free_gb: float
    tokenizer: str
    download: DownloadConfig
    sources: dict[str, SourceConfig]
    execution: ExecutionConfig
    schemas: SchemaConfig
    max_seq_len: int
    split: SplitConfig


class SchemaFormat(StrictModel):
    """Phần nào của schema được đưa vào prompt."""

    descriptions: bool
    examples: bool


class RunConfig(StrictModel):
    name: str
    model: str
    adapter: str | None = None
    precision: Literal["nf4", "bf16"]
    batch_size: int  # Tối đa
    batch_tokens: int  # Tổng token của một lô, kể cả phần đệm và phần sẽ sinh
    max_new_tokens: int
    # Hai trường này phải ghi rõ: Qwen mặc định do_sample=True và repetition_penalty > 1,
    # mức phạt đó vẫn có hiệu lực khi greedy và phạt cả việc chép tên cột từ schema.
    do_sample: bool
    repetition_penalty: float
    stop_after_sql: bool  # Dừng khi khối ```sql đầu tiên đã đóng
    prompt: str
    schema_format: SchemaFormat


class LoraSettings(StrictModel):
    r: int
    alpha: int
    dropout: float
    target_modules: str | list[str]


class TrainSettings(StrictModel):
    samples: int | None  # None: toàn bộ tập train
    max_seq_len: int
    epochs: float
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    max_grad_norm: float
    per_device_batch_size: int
    gradient_accumulation: int
    gradient_checkpointing: bool
    checkpoint_every_n_layers: int = 1
    save_steps: int  # Lưu trạng thái để chạy tiếp khi bị ngắt


class SelectSettings(StrictModel):
    split: Literal["val", "smoke"]
    every_epoch_fraction: float
    stop_after_drops: int  # Dừng khi EX giảm từng này lần liên tiếp
    batch_size: int
    batch_tokens: int
    max_new_tokens: int


class SftConfig(StrictModel):
    name: str
    seed: int
    model: str
    precision: Literal["nf4", "bf16"]  # Kiểu số của model gốc lúc train
    prompt: str
    schema_format: SchemaFormat
    lora: LoraSettings
    train: TrainSettings
    select: SelectSettings


class RewardConfig(StrictModel):
    timeout_s: float
    row_limit: int  # Kết quả dài hơn thì coi là lỗi, để không hết RAM
    workers: int


class PoolSettings(StrictModel):
    """Chọn câu vừa sức từ các database dành cho GRPO, đều thuộc tập train."""

    max_gold_rows: int
    max_gold_seconds: float
    samples: int  # Số lần model gốc viết thử mỗi câu
    min_correct: int
    max_correct: int
    max_questions: int
    batch_size: int
    batch_tokens: int


class GrpoTrainSettings(StrictModel):
    steps: int
    prompts_per_step: int
    generations: int  # Số câu SQL viết thử cho mỗi câu hỏi
    per_device_batch_size: int
    max_new_tokens: int
    temperature: float
    learning_rate: float
    warmup_steps: int
    max_grad_norm: float
    checkpoint_every_n_layers: int
    save_steps: int


class GrpoSelectSettings(StrictModel):
    split: Literal["val", "smoke"]
    every_steps: int
    stop_after_drops: int
    batch_size: int
    batch_tokens: int
    max_new_tokens: int


class GrpoConfig(StrictModel):
    name: str
    seed: int
    model: str
    adapter: str  # Bản SFT để học tiếp
    prompt: str
    schema_format: SchemaFormat
    reward: RewardConfig
    pool: PoolSettings
    train: GrpoTrainSettings
    select: GrpoSelectSettings


class SafetyConfig(StrictModel):
    vram_cap_gb: float
    start_vram_gb: float
    start_ram_gb: float
    run_ram_gb: float
    start_commit_gb: float
    run_commit_gb: float
    system_disk_gb: float
    project_disk_gb: float
    check_seconds: float
    strikes: int
    wait_minutes: float


class NightConfig(StrictModel):
    """Chuỗi chạy qua đêm. Mỗi giá trị là tên file trong configs/."""

    name: str
    small_base: str  # Chấm 0.5B gốc
    schema_trials: list[str]  # Cách đầu tiên được giữ nếu cách sau không hơn rõ ràng
    small: str
    large: str
    large_base_runs: list[str]  # Run M0 đã chấm, cùng thứ tự với schema_trials


class RepairConfig(StrictModel):
    name: str
    prompt: str
    max_attempts: int  # Tính cả lần viết đầu


class ScoringConfig(StrictModel):
    name: str
    timeout_s: float
    workers: int
    row_limit: int
    bootstrap_samples: int
    seed: int


def load_config(path: Path, schema: type[ConfigT]) -> ConfigT:
    return schema.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
