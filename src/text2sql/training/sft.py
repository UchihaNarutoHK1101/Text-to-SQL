"""Fine-tune bằng LoRA. Dữ liệu được tách token sẵn ở đây, trl chỉ còn việc train.

trl mặc định cắt mẫu ở 1024 token, tức là mất phần SQL mà không báo. Vì vậy mẫu quá dài làm
chương trình dừng ngay, không bao giờ bị cắt.
"""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from text2sql.config import DataConfig, SftConfig, load_config
from text2sql.dataset import read_jsonl
from text2sql.guardrails import UnsafeError, Watchdog, limit_process, load_safety, wait_until_safe
from text2sql.inference.local import disable_hub_kernels
from text2sql.paths import PROJECT_ROOT, free_gb, require_free_space, use_project_cache
from text2sql.pipeline import QUESTION_FIELDS, build_prompts
from text2sql.prepare import Workspace
from text2sql.prompting import format_answer
from text2sql.runs import append_line
from text2sql.tokens import TokenCounter

IGNORED = -100
CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
)
CHECKPOINT_GB = 3.0  # Dư cho hai checkpoint LoRA r=64 của bản 1.5B


@dataclass(frozen=True)
class Encoded:
    id: str
    input_ids: list[int]
    labels: list[int]


def encode_example(tokenizer, messages: list[dict], sql: str, end_id: int, limit: int, id: str):
    """Prompt đúng như lúc sinh, rồi SQL và một token kết thúc. Loss chỉ tính ở phần sau."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    answer = tokenizer(format_answer(sql), add_special_tokens=False)["input_ids"]
    if end_id in answer:
        raise ValueError(f"{id}: SQL đã chứa token kết thúc")
    answer = [*answer, end_id]
    if len(prompt) + len(answer) > limit:
        raise ValueError(f"{id}: {len(prompt) + len(answer)} token, quá {limit}. Không cắt SQL")
    return Encoded(id, prompt + answer, [IGNORED] * len(prompt) + answer)


def choose_rows(rows: list[dict], samples: int | None, seed: int) -> list[dict]:
    """Cùng seed và số lượng thì luôn ra cùng câu, để so các cấu hình với nhau."""
    rows = sorted(rows, key=lambda r: r["id"])
    return rows if samples is None else random.Random(seed).sample(rows, samples)


def load_tokenizer(model: str):
    use_project_cache()
    disable_hub_kernels()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


def build_examples(config: SftConfig, tokenizer, samples: int | None = None) -> list[Encoded]:
    data = load_config(PROJECT_ROOT / "configs" / "data.yaml", DataConfig)
    space = Workspace(PROJECT_ROOT / "data", PROJECT_ROOT / "configs" / "splits.yaml")
    rows = read_jsonl(space.processed / "train.jsonl")
    chosen = choose_rows(rows, samples or config.train.samples, config.seed)
    answers = {r["id"]: r["sql"] for r in chosen}
    questions = [{field: r[field] for field in QUESTION_FIELDS} for r in chosen]
    counter = TokenCounter(
        text=lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        prompt=lambda messages: 0,  # Chỉ dùng để xếp lô lúc sinh
    )
    prompts = build_prompts(questions, space, data, config, counter)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return [
        encode_example(
            tokenizer, messages, answers[q["id"]], end_id, config.train.max_seq_len, q["id"]
        )
        for q, messages, _ in prompts
    ]


def total_steps(config: SftConfig, examples: int) -> int:
    batch = config.train.per_device_batch_size * config.train.gradient_accumulation
    return math.ceil(config.train.epochs * math.ceil(examples / batch))


def latest_checkpoint(folder: Path) -> tuple[int, Path | None]:
    """Checkpoint đủ file có số bước lớn nhất. Bản ghi dở thì bỏ qua."""
    found = [
        (int(path.name.split("-")[1]), path)
        for path in (folder / "checkpoints").glob("checkpoint-*")
        if all((path / name).exists() for name in CHECKPOINT_FILES)
    ]
    return max(found, default=(0, None))


def load_model(config: SftConfig):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = None
    if config.precision == "nf4":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return AutoModelForCausalLM.from_pretrained(
        config.model,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": 0},
    )


def answer_loss(model, inputs: dict, items=None):
    """Loss trên riêng các token của câu trả lời.

    trl cần triton mới bỏ qua được token prompt. Windows không có triton, nên trl tính xác suất cả
    bảng từ vựng cho từng token prompt rồi mới bỏ đi, rất tốn VRAM và thời gian.
    """
    import torch.nn.functional as F

    labels = inputs["labels"]
    if labels.shape[0] != 1:
        raise ValueError("Loss này chỉ nhận mỗi lượt một mẫu")
    targets = labels[0, 1:]
    places = (targets != IGNORED).nonzero()[:, 0]
    logits = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        use_cache=False,
        logits_to_keep=places,
    ).logits[0]
    total = F.cross_entropy(logits.float(), targets[places], reduction="sum")
    return total / (len(places) if items is None else items)


def make_trainer(
    config: SftConfig,
    tokenizer,
    examples: list[Encoded],
    folder: Path,
    max_steps: int,
    on_log: Callable[[dict], None],
    stop_at: int | None = None,
    save: bool = True,
):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    settings, safety = config.train, load_safety()
    wait_until_safe(safety, print)
    limit_process(safety)
    watchdog = Watchdog(safety)

    class Progress(TrainerCallback):
        unsafe = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.started, self.first = time.perf_counter(), state.global_step

        def on_train_end(self, args, state, control, **kwargs):
            if self.unsafe:
                raise UnsafeError(f"Đã lưu bước {state.global_step} rồi dừng: {self.unsafe}")

        def on_substep_end(self, args, state, control, **kwargs):
            self.watch(control)

        def watch(self, control):
            if reason := watchdog.check(time.monotonic()):
                self.unsafe = reason  # Dừng ở cuối bước để kịp lưu checkpoint

        def on_step_end(self, args, state, control, **kwargs):
            self.watch(control)
            if self.unsafe:
                control.should_save = save
                control.should_training_stop = True
                return control
            if stop_at is not None and state.global_step >= stop_at:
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
                    "loss": logs["loss"],
                    "learning_rate": logs.get("learning_rate"),
                    "grad_norm": logs.get("grad_norm"),
                    "seconds_per_step": round(spent / (state.global_step - self.first), 3),
                    "peak_vram_mb": round(torch.cuda.max_memory_reserved() / 1024**2),
                    "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2),
                }
            )

    class AnswerOnlyTrainer(SFTTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs:
                raise NotImplementedError("Không dùng trl để chấm, xem evaluate.py")
            return answer_loss(model, inputs, num_items_in_batch)

    arguments = SFTConfig(
        output_dir=str(folder / "checkpoints"),
        seed=config.seed,
        max_steps=max_steps,
        max_length=settings.max_seq_len,
        packing=False,
        # Đệm thêm token làm attention phải dùng mask, rơi về cách tính chậm và tốn VRAM
        pad_to_multiple_of=None,
        per_device_train_batch_size=settings.per_device_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation,
        activation_checkpointing=settings.gradient_checkpointing,
        activation_checkpointing_kwargs={
            "use_reentrant": False,
            "every_n_layers": settings.checkpoint_every_n_layers,
        },
        learning_rate=settings.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=math.ceil(settings.warmup_ratio * max_steps),
        weight_decay=settings.weight_decay,
        max_grad_norm=settings.max_grad_norm,
        optim="adamw_torch_fused",
        bf16=True,
        logging_steps=min(10, max(1, max_steps // 5)),
        save_strategy="steps" if save else "no",
        save_steps=settings.save_steps,
        save_total_limit=1,
        report_to="none",
        dataset_num_proc=None,
    )
    lora = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    rows = [{"input_ids": e.input_ids, "labels": e.labels} for e in examples]
    trainer = AnswerOnlyTrainer(
        model=load_model(config),
        args=arguments,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[Progress()],
    )
    kept = sum(len(r) for r in trainer.train_dataset["input_ids"])
    if len(trainer.train_dataset) != len(rows) or kept != sum(len(r["input_ids"]) for r in rows):
        raise RuntimeError("trl đã bỏ hoặc cắt mẫu train")
    return trainer


def train_until(config: SftConfig, folder: Path, until: int, log: Callable[[str], None]) -> None:
    step, checkpoint = latest_checkpoint(folder)
    if step >= until:
        log(f"Đã có checkpoint ở bước {step}")
        return
    require_free_space(CHECKPOINT_GB)
    tokenizer = load_tokenizer(config.model)
    examples = build_examples(config, tokenizer)

    def on_log(row: dict) -> None:
        append_line(folder / "train_log.jsonl", row)
        log(
            f"bước {row['step']}/{until}, loss {row['loss']:.4f}, "
            f"{row['seconds_per_step']:.2f} giây/bước, VRAM {row['peak_vram_mb']} MB"
        )

    trainer = make_trainer(
        config, tokenizer, examples, folder, total_steps(config, len(examples)), on_log, until
    )
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if latest_checkpoint(folder)[0] < until:
        raise RuntimeError(f"Train xong mà chưa có checkpoint ở bước {until}")
    log(f"Xong bước {until}, ổ đĩa còn {free_gb(folder):.1f} GB")


# --- Kiểm tra trước khi train thật -------------------------------------------


def check_data(config: SftConfig, log: Callable[[str], None]) -> None:
    from transformers import GenerationConfig

    tokenizer = load_tokenizer(config.model)
    examples = build_examples(config, tokenizer)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stops = GenerationConfig.from_pretrained(config.model).eos_token_id
    for example in examples:
        answer = [t for t in example.labels if t != IGNORED]
        if answer[-1] != end_id or answer.count(end_id) != 1 or end_id not in stops:
            raise RuntimeError(f"{example.id}: token kết thúc sai")
    shown = sorted(examples, key=lambda e: len(e.input_ids))[len(examples) // 2]
    first = next(i for i, t in enumerate(shown.labels) if t != IGNORED)
    log(f"--- {shown.id}: bị che ({first} token) ---\n{tokenizer.decode(shown.input_ids[:first])}")
    log(f"--- được học ---\n{tokenizer.decode([t for t in shown.labels if t != IGNORED])}")
    lengths = sorted(len(e.input_ids) for e in examples)
    log(
        f"--- {len(examples)} mẫu, token trung bình {sum(lengths) / len(lengths):.0f}, "
        f"dài nhất {lengths[-1]}, {total_steps(config, len(examples))} bước ---"
    )


def probe(config: SftConfig, steps: int, longest: bool) -> dict:
    tokenizer = load_tokenizer(config.model)
    batch = config.train.per_device_batch_size * config.train.gradient_accumulation
    examples = build_examples(config, tokenizer)
    if longest:
        examples = sorted(examples, key=lambda e: -len(e.input_ids))[: batch * steps]
    rows: list[dict] = []
    trainer = make_trainer(
        config,
        tokenizer,
        examples,
        PROJECT_ROOT / ".cache" / "probe",
        steps,
        rows.append,
        save=False,
    )
    trainer.train()
    return {
        "steps": steps,
        "seconds_per_step": rows[-1]["seconds_per_step"],
        "peak_vram_mb": rows[-1]["peak_vram_mb"],
        "peak_allocated_mb": rows[-1]["peak_allocated_mb"],
        "loss": [r["loss"] for r in rows],
        "trainable_parameters": sum(
            p.numel() for p in trainer.model.parameters() if p.requires_grad
        ),
    }


def overfit(config: SftConfig, count: int, steps: int) -> dict:
    import torch

    tokenizer = load_tokenizer(config.model)
    examples = build_examples(config, tokenizer, count)
    rows: list[dict] = []
    trainer = make_trainer(
        config,
        tokenizer,
        examples,
        PROJECT_ROOT / ".cache" / "probe",
        steps,
        rows.append,
        save=False,
    )
    trainer.train()
    model = trainer.model.eval()
    model.gradient_checkpointing_disable()
    same = 0
    for example in examples:
        first = next(i for i, t in enumerate(example.labels) if t != IGNORED)
        prompt = torch.tensor([example.input_ids[:first]], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            output = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                do_sample=False,
                repetition_penalty=1.0,
                max_new_tokens=300,
                use_cache=True,
            )
        same += output[0, first:].tolist() == example.input_ids[first:]
    return {"examples": count, "written_back_exactly": same, "loss": [r["loss"] for r in rows]}
