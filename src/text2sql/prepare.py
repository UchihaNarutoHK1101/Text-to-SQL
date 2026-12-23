"""Lệnh `text2sql data prepare`: biến file nén BIRD thành data/processed/.

Bản train được giải nén lần lượt từng database để không đầy ổ đĩa. Mỗi database xong thì ghi
một file trong processed/parts/, nên bị ngắt thì lần sau chạy tiếp từ database còn thiếu.
"""

import json
import shutil
import statistics
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import yaml

from text2sql import dataset
from text2sql.config import DataConfig
from text2sql.executor import columns_read, run_sql
from text2sql.paths import free_gb
from text2sql.prompting import build_messages, format_answer
from text2sql.schema import Schema, fit_schema, line_counter, read_schema, render_schema
from text2sql.tokens import TokenCounter
from text2sql.types import Example

Log = Callable[[str], None]
GB = 1024**3


class Workspace:
    """Mọi đường dẫn dữ liệu, tính từ thư mục data/."""

    def __init__(self, data_dir: Path, splits_file: Path):
        self.dev = data_dir / "raw" / "dev"
        self.train = data_dir / "raw" / "train"
        self.train_databases = self.train / "train_databases"
        self.processed = data_dir / "processed"
        self.schemas = self.processed / "schemas"
        self.parts = self.processed / "parts"
        self.splits_file = splits_file

    def database(self, split: str, db_id: str) -> Path:
        folder = self.dev / "dev_databases" if split == "test" else self.train_databases
        return folder / db_id / f"{db_id}.sqlite"


# --- File nén ----------------------------------------------------------------


def members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return [
        i
        for i in archive.infolist()
        if not i.is_dir() and "__MACOSX" not in i.filename and not i.filename.endswith(".DS_Store")
    ]


def target_path(root: Path, name: str) -> Path:
    """Nơi giải nén một file. Chặn đường dẫn thoát ra ngoài `root`."""
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise ValueError(f"Đường dẫn không an toàn trong file nén: {name}")
    return target


def extract(
    archive: zipfile.ZipFile, items: Iterable[zipfile.ZipInfo], root: Path, reserve_gb: float
) -> list[Path]:
    items = list(items)
    targets = [target_path(root, i.filename) for i in items]
    root.mkdir(parents=True, exist_ok=True)
    pending = [
        (item, target)
        for item, target in zip(items, targets, strict=True)
        if not target.exists() or target.stat().st_size != item.file_size
    ]
    needed = sum(item.file_size for item, _ in pending) / GB
    if pending and free_gb(root) - needed < reserve_gb:
        raise OSError(f"Cần {needed:.1f} GB và chừa {reserve_gb:g} GB, không đủ chỗ")
    for item, target in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        fresh = target.with_name(target.name + ".tmp")
        with archive.open(item) as source, fresh.open("wb") as out:
            shutil.copyfileobj(source, out, 4 * 1024**2)
        fresh.replace(target)
    return targets


def by_database(archive: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    """Gom file theo database: <thư mục gốc>/<db_id>/..."""
    groups: dict[str, list[zipfile.ZipInfo]] = {}
    for item in members(archive):
        parts = PurePosixPath(item.filename).parts
        if len(parts) >= 3:
            groups.setdefault(parts[1], []).append(item)
    return groups


def remove_extracted(files: Iterable[Path], root: Path) -> None:
    """Xóa đúng các file vừa giải nén, rồi các thư mục đã rỗng. Không xóa cả cây thư mục."""
    folders = set()
    for file in files:
        if not file.is_relative_to(root.resolve()):
            raise ValueError(f"Không xóa file ngoài {root}: {file}")
        file.unlink(missing_ok=True)
        folders.add(file.parent)
        if file.parent.parent != root.resolve():
            folders.add(file.parent.parent)
    for folder in sorted(folders, key=lambda p: -len(p.parts)):
        if folder != root.resolve() and folder.exists() and not any(folder.iterdir()):
            folder.rmdir()


# --- Xử lý một database ------------------------------------------------------


def save_schema(
    db_id: str, db_path: Path, space: Workspace, config: DataConfig, tokens: TokenCounter
) -> Schema:
    options = config.schemas
    schema = read_schema(
        db_id,
        db_path,
        db_path.parent / "database_description",
        example_values=options.example_values,
        example_chars=options.example_chars,
        scan_rows=options.scan_rows,
    )
    schema.full_tokens = tokens.text(render_schema(schema))
    space.schemas.mkdir(parents=True, exist_ok=True)
    path = space.schemas / f"{db_id}.json"
    path.write_text(schema.model_dump_json(indent=1), encoding="utf-8")
    return schema


def load_schema(space: Workspace, db_id: str) -> Schema:
    path = space.schemas / f"{db_id}.json"
    return Schema.model_validate_json(path.read_text(encoding="utf-8"))


def run_gold(examples: list[Example], db_path: Path, config: DataConfig) -> list[dict]:
    """Chạy SQL chuẩn của tập train và val để biết câu nào hỏng."""
    limits = config.execution

    def one(example: Example) -> dict:
        result = run_sql(db_path, example.sql, limits.timeout_s, None, limits.row_limit)
        return {
            **asdict(example),
            "gold_status": result.status,
            "gold_error": result.error,
            "gold_rows": len(result.rows),
            "gold_seconds": round(result.seconds, 3),
        }

    with ThreadPoolExecutor(limits.workers) as pool:
        records = list(pool.map(one, examples))
    # Timeout khi chạy song song có thể do tranh CPU, nên chạy lại riêng từng câu.
    return [
        one(e) if r["gold_status"] == "timeout" else r
        for e, r in zip(examples, records, strict=True)
    ]


# --- Dev và train ------------------------------------------------------------


def prepare_dev(space: Workspace, config: DataConfig, tokens: TokenCounter, log: Log) -> None:
    with zipfile.ZipFile(space.dev / "dev.zip") as outer:
        items = members(outer)
        for item in items:  # Bỏ thư mục dev_<ngày> ở ngoài cùng
            item.filename = PurePosixPath(*PurePosixPath(item.filename).parts[1:]).as_posix()
        extract(outer, items, space.dev, config.min_free_gb)
    with zipfile.ZipFile(space.dev / "dev_databases.zip") as inner:
        extract(inner, members(inner), space.dev, config.min_free_gb)
    examples = dataset.load_bird(space.dev / "dev.json", "test")
    for db_id in sorted({e.db_id for e in examples}):
        schema = save_schema(db_id, space.database("test", db_id), space, config, tokens)
        log(f"{db_id}: {len(schema.tables)} bảng, {schema.full_tokens} token")
    dataset.write_jsonl(space.processed / "test.jsonl", dataset.rows_without_answers(examples))


def open_train(space: Workspace, config: DataConfig) -> zipfile.ZipFile:
    """Giải nén các file nhỏ và train_databases.zip, rồi mở file lồng."""
    with zipfile.ZipFile(space.train / "train.zip") as outer:
        items = members(outer)
        for item in items:
            item.filename = PurePosixPath(item.filename).name
        extract(outer, items, space.train, config.min_free_gb)
    return zipfile.ZipFile(space.train / "train_databases.zip")


def make_splits(
    space: Workspace, config: DataConfig, sizes: dict[str, int], examples: list[Example]
) -> dataset.Splits:
    """Đọc configs/splits.yaml, chưa có thì chọn bằng seed rồi ghi ra."""
    if space.splits_file.exists():
        return dataset.load_splits(space.splits_file)
    rule = config.split
    val, grpo = dataset.choose_splits(
        dict(Counter(e.db_id for e in examples)),
        {db: size / GB for db, size in sizes.items()},
        seed=config.seed,
        val_databases=rule.val_databases,
        val_fraction=rule.val_fraction,
        val_max_db_gb=rule.val_max_db_gb,
        grpo_databases=rule.grpo_databases,
        grpo_max_db_gb=rule.grpo_max_db_gb,
        keep_max_gb=rule.keep_max_gb,
    )
    in_val = [e for e in examples if e.db_id in val]
    smoke = dataset.choose_smoke(in_val, rule.smoke_questions, config.seed)
    splits = dataset.Splits(seed=config.seed, val=val, grpo=grpo, smoke_ids=smoke)
    save_splits(space, splits)
    return splits


def save_splits(space: Workspace, splits: dataset.Splits) -> None:
    header = (
        "# Do `text2sql data prepare` chọn bằng seed, chỉ dựa vào số câu và dung lượng database.\n"
        "# Đã cố định, không sửa tay. Database không có ở đây thuộc tập train.\n"
    )
    body = yaml.safe_dump(splits.model_dump(), allow_unicode=True, sort_keys=False)
    space.splits_file.write_text(header + body, encoding="utf-8")


def prepare_train(space: Workspace, config: DataConfig, tokens: TokenCounter, log: Log) -> None:
    space.parts.mkdir(parents=True, exist_ok=True)
    with open_train(space, config) as inner:
        groups = by_database(inner)
        examples = dataset.load_bird(space.train / "train.json", "train")
        wanted = sorted({e.db_id for e in examples})
        if missing := set(wanted) - groups.keys():
            raise ValueError(f"File nén thiếu database: {sorted(missing)}")
        sizes = {db: sum(i.file_size for i in groups[db]) for db in wanted}
        splits = make_splits(space, config, sizes, examples)
        keep = {*splits.val, *splits.grpo}
        skipped = []
        for number, db_id in enumerate(wanted, 1):
            part = space.parts / f"{db_id}.json"
            files = [target_path(space.train, i.filename) for i in groups[db_id]]
            if not part.exists():
                size = sizes[db_id] / GB
                if free_gb(space.train) - size < config.min_free_gb:
                    log(f"[{number}/{len(wanted)}] {db_id}: BỎ QUA, cần {size:.1f} GB")
                    skipped.append(db_id)
                    continue
                extract(inner, groups[db_id], space.train, config.min_free_gb)
                db_path = space.database("train", db_id)
                schema = save_schema(db_id, db_path, space, config, tokens)
                records = run_gold([e for e in examples if e.db_id == db_id], db_path, config)
                fresh = part.with_suffix(".tmp")
                fresh.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
                fresh.replace(part)
                log(
                    f"[{number}/{len(wanted)}] {db_id}: {size:.2f} GB, "
                    f"{schema.full_tokens} token, {dataset.count_by(records, 'gold_status')}, "
                    f"ổ đĩa còn {free_gb(space.train):.1f} GB"
                )
            if db_id not in keep:
                remove_extracted(files, space.train)
        if skipped != splits.skipped:
            splits.skipped = skipped
            save_splits(space, splits)
    finish_train(space, config, tokens, examples, splits, log)


# --- Lọc và thống kê ---------------------------------------------------------


def fit_all(
    rows: list[dict], space: Workspace, config: DataConfig, tokens: TokenCounter
) -> Iterable[tuple[dict, Schema, object]]:
    count, schemas = line_counter(tokens.text), {}
    for row in rows:
        db_id = row["db_id"]
        schema = schemas.setdefault(db_id, None) or load_schema(space, db_id)
        schemas[db_id] = schema
        yield (
            row,
            schema,
            fit_schema(
                schema,
                row["question"],
                row["evidence"],
                config.schemas.token_budget,
                count,
                config.schemas.short_description_chars,
            ),
        )


def finish_train(
    space: Workspace,
    config: DataConfig,
    tokens: TokenCounter,
    examples: list[Example],
    splits: dataset.Splits,
    log: Log,
) -> None:
    records = {}
    for part in sorted(space.parts.glob("*.json")):
        for record in json.loads(part.read_text(encoding="utf-8")):
            records[record["id"]] = record
    duplicates = dataset.find_duplicates(examples)
    held_out = {dataset.question_key(e.question) for e in examples if e.db_id in splits.val}
    held_out |= {
        dataset.question_key(r["question"])
        for r in dataset.read_jsonl(space.processed / "test.jsonl")
    }

    train, val, dropped = [], [], []
    rows = [records[e.id] for e in examples if e.id in records]
    for row, _, fitted in fit_all(rows, space, config, tokens):
        prompt = tokens.prompt(build_messages(fitted.text, row["evidence"], row["question"]))
        # Cộng 1 cho token kết thúc.
        row["tokens"] = prompt + tokens.text(format_answer(row["sql"])) + 1
        row["schema_step"] = fitted.step
        if row["db_id"] in splits.val:
            row["duplicate"] = row["id"] in duplicates
            row["too_long"] = row["tokens"] > config.max_seq_len
            val.append(row)
            continue
        reason = None
        if row["gold_status"] not in ("ok", "empty"):
            reason = f"SQL chuẩn {row['gold_status']}"
        elif row["id"] in duplicates:
            reason = "trùng trong train"
        elif dataset.question_key(row["question"]) in held_out:
            reason = "trùng câu hỏi với val/test"
        elif row["tokens"] > config.max_seq_len:
            reason = "quá dài"
        if reason:
            dropped.append({**row, "reason": reason})
        else:
            # GRPO loại mẫu có kết quả rỗng, vì model dễ ăn gian bằng truy vấn luôn rỗng.
            row["grpo"] = row["db_id"] in splits.grpo and row["gold_status"] == "ok"
            train.append(row)

    dataset.write_jsonl(space.processed / "train.jsonl", train)
    dataset.write_jsonl(space.processed / "val.jsonl", val)
    dataset.write_jsonl(space.processed / "dropped.jsonl", dropped)
    smoke = set(splits.smoke_ids)
    dataset.write_jsonl(space.processed / "smoke.jsonl", (r for r in val if r["id"] in smoke))
    log(f"train {len(train)}, val {len(val)}, bỏ {len(dropped)}")


def missing_columns(sql: str, db_path: Path, schema: Schema, kept: Iterable) -> list[str]:
    """Cột SQL chuẩn cần mà schema rút gọn không còn. Chỉ để báo cáo, không để chọn cột."""
    known = {(t.name.lower(), c.name.lower()) for t in schema.tables for c in t.columns}
    kept_lower = {(t.lower(), c.lower()) for t, c in kept}
    used = {(t.lower(), c.lower()) for t, c in columns_read(db_path, sql)}
    return sorted(".".join(key) for key in (used & known) - kept_lower)


def percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    pick = {f"p{p}": ordered[min(len(ordered) - 1, len(ordered) * p // 100)] for p in (50, 90, 95)}
    return {"min": ordered[0], **pick, "max": ordered[-1], "mean": round(statistics.mean(ordered))}


def collect_stats(space: Workspace, config: DataConfig, tokens: TokenCounter) -> dict:
    stats: dict = {}
    schemas = [load_schema(space, p.stem) for p in sorted(space.schemas.glob("*.json"))]
    stats["schema_databases"] = len(schemas)
    stats["schema_full_tokens"] = percentiles([s.full_tokens for s in schemas])
    for split in ("train", "val", "test"):
        path = space.processed / f"{split}.jsonl"
        if not path.exists():
            continue
        rows = dataset.read_jsonl(path)
        entry = stats[split] = {
            "questions": len(rows),
            "databases": len({r["db_id"] for r in rows}),
        }
        if split == "test":
            entry["difficulty"] = dataset.count_by(rows, "difficulty")
            entry["by_database"] = dataset.count_by(rows, "db_id")
        else:
            entry["gold_status"] = dataset.count_by(rows, "gold_status")
            entry["prompt_and_sql_tokens"] = percentiles([r["tokens"] for r in rows])
        if split == "train":
            entry["grpo"] = sum(r["grpo"] for r in rows)
            continue
        steps, fitted_tokens, over, lost, unreadable = Counter(), [], 0, [], 0
        for row, schema, fitted in fit_all(rows, space, config, tokens):
            steps[fitted.step] += 1
            fitted_tokens.append(fitted.tokens)
            over += not fitted.fits
            if split == "val":
                try:
                    missing = missing_columns(
                        row["sql"], space.database("val", row["db_id"]), schema, fitted.kept
                    )
                except Exception as error:  # SQL chuẩn hỏng thì không đo được
                    unreadable += 1
                    lost.append({"id": row["id"], "error": str(error)})
                    continue
                if missing:
                    lost.append({"id": row["id"], "db_id": row["db_id"], "missing": missing})
        entry["schema_tokens_after_fit"] = percentiles(fitted_tokens)
        entry["schema_steps"] = {str(k): steps[k] for k in sorted(steps)}
        entry["over_budget"] = over
        if split == "val":
            measured = len(rows) - unreadable
            misses = sum("missing" in item for item in lost)
            entry["schema_recall"] = round(1 - misses / measured, 4) if measured else None
            entry["schema_recall_measured"] = measured
            entry["schema_recall_misses"] = lost
    dropped = space.processed / "dropped.jsonl"
    if dropped.exists():
        stats["dropped"] = dataset.count_by(dataset.read_jsonl(dropped), "reason")
    path = space.processed / "stats.json"
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
