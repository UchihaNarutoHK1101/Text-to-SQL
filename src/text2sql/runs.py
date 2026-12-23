"""Thư mục kết quả của mỗi lần chạy: runs/<ngày-giờ>_<tên>/."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from text2sql.paths import PROJECT_ROOT

PREDICTION_FIELDS = {"id", "db_id", "sql", "raw", "seconds", "new_tokens", "attempts"}


def git_commit() -> str | None:
    """Mã commit hiện tại, None khi chưa phải kho git."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def create_run(root: Path, name: str, config: dict, meta: dict) -> Path:
    folder = root / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    folder.mkdir(parents=True)
    return write_run(folder, name, config, meta)


def write_run(folder: Path, name: str, config: dict, meta: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    write_json(folder / "meta.json", {"name": name, "git_commit": git_commit(), **meta})
    return folder


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def append_line(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_prediction(folder: Path, row: dict) -> None:
    """Chỉ nhận đúng các trường của model, nên đáp án không thể lọt vào file dự đoán."""
    if unknown := row.keys() - PREDICTION_FIELDS:
        raise ValueError(f"Trường không được phép trong dự đoán: {sorted(unknown)}")
    append_line(folder / "predictions.jsonl", row)


def read_lines(path: Path) -> list[dict]:
    """Đọc các dòng đã ghi. Dòng cuối có thể dở dang nếu lần chạy trước bị ngắt: cắt bỏ nó."""
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):
        with path.open("r+b") as file:
            file.truncate(end)
    return [json.loads(line) for line in data[:end].decode("utf-8").splitlines()]
