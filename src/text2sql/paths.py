"""Đường dẫn của dự án và kiểm tra dung lượng ổ đĩa."""

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache"
MIN_FREE_GB = 8.0


class NotEnoughDiskError(RuntimeError):
    pass


def use_project_cache() -> None:
    """Đưa cache của Hugging Face vào dự án. Phải gọi trước khi import transformers."""
    os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


def require_free_space(needed_gb: float, path: Path = PROJECT_ROOT) -> None:
    """Dừng nếu tải hoặc giải nén `needed_gb` sẽ để lại ít hơn 8 GB trống."""
    free = free_gb(path)
    if free - needed_gb < MIN_FREE_GB:
        raise NotEnoughDiskError(
            f"Cần {needed_gb:.1f} GB và chừa {MIN_FREE_GB:.0f} GB, "
            f"nhưng {path} chỉ còn {free:.1f} GB."
        )
