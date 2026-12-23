"""Khảo sát máy: GPU, VRAM, CUDA, ổ đĩa, WSL2."""

import importlib.util
import platform
import re
import subprocess
from pathlib import Path

from text2sql.paths import PROJECT_ROOT, free_gb

GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=name,memory.total,memory.used,driver_version",
    "--format=csv,noheader,nounits",
]


def run_command(args: list[str]) -> str | None:
    """Trả stdout, hoặc None khi lệnh không có, lỗi hay quá lâu."""
    try:
        done = subprocess.run(args, capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    # wsl.exe in ra UTF-16, các lệnh khác in ra UTF-8.
    encoding = "utf-16-le" if b"\x00" in done.stdout else "utf-8"
    return done.stdout.decode(encoding, errors="replace").strip()


def parse_gpus(output: str) -> list[dict[str, str]]:
    keys = ("name", "vram_total_mb", "vram_used_mb", "driver")
    rows = (line.split(",") for line in output.splitlines() if line.strip())
    return [dict(zip(keys, (cell.strip() for cell in row), strict=True)) for row in rows]


def parse_cuda_version(output: str) -> str | None:
    match = re.search(r"CUDA[^|]*?Version:\s*([\d.]+)", output)
    return match.group(1) if match else None


def torch_status() -> str:
    if importlib.util.find_spec("torch") is None:
        return "chưa cài"
    import torch

    if not torch.cuda.is_available():
        return f"{torch.__version__}, không thấy CUDA"
    return f"{torch.__version__}, CUDA {torch.version.cuda}, bf16: {torch.cuda.is_bf16_supported()}"


def collect_report() -> list[tuple[str, str]]:
    report = [
        ("Hệ điều hành", platform.platform()),
        ("Python", platform.python_version()),
    ]
    gpu_output = run_command(GPU_QUERY)
    gpus = parse_gpus(gpu_output) if gpu_output else []
    if not gpus:
        report.append(("GPU", "không đọc được nvidia-smi"))
    for gpu in gpus:
        report.append(
            (
                "GPU",
                f"{gpu['name']}, VRAM {gpu['vram_total_mb']} MB "
                f"(đang dùng {gpu['vram_used_mb']} MB), driver {gpu['driver']}",
            )
        )
    if gpus:
        cuda = parse_cuda_version(run_command(["nvidia-smi"]) or "")
        report.append(("CUDA tối đa của driver", cuda or "không đọc được"))
    report.append(("PyTorch", torch_status()))
    for label, path in (("Ổ chứa dự án", PROJECT_ROOT), ("Ổ thư mục người dùng", Path.home())):
        report.append((label, f"{path.anchor} còn {free_gb(path):.1f} GB"))
    if platform.system() == "Windows":
        distros = run_command(["wsl", "--list", "--verbose"])
        report.append(("WSL", distros or "chưa có bản Linux nào"))
    return report
