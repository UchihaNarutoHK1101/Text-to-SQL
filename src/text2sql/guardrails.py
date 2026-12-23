"""Chốt an toàn khi dùng GPU trên máy cá nhân.

Windows cho PyTorch tràn VRAM sang RAM rồi xuống pagefile, làm cả máy đơ thay vì báo lỗi. Các
chốt ở đây buộc chương trình tự dừng trước khi tới mức đó.
"""

import ctypes
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from text2sql.config import SafetyConfig, load_config
from text2sql.paths import PROJECT_ROOT, free_gb

GB = 1024**3


UNSAFE_EXIT = 75  # Mã thoát để tiến trình cha biết đây là dừng an toàn, không phải lỗi


class UnsafeError(RuntimeError):
    pass


@dataclass(frozen=True)
class MachineState:
    ram_free_gb: float
    commit_free_gb: float  # Phần RAM cộng pagefile còn cấp phát được
    vram_free_gb: float
    system_disk_free_gb: float
    project_disk_free_gb: float


def _windows_memory() -> tuple[float, float]:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total", "free", "page_total", "page_free", "v_total", "v_free", "ext")
        ]

    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Không đọc được bộ nhớ trống")
    return status.free / GB, status.page_free / GB


def _vram_free_gb() -> float:
    done = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return float(done.stdout.split()[0]) / 1024


def read_state() -> MachineState:
    if sys.platform != "win32":
        raise OSError("Chốt an toàn này chỉ đọc được số đo của Windows")
    ram, commit = _windows_memory()
    return MachineState(ram, commit, _vram_free_gb(), free_gb(Path("C:/")), free_gb(PROJECT_ROOT))


def load_safety() -> SafetyConfig:
    return load_config(PROJECT_ROOT / "configs" / "safety.yaml", SafetyConfig)


def problems(state: MachineState, limits: SafetyConfig, starting: bool) -> list[str]:
    """Các mức bị vi phạm. VRAM trống chỉ xét lúc bắt đầu, vì khi chạy chính mình đang dùng nó."""
    ram = limits.start_ram_gb if starting else limits.run_ram_gb
    commit = limits.start_commit_gb if starting else limits.run_commit_gb
    checks = [
        ("RAM trống", state.ram_free_gb, ram),
        ("bộ nhớ còn cấp phát được", state.commit_free_gb, commit),
        ("ổ C trống", state.system_disk_free_gb, limits.system_disk_gb),
        ("ổ dự án trống", state.project_disk_free_gb, limits.project_disk_gb),
    ]
    if starting:
        checks.append(("VRAM trống", state.vram_free_gb, limits.start_vram_gb))
    return [
        f"{name} {value:.1f} GB, cần {least:.1f} GB"
        for name, value, least in checks
        if value < least
    ]


def wait_until_safe(
    limits: SafetyConfig,
    log: Callable[[str], None],
    read: Callable[[], MachineState] = read_state,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Chờ máy rảnh. Quá thời gian chờ thì dừng gọn, không cố chạy."""
    waited = 0.0
    while found := problems(read(), limits, starting=True):
        if waited >= limits.wait_minutes * 60:
            raise UnsafeError("Máy không đủ chỗ để chạy: " + "; ".join(found))
        if waited == 0:
            log("Chờ máy rảnh: " + "; ".join(found))
        sleep(30)
        waited += 30


class Watchdog:
    """Báo cần dừng khi máy thiếu bộ nhớ vài lần đo liên tiếp, bỏ qua một lần tụt thoáng qua."""

    def __init__(self, limits: SafetyConfig, read: Callable[[], MachineState] = read_state):
        self.limits, self.read, self.strikes, self.last = limits, read, 0, 0.0

    def check(self, now: float) -> str | None:
        if now - self.last < self.limits.check_seconds:
            return None
        self.last = now
        found = problems(self.read(), self.limits, starting=False)
        self.strikes = self.strikes + 1 if found else 0
        return "; ".join(found) if self.strikes >= self.limits.strikes else None


def limit_process(limits: SafetyConfig) -> None:
    """Trần VRAM cho PyTorch và nhường CPU cho chương trình khác. Vượt trần thì báo lỗi."""
    import torch

    total = torch.cuda.get_device_properties(0).total_memory / GB
    torch.cuda.set_per_process_memory_fraction(min(1.0, limits.vram_cap_gb / total), 0)
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x00004000)
