import subprocess
from types import SimpleNamespace

from text2sql import doctor


def test_parse_gpus():
    gpus = doctor.parse_gpus("NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 512, 566.36\n")
    assert gpus == [
        {
            "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "vram_total_mb": "8188",
            "vram_used_mb": "512",
            "driver": "566.36",
        }
    ]


def test_parse_cuda_version():
    header = "| NVIDIA-SMI 566.36    Driver Version: 566.36    CUDA Version: 12.7     |"
    assert doctor.parse_cuda_version(header) == "12.7"
    assert doctor.parse_cuda_version("không có") is None


def test_run_command_returns_none_when_missing():
    assert doctor.run_command(["lenh-khong-ton-tai-123"]) is None


def test_run_command_decodes_wsl_utf16(monkeypatch):
    done = SimpleNamespace(stdout="Ubuntu  Stopped  2\r\n".encode("utf-16-le"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    assert doctor.run_command(["wsl"]) == "Ubuntu  Stopped  2"


def test_report_without_gpu(monkeypatch):
    monkeypatch.setattr(doctor, "run_command", lambda args: None)
    monkeypatch.setattr(doctor, "torch_status", lambda: "chưa cài")
    assert dict(doctor.collect_report())["GPU"] == "không đọc được nvidia-smi"
