# Text-to-SQL trên BIRD

Fine-tune Qwen2.5-Coder cỡ nhỏ để viết SQL. Kế hoạch đầy đủ ở [PLAN.md](PLAN.md).

**Trạng thái:** Phase 4 (SFT) còn thiếu lần train thử với 1.000 mẫu. Trên 918 câu val, 0.5B từ 13,7% lên 36,2%, 1.5B từ 33,1% lên 48,8%. Bản tốt nhất được chọn trên chính val; test chưa chạy. Cách train nằm trong [kế hoạch SFT](docs/sft_plan.md), phân tích trong [lab notes](docs/lab_notes.md), số gốc của từng lần chạy trong [reports/runs](reports/runs).

![Điểm val và loss theo số epoch](reports/figures/sft_phase4.svg)

## Cài đặt (Windows, PowerShell)

Cần Python 3.11 trở lên và [uv](https://docs.astral.sh/uv/). Lệnh dưới dùng Python 3.12, vì `python` mặc định của máy có thể cũ hơn.

```powershell
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
```

Chỉ chạy test và kiểm tra code:

```powershell
uv pip install -e ".[dev]"
```

Để train hoặc chạy model trên GPU NVIDIA (tải khoảng 2,4 GB):

```powershell
uv pip install -e ".[train,dev]" "torch==2.16.0+cu132" --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
```

Phiên bản đã chạy được nằm trong `requirements-lock.txt`.

`text2sql run` tự tắt kernel tự tải của transformers. Nếu script khác nạp model 4-bit báo thiếu `triton`, đặt `$env:USE_HUB_KERNELS = "NO"`.

Nếu `pytest` báo `PermissionError` ở `%TEMP%\pytest-of-<tên>`, đổi thư mục tạm rồi chạy lại:

```powershell
$env:PYTEST_DEBUG_TEMPROOT = "$PWD\.cache"
pytest
```

## Lệnh

| Lệnh | Việc |
|---|---|
| `pytest` | Chạy test |
| `ruff check .` | Kiểm tra code |
| `text2sql doctor` | Báo GPU, VRAM, CUDA, ổ đĩa, WSL |
| `text2sql model-check` | Tải model 0.5B và sinh thử một câu SQL. Cần nhóm `train` |
| `text2sql data download --split dev` | Tải file nén BIRD (dev 0,35 GB, train 8,92 GB), chạy lại để tải tiếp khi bị ngắt |
| `text2sql train night --config configs/night.yaml --folder runs/<tên>` | Chạy cả chuỗi SFT, gọi lại cùng thư mục để đi tiếp |
| `text2sql data prepare --split dev` | Lưu schema, chạy SQL chuẩn của train, lọc mẫu. Chạy `dev` trước, `train` sau |
| `text2sql data stats` | Số câu, lý do bỏ mẫu, độ dài schema, `schema_recall` |
| `text2sql schema show --db superhero` | In schema như model nhìn thấy |
| `text2sql run --config configs/eval/<tên>.yaml --split val` | Sinh SQL cho `val` hoặc `smoke`, ghi vào `runs/`. Bị ngắt thì thêm `--resume runs/<tên>` |
| `text2sql eval --run runs/<tên>` | Chấm một lần chạy, ghi `eval.jsonl` và `summary.json` |
| `text2sql compare runs/<a> runs/<b>` | So hai lần chạy bằng bootstrap theo cặp |
| `text2sql check-scorer --split val --mode gold` | Kiểm tra bộ chấm bằng SQL chuẩn (`gold`) hoặc `SELECT 1` (`select1`) |

Bản train cần thêm khoảng 24 GB trống ở lúc cao nhất, và code luôn chừa lại 8 GB.
