# Fine-tune model nhỏ viết SQL trên BIRD: kế hoạch dự án (v2)

> Tài liệu này để giao cho Claude Code. Đọc hết mục 1-7 trước khi viết code, sau đó làm lần lượt từng phase ở mục 8. Folder hiện tại là thư mục gốc của dự án.
>
> Khác bản v1: trọng tâm là **tự train model** thay vì gọi API. Bản cũ ở `PLAN_v1.md`.

---

## 1. Bài toán

**Đầu vào:** câu hỏi bằng ngôn ngữ thường và một database SQLite.
**Đầu ra:** một câu `SELECT` chạy được và trả về đúng kết quả.

**Mục tiêu:** lấy một model mã nguồn mở nhỏ, train cho nó viết SQL tốt hơn, và chứng minh bằng số đo.

### Câu hỏi dự án phải trả lời

1. SFT tăng độ chính xác bao nhiêu so với model gốc, khi dùng cùng prompt?
2. Tự sửa lỗi giúp thêm bao nhiêu, và có còn cần sau khi đã train?
3. GRPO bản nhỏ có cải thiện thêm trên phần cứng cá nhân không?
4. Model nhỏ đã train kém hoặc hơn API lớn bao nhiêu về độ chính xác, tốc độ, chi phí?
5. Sau khi train, model còn sai kiểu gì?

### Phạm vi

- **Làm:** xử lý dữ liệu, SFT, tự sửa lỗi, GRPO bản nhỏ, đánh giá, phân tích lỗi, tiếng Việt, demo.
- **Không làm:** Spider 2.0, train model từ đầu, lệnh ghi dữ liệu, agent nhiều tool, bỏ phiếu.

---

## 2. Paper tham chiếu

| Paper | Model gốc | Điểm BIRD dev được báo cáo | Lấy ý tưởng gì |
|---|---|---|---|
| [Think2SQL](https://arxiv.org/abs/2504.15077) | Qwen2.5-Coder-Instruct | 0.5B: 25,4%; **1.5B: 44,2%**; 3B: 50,0%; 7B: 56,1% | SFT rồi GRPO, thưởng cả khi đúng một phần |
| [SQL-Trail](https://arxiv.org/abs/2601.17699) | Qwen2.5-Coder-Instruct | 3B: 50,1%; 7B: 60,1% (greedy) | Sửa SQL theo phản hồi từ database |
| [ReViSQL](https://arxiv.org/abs/2603.20004) | Qwen3-235B | Dùng bản BIRD đã sửa, không so ngang được | Dữ liệu sạch quan trọng |
| [BIRD](https://arxiv.org/abs/2305.03111) | - | - | Dataset, cách chấm |

**Phần cứng của họ:** Think2SQL báo cáo GRPO cho bản 3B mất khoảng 40 giờ trên 8 card H100. Dự án này không thể và không cố tái lập điều đó. SFT là phần chính, GRPO là thí nghiệm thu nhỏ.

---

## 3. Model và phần cứng

### Model

| Vai trò | Model |
|---|---|
| **Train chính** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Hugging Face) |
| Debug, và toàn bộ nhánh GRPO | `Qwen/Qwen2.5-Coder-0.5B-Instruct` |
| Nâng cấp khi mọi thứ đã chạy | 3B trên máy nếu vừa, 7B thì thuê GPU hoặc Kaggle/Colab |
| So sánh, không train | `qwen3.5` có sẵn trong Ollama, và một API lớn |

- **Không train được từ file của Ollama.** Đó là bản GGUF đã nén để chạy. Phải tải bản gốc (safetensors) từ Hugging Face.
- Chọn Qwen2.5-Coder thay cho đời mới hơn vì các paper dùng đúng dòng này, nên có mốc để so.
- Tên model nằm trong config, đổi được bằng một dòng.
- Đọc license trên trang Hugging Face của từng cỡ model trước khi công bố, vì các cỡ có thể khác license.

### Phần cứng: laptop RTX 4060, dự kiến 8 GB VRAM

Phase 0 xác nhận bằng `nvidia-smi`. Các nhận định dưới đây là ước lượng, phải kiểm chứng bằng chạy thử 20 bước:

| Việc | Trên RTX 4060 8 GB |
|---|---|
| SFT 0.5B | Thoải mái |
| **SFT 1.5B QLoRA** | Vừa, với batch 1, gradient checkpointing, bf16 |
| SFT 3B QLoRA | Sát giới hạn, có thể phải giảm `max_seq_len` |
| SFT 7B | Không làm trên máy này |
| GRPO 0.5B | Làm được ở quy mô nhỏ |
| GRPO 1.5B | Rủi ro hết VRAM, chuyển lên Kaggle/Colab nếu muốn thử |

Khi hết VRAM, giảm theo thứ tự: tắt ứng dụng khác dùng GPU (kể cả Ollama), giảm `max_seq_len` 3072 → 2560 → 2048 cùng `schema_token_budget`, rồi mới đổi model nhỏ hơn. Đổi budget thì phải đo lại M0.

Train lâu trên laptop: cắm sạc, tắt chế độ ngủ, theo dõi nhiệt độ, lưu checkpoint thường xuyên và phải resume được.

Máy chạy Windows: ưu tiên làm trong **WSL2 (Ubuntu)** cho phần train, vì nhiều thư viện hỗ trợ Linux tốt hơn. WSL2 mặc định nằm ở ổ C và tốn thêm chỗ: nếu ổ C không đủ thì chuyển sang ổ D, hoặc train thẳng trên Windows nếu thư viện chạy được. Nếu dùng Kaggle/Colab, code phải chạy được từ cùng một lệnh và checkpoint phải lưu ra ngoài thường xuyên.

---

## 4. Dữ liệu

**Nguồn:** [bird-bench.github.io](https://bird-bench.github.io).

| Phần | Quy mô | Dùng để |
|---|---|---|
| BIRD train | khoảng 9.400 câu, 69 database | Train và validation |
| BIRD dev | 1.534 câu, 11 database | **Chỉ để chấm điểm cuối** |

Các trường dự kiến: `db_id`, `question`, `evidence`, `SQL`, và ở dev có thêm `question_id`, `difficulty`. **Kiểm tra lại sau khi giải nén**; nếu khác thì dừng và báo.

### Giới hạn ổ đĩa: ổ D còn khoảng 40 GB

**Không giải nén toàn bộ BIRD train.** SFT chỉ cần câu hỏi, SQL và phần chữ mô tả schema, không cần file database. Xử lý lần lượt từng database:

1. Đọc danh sách file trong file nén, báo dung lượng từng database, chưa giải nén.
2. Giải nén **một** database, đọc schema và giá trị mẫu, chạy thử SQL chuẩn để lọc mẫu lỗi, lưu kết quả ra `data/processed/`.
3. Xóa database đó khỏi bản giải nén rồi sang cái tiếp theo. Phải chạy tiếp được khi bị ngắt.
4. Chỉ giữ lại: database của `val`, và một số database nhỏ dùng cho GRPO (tổng tối đa 5 GB).
5. Khi chọn `val` và database cho GRPO, ưu tiên file dưới 1 GB. Database quá lớn không đủ chỗ giải nén thì bỏ và ghi lại.

Quy tắc:

- Luôn chừa ít nhất **8 GB trống**. Code phải kiểm tra trước mỗi lần tải hoặc giải nén, thiếu thì dừng.
- Nếu file nén lồng nhau khiến phải giải nén cả khối lớn, dừng lại và báo, không tự làm. Phương án thay thế: chạy bước này trên Kaggle/Colab rồi chỉ tải `data/processed/` và các database cần giữ về.
- Chỉ xóa file do chính script này giải nén, trong `data/raw/train/`. Chỉ xóa file nén khi tôi đồng ý.
- Đặt cache vào thư mục `.cache/` riêng của dự án trên ổ D để không làm đầy ổ C và dễ dọn về sau: `HF_HOME`, `PIP_CACHE_DIR` và môi trường ảo.
- Giữ tối đa 2 checkpoint mỗi lần train, chỉ lưu adapter, không lưu cả model gộp.

### Chia tập: theo database

| Tập | Lấy từ | Dùng để |
|---|---|---|
| `train` | khoảng 62 database của BIRD train | SFT, GRPO |
| `val` | khoảng 7 database còn lại của BIRD train | Chỉnh prompt, chọn checkpoint, phân tích lỗi |
| `smoke` | 20 câu từ `val` | Kiểm tra code |
| `test` | Toàn bộ BIRD dev | Báo cáo cuối |

Cố định danh sách trong `configs/splits.yaml`. Test tự động phải xác nhận `train`, `val`, `test` không chung `db_id` và không chung câu hỏi.

### Làm sạch tập train

1. Bỏ mẫu có SQL chuẩn bị lỗi, bị guard chặn hoặc timeout.
2. Bỏ câu trùng.
3. Schema dài thì rút gọn theo mục 7.8 trước. Sau khi rút mà prompt cộng SQL vẫn quá `max_seq_len` thì mới bỏ mẫu. **Không cắt SQL.** Báo số lượng bị bỏ. Ở `val` và `test` không được bỏ câu nào.
4. Riêng GRPO: bỏ mẫu có kết quả chuẩn rỗng, vì model dễ ăn gian bằng truy vấn luôn rỗng.

BIRD có nhiều nhãn sai: ReViSQL kiểm tra và thấy khoảng 52% SQL chuẩn trong mẫu lấy từ tập train là sai. Bước lọc ở trên chỉ bắt được lỗi chạy, không bắt được lỗi nghĩa. Ghi rõ giới hạn này. Nếu còn thời gian, thử train thêm trên bộ BIRD-Verified của ReViSQL (2.462 mẫu) để so sánh, sau khi kiểm tra license và không lẫn với `val`.

---

## 5. Workflow

### Lúc train

```mermaid
flowchart TD
    A[BIRD train] --> B[Lọc mẫu lỗi, chia theo database]
    B --> C[Tạo cặp prompt và SQL]
    M0[M0: 1.5B gốc] --> F1[SFT bằng QLoRA]
    C --> F1
    F1 --> M1[M1: 1.5B sau SFT]
    S0[S0: 0.5B gốc] --> F2[SFT bằng QLoRA]
    C --> F2
    F2 --> S1[S1: 0.5B sau SFT]
    S1 --> G[GRPO bản nhỏ]
    R[Chạy SQL và tính reward] --> G
    G --> S2[S2: 0.5B sau GRPO]
    M0 & M1 --> E[Chấm điểm trên cùng bộ test]
    S0 & S1 & S2 --> E
```

### Lúc dùng

```mermaid
flowchart TD
    Q[Câu hỏi] --> P[Prompt gồm schema và giá trị mẫu]
    P --> L[Model đã train viết SQL]
    L --> V{Guard: chỉ đọc?}
    V -- Có --> X[Chạy SQLite]
    V -- Không --> F[Tạo phản hồi]
    X --> C{Lỗi và còn lượt?}
    C -- Có --> F
    F --> L
    C -- Không --> O[Kết quả và SQL]
```

> **Luật quan trọng nhất:** đáp án của tập `test` chỉ được đọc trong `evaluate.py`. Không dùng cho train, reward, chọn checkpoint, chỉnh prompt hay phản hồi sửa lỗi.

---

## 6. Folder structure

```
SQL-To-Text/
├── CLAUDE.md
├── PLAN.md
├── PLAN_v1.md
├── README.md
├── pyproject.toml              # Nhóm phụ thuộc: core, train, app, dev
├── .env.example
├── .gitignore                  # data/raw, data/processed, checkpoints, runs, .cache, .venv, .env
├── configs/
│   ├── splits.yaml
│   ├── sft_0.5b_debug.yaml
│   ├── sft_1.5b.yaml
│   ├── grpo_small.yaml
│   └── eval/                   # Mỗi thí nghiệm một file
├── data/
│   ├── raw/{train,dev}/
│   ├── processed/              # train.jsonl, val.jsonl
│   ├── annotations/            # Phân loại lỗi, kiểm tra nhãn
│   └── vi/                     # 200 câu tiếng Việt
├── prompts/
│   ├── generate.md             # Dùng chung cho train và dùng thật
│   └── repair.md
├── src/text2sql/
│   ├── types.py
│   ├── config.py
│   ├── dataset.py              # Load, lọc, chia tập
│   ├── schema.py               # Đọc và in schema
│   ├── prompting.py            # Nơi DUY NHẤT tạo prompt
│   ├── guard.py
│   ├── executor.py
│   ├── inference/
│   │   ├── base.py             # Interface chung: generate(messages)
│   │   ├── local.py            # Transformers, kèm LoRA adapter
│   │   └── openai_api.py       # API, Ollama, vLLM
│   ├── repair.py
│   ├── pipeline.py
│   ├── training/
│   │   ├── sft.py
│   │   ├── reward.py           # Chỉ dùng đáp án của tập train
│   │   └── grpo.py
│   ├── evaluate.py             # Nơi DUY NHẤT đọc đáp án test
│   ├── report.py
│   └── cli.py
├── app/{api.py,ui.py}
├── tests/
├── checkpoints/                # Không commit
├── runs/                       # Không commit
├── reports/
│   ├── results.md
│   └── error_analysis.md
└── docs/
    └── lab_notes.md            # Mỗi thí nghiệm: thử gì, ra sao, vì sao
```

---

## 7. Thiết kế kỹ thuật

**Stack**

| Nhóm | Thư viện |
|---|---|
| Lõi | Python 3.11+, pydantic, sqlglot, typer, pyyaml |
| Train | PyTorch, transformers, datasets, peft, trl, bitsandbytes |
| Suy luận | transformers, `openai` client (cho API và Ollama), vLLM nếu có Linux/WSL2 |
| Theo dõi | TensorBoard hoặc Weights & Biases |
| Demo, chất lượng | FastAPI, Streamlit, Docker, pytest, ruff, GitHub Actions |

Khóa phiên bản thư viện sau khi chạy được. API của `trl` đổi khá thường xuyên: đọc tài liệu của đúng phiên bản đã cài, không viết theo trí nhớ.

### 7.1 Guard và executor

1. `sqlglot` parse với dialect `sqlite`, chỉ nhận đúng **một** câu và là truy vấn đọc.
2. Mở SQLite ở `mode=ro`.
3. `set_authorizer` chỉ cho đọc.
4. Timeout bằng progress handler.

```python
import sqlite3
import time
from pathlib import Path

ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}

def run_sql(db_path: str, sql: str, timeout_s: float = 30.0, max_rows: int | None = None):
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY
        )
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cur = conn.execute(sql)
        return cur.fetchall() if max_rows is None else cur.fetchmany(max_rows)
    finally:
        conn.close()
```

`max_rows` chỉ dùng cho demo và phản hồi sửa lỗi. Khi chấm điểm và tính reward phải để `None`.

### 7.2 Prompt

- `prompting.py` là nơi duy nhất tạo prompt. Train, chấm điểm và demo dùng **chung một hàm**, nếu lệch nhau thì điểm sẽ tụt mà không rõ lý do.
- Nội dung: schema đã xử lý theo mục 7.8, `evidence`, câu hỏi.
- Dùng chat template của chính tokenizer.
- Đầu ra: chỉ một khối ```` ```sql ````, không giải thích.

### 7.3 SFT

Giá trị khởi đầu, chỉnh trên `val`:

```yaml
name: sft_1.5b
seed: 42
model: Qwen/Qwen2.5-Coder-1.5B-Instruct
quantization: nf4_4bit
precision: bf16
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: all-linear
train:
  max_seq_len: 3072
  epochs: 2
  learning_rate: 1.0e-4
  per_device_batch_size: 1
  gradient_accumulation: 16
  gradient_checkpointing: true
eval:
  every_epoch_fraction: 0.5
  val_subset: 200
  select_by: execution_accuracy
```

Bắt buộc kiểm tra trước khi train thật:

1. **Loss chỉ tính trên phần SQL**, không tính trên prompt. In một mẫu đã mask ra xem.
2. **Có token kết thúc** ở cuối SQL, nếu không model sẽ viết mãi không dừng.
3. **Overfit 20 mẫu:** train đến khi model thuộc gần hết 20 mẫu này. Không thuộc nổi nghĩa là code có lỗi.
4. Chạy thử 20 bước để đo VRAM và ước tính tổng thời gian.

Chọn checkpoint theo execution accuracy trên `val`, không theo loss.

### 7.4 Tự sửa lỗi

- Chỉ sửa khi SQL bị guard chặn, lỗi hoặc timeout. Tối đa 3 lần gọi model tính cả lần đầu.
- Model chỉ học sinh SQL một lượt, nên có thể sửa kém. Đo `repair_gain` và `repair_harm`; không có ích thì tắt và ghi lại.

### 7.5 GRPO bản nhỏ

- Chạy trên **0.5B**, bắt đầu từ bản 0.5B đã SFT (S1). Dùng 500-1.000 câu, 4 mẫu mỗi câu, 200-300 bước đầu.
- Chỉ so S2 với S1 và S0 cùng cỡ 0.5B. Không so S2 với bản 1.5B rồi kết luận GRPO tốt hay dở.
- Chọn câu vừa sức: cho S1 sinh 8 lần, giữ câu có từ 1 đến 7 lần đúng. Câu luôn đúng hoặc luôn sai cho rất ít tín hiệu học.
- Timeout chạy SQL 5 giây.

```python
def row_f1(pred: list[tuple], gold: list[tuple]) -> float:
    p, g = set(pred), set(gold)
    hit = len(p & g)
    if hit == 0:
        return 0.0
    precision, recall = hit / len(p), hit / len(g)
    return 2 * precision * recall / (precision + recall)

def sql_reward(pred: list[tuple] | None, gold: list[tuple]) -> float:
    """pred là None khi SQL bị chặn, lỗi hoặc timeout."""
    if pred is None:
        return 0.0
    if set(pred) == set(gold):
        return 1.0
    return 0.2 * row_f1(pred, gold)
```

Không thưởng chỉ vì SQL chạy được, nếu không model sẽ học viết `SELECT 1`. Theo dõi reward trung bình, tỷ lệ đúng, độ dài và đọc tay 10 mẫu mỗi 50 bước. Dừng sớm khi reward tăng mà điểm `val` giảm.

**Điều kiện dừng:** nếu sau hai lần thử có cấu hình khác nhau mà `val` không tăng, dừng, phân tích nguyên nhân và báo cáo kết quả âm.

### 7.6 Chấm điểm

**Execution Accuracy (EX):** đúng khi `set(pred_rows) == set(gold_rows)`. Đối chiếu với script chính thức của BIRD trước khi báo cáo.

| Chỉ số phụ | Ý nghĩa |
|---|---|
| `valid_rate` | SQL chạy không lỗi |
| `silent_error_rate` | SQL chạy được nhưng kết quả sai |
| EX theo độ khó | simple, moderate, challenging |
| Độ trễ p50/p95, VRAM, chi phí mỗi 1.000 câu | Hiệu quả. Ghi rõ phần cứng và cách tính |

- Khoảng tin cậy 95% bằng bootstrap 1.000 lần. So hai model bằng bootstrap theo cặp trên cùng câu hỏi.
- M0, M1 và S0, S1, S2 dùng cùng prompt, cùng độ chính xác số (quantization) và greedy decoding.
- SQL chuẩn bị lỗi thì tính sai và liệt kê riêng.

### 7.7 Output mỗi lần chạy

```
runs/<ngày-giờ>_<tên>/
├── config.yaml
├── meta.json            # Model, checkpoint, git commit, seed, GPU
├── predictions.jsonl    # Ghi từng dòng, chạy tiếp được khi bị ngắt
├── eval.jsonl
└── summary.json
```

### 7.8 Xử lý schema

Model không nhìn thấy database, chỉ thấy phần chữ mô tả nó. Phần này sai hoặc thiếu thì train kỹ đến đâu cũng viết sai SQL.

**Bước 1: đọc.** Lấy bảng, cột, kiểu, khóa chính, khóa ngoại bằng `PRAGMA table_info` và `PRAGMA foreign_key_list`. Executor ở mục 7.1 chặn `PRAGMA`, nên `schema.py` dùng kết nối chỉ đọc riêng, và chỉ chạy lệnh do code viết, không chạy lệnh của model.

**Bước 2: thêm mô tả.** Đọc `database_description/*.csv`, thử `utf-8-sig` rồi `cp1252`. Ghép theo tên cột, không phân biệt hoa thường. Cột không có mô tả thì để trống, không tự bịa.

**Bước 3: thêm giá trị mẫu.** Tối đa 3 giá trị khác nhau, không rỗng, mỗi giá trị cắt ở 50 ký tự. Bỏ qua cột BLOB. Kết quả phải cố định giữa các lần chạy, và cache xuống đĩa.

**Bước 4: in ra chữ.** Dạng gọn, giữ đúng tên gốc, quote tên có dấu cách:

```text
Table superhero
  id INTEGER, primary key
  superhero_name TEXT, examples: '3-D Man', 'A-Bomb'
  height_cm INTEGER, height in centimeters, examples: 188, 203
  publisher_id INTEGER, references publisher.id
```

**Bước 5: rút gọn khi quá dài.** Đặt `schema_token_budget` trong config, mặc định 2.200. Làm lần lượt, vừa thì dừng:

1. Cắt ngắn mô tả cột còn 80 ký tự.
2. Giảm giá trị mẫu còn 1.
3. Chấm điểm từng cột theo số từ trùng với câu hỏi và `evidence`. Bỏ mô tả và giá trị mẫu của các cột điểm thấp, giữ tên cột.
4. Vẫn quá dài thì bỏ hẳn các cột điểm thấp nhất. Luôn giữ khóa chính và khóa ngoại.

Quy tắc:

- **Không dùng SQL chuẩn để chọn cột**, kể cả với tập train. Nếu làm vậy, lúc train model luôn thấy schema đẹp hơn lúc dùng thật.
- Train, chấm điểm và demo dùng cùng một cách rút gọn.
- Đo `schema_recall`: tỷ lệ câu mà mọi bảng và cột trong SQL chuẩn còn nguyên sau khi rút gọn. Chỉ đo để báo cáo, trên `val`. Dưới 95% thì tăng budget hoặc sửa cách chấm điểm cột.

**Thí nghiệm nhỏ trên `val`, dùng M0:** (a) chỉ tên cột, (b) thêm mô tả, (c) thêm giá trị mẫu. Chọn cách tốt nhất rồi khóa lại trước khi SFT.

---

## 8. Kế hoạch theo phase

Chỉ chuyển phase khi mọi mục "Xong khi" đều đạt.

### Phase 0: Môi trường

- [ ] Tạo folder structure, `pyproject.toml`, `CLAUDE.md`, `.gitignore`, khung CLI.
- [ ] Kiểm tra GPU, VRAM, CUDA, dung lượng ổ đĩa, WSL2. Ghi vào `docs/lab_notes.md`.
- [ ] Tải model 0.5B, sinh thử một câu SQL.
- [ ] Xác nhận card và VRAM thật, chốt train trên máy hay trong WSL2.

**Xong khi:** `pytest` và `ruff check .` sạch, model 0.5B sinh được chữ, đã chốt nơi train.

### Phase 1: Dữ liệu

- [ ] Tải BIRD dev trước, dùng nó để viết và test `schema.py` theo mục 7.8.
- [ ] Báo kế hoạch dung lượng cho BIRD train, chờ đồng ý, rồi xử lý lần lượt từng database theo mục 4.
- [ ] `dataset.py`, chia tập, lọc mẫu lỗi.
- [ ] Lệnh `text2sql data prepare`, `text2sql data stats` và `text2sql schema show --db <db_id>`.

**Xong khi:** có `train.jsonl` và `val.jsonl`; in được số mẫu bị bỏ theo từng lý do; test chống trùng tập pass; schema của mọi database đọc không lỗi; in được phân bố độ dài schema theo token và `schema_recall` trên `val`.

### Phase 2: Chạy SQL và chấm điểm

- [ ] `guard.py`, `executor.py`, `evaluate.py`.
- [ ] Test chặn `DROP`, `DELETE`, `UPDATE`, `ATTACH`, `PRAGMA`, nhiều câu nối bằng `;`, và truy vấn chạy vô hạn.
- [ ] Dùng SQL chuẩn làm dự đoán để kiểm tra bộ chấm.

**Xong khi:** SQL chuẩn đạt 100% trừ các câu lỗi đã liệt kê; `SELECT 1` cho mọi câu đạt gần 0.

### Phase 3: Đo model gốc (M0)

- [ ] `prompting.py`, `inference/`, `pipeline.py`.
- [ ] Chạy `smoke`, đọc tay cả 20 kết quả, chạy thí nghiệm schema ở mục 7.8 và chỉnh prompt trên `val`, rồi **khóa prompt và định dạng schema**.

**Xong khi:** có điểm M0 trên `val`. Chưa đụng tới `test`.

### Phase 4: SFT (M1), phần chính

- [ ] `sft.py`, 4 bước kiểm tra ở mục 7.3.
- [ ] Đo S0 (0.5B gốc), train 0.5B trọn vẹn thành S1, rồi mới train 1.5B thành M1.
- [ ] Thử lượng dữ liệu 1.000 mẫu và toàn bộ, để biết thêm dữ liệu có còn giúp không.

**Xong khi:** có biểu đồ loss và EX trên `val`; so được M0 với M1 kèm khoảng tin cậy; checkpoint tải lại được và cho cùng kết quả.

### Phase 5: Tự sửa lỗi

- [ ] `repair.py`; chạy cho cả M0 và M1.

**Xong khi:** có `repair_gain`, `repair_harm` và quyết định bật hay tắt.

### Phase 6: GRPO bản nhỏ trên 0.5B (S2)

- [ ] `reward.py` có test cho: đúng hoàn toàn, đúng một phần, sai, lỗi.
- [ ] `grpo.py`, chọn câu vừa sức, chạy 200-300 bước.

**Xong khi:** có điểm S2 trên `val`, hoặc báo cáo kết quả âm có phân tích.

### Phase 7: Chấm điểm cuối và phân tích

- [ ] Commit toàn bộ config và checkpoint đã chọn, rồi chạy `test` **một lần** cho mỗi dòng:

| Mã | Hệ thống |
|---|---|
| M0 | 1.5B gốc |
| M0+R | 1.5B gốc và tự sửa lỗi |
| M1 | 1.5B sau SFT |
| M1+R | 1.5B sau SFT và tự sửa lỗi |
| S0 | 0.5B gốc |
| S1 | 0.5B sau SFT |
| S2 | 0.5B sau SFT rồi GRPO (nếu có) |
| REF-1 | `qwen3.5` trong Ollama, ghi rõ cỡ và mức nén |
| REF-2 | Một API lớn |

- [ ] Phân loại 50 lỗi trên `test` để viết báo cáo, không quay lại chỉnh model: sai bảng, sai cột, sai JOIN, sai điều kiện, sai phép tính, sai định dạng đầu ra, hiểu sai câu hỏi, nhãn chuẩn sai.

**Xong khi:** có `reports/results.md` và `reports/error_analysis.md`, mỗi con số truy ngược được về một thư mục trong `runs/`.

### Phase 8: Tiếng Việt

- [ ] Dịch 200 câu của `test`, rải đều theo độ khó. Giữ schema và giá trị tiếng Anh. Tự đọc sửa từng câu.
- [ ] So M0 và M1 giữa tiếng Anh và tiếng Việt trên cùng 200 câu.

**Xong khi:** biết SFT bằng tiếng Anh có giúp câu hỏi tiếng Việt không, và mất bao nhiêu điểm.

### Phase 9: Demo và công bố

- [ ] FastAPI `POST /query`, giao diện Streamlit: hiện SQL, bảng kết quả, số lần sửa.
- [ ] Dockerfile, GitHub Actions chạy test, không tải model.
- [ ] README có sơ đồ, bảng kết quả, giới hạn, cách chạy.
- [ ] Đưa LoRA adapter lên Hugging Face sau khi kiểm tra license của model và BIRD.

**Xong khi:** người khác clone về, làm theo README là chạy được.

### Phase 10: Dọn ổ đĩa

Chỉ làm sau khi Phase 9 xong và tôi yêu cầu.

**Bước 1: sao lưu và kiểm chứng trước khi xóa**

- [ ] Code, config, `reports/`, `docs/`, `data/annotations/`, `data/vi/` đã push lên GitHub, `git status` sạch.
- [ ] `summary.json`, `meta.json` và `predictions.jsonl` của các lần chạy dùng trong báo cáo đã được chép vào `reports/runs/` và push.
- [ ] Adapter cuối đã lên Hugging Face. Tải lại về một thư mục tạm, chạy tập `smoke` và ra cùng kết quả.

Mục nào chưa đạt thì **dừng, không xóa gì**.

**Bước 2: xóa**

| Xóa | Giữ |
|---|---|
| `data/raw/train/`, file nén BIRD | Code, `reports/`, `docs/`, `data/annotations/`, `data/vi/` |
| `data/processed/` | Adapter cuối |
| Checkpoint trung gian | Vài database của BIRD dev dùng cho demo |
| `runs/` đã sao lưu phần cần thiết | Bản GGUF nếu demo bằng Ollama |
| Model gốc trong `HF_HOME` của dự án | |
| Môi trường ảo và `PIP_CACHE_DIR` của dự án | |

- [ ] Viết `scripts/cleanup.py`, mặc định chỉ **liệt kê** đường dẫn và dung lượng. Chỉ xóa khi có cờ `--confirm`.
- [ ] Đưa danh sách cho tôi xem và chờ đồng ý rồi mới chạy với `--confirm`. Môi trường ảo xóa sau cùng.
- [ ] Chỉ xóa trong thư mục dự án và các thư mục cache riêng của dự án. **Không đụng vào** `D:\Ollama`, cache dùng chung trong thư mục người dùng, hay dự án khác.

**Xong khi:** demo vẫn chạy được sau khi cài lại theo README; báo dung lượng trước và sau khi dọn.

---

## 9. Nội dung `CLAUDE.md`

```markdown
# Quy tắc dự án
- Đọc PLAN.md trước. Mỗi lần chỉ làm một phase, xong thì dừng và báo cáo.
- Đáp án của tập test chỉ được đọc trong `evaluate.py`. Không dùng test để train, tính reward, chọn checkpoint hay chỉnh prompt.
- Mọi SQL do model viết phải qua `guard.py` rồi `executor.py`.
- Train, chấm điểm và demo dùng chung `prompting.py`.
- Trước khi train quá 30 phút hoặc gọi API quá 20 câu: báo thời gian hoặc chi phí ước tính và chờ tôi đồng ý.
- Trước khi tải file trên 1 GB: báo dung lượng và chờ tôi đồng ý.
- Không bịa số liệu. Chưa chạy thì ghi "chưa chạy".
- Kiểm tra tài liệu của đúng phiên bản trl/transformers đã cài trước khi viết code train.
- Tham số nằm trong `configs/`, không hard-code.
- Module mới phải có test. Test không tải model, không gọi API thật.
- Không commit `.env`, dữ liệu, checkpoint, `runs`.
- Không tự xóa file ngoài phạm vi mục 4. Dọn ổ đĩa chỉ làm ở Phase 10, khi tôi yêu cầu.
- Sau mỗi thí nghiệm, thêm 3 dòng vào `docs/lab_notes.md`: thử gì, ra sao, vì sao.
- Nếu thực tế khác PLAN.md, dừng và nói rõ khác chỗ nào.

# Lệnh dự kiến
- `pytest` và `ruff check .`
- `text2sql data prepare`
- `text2sql train sft --config configs/sft_1.5b.yaml`
- `text2sql run --config configs/eval/<tên>.yaml --split val`
- `text2sql eval --run runs/<tên>`
- `text2sql compare runs/<a> runs/<b>`
```

---

## 10. Mẫu prompt

`prompts/generate.md`:

```text
You are an expert SQLite analyst. Write one SQLite SELECT query that answers the question.

Rules:
- Use only tables and columns in the schema.
- Return only the columns the question asks for.
- Quote identifiers that contain spaces or are reserved words.
- Output only one ```sql block.

Schema:
{schema}

External knowledge:
{evidence}

Question:
{question}
```

`prompts/repair.md`:

```text
Your previous query failed.

Schema:
{schema}

External knowledge: {evidence}
Question: {question}
Previous query: {sql}
Database error: {feedback}

Write a corrected query. Output only one ```sql block.
```

---

## 11. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Đầy ổ đĩa | Xử lý lần lượt từng database, luôn chừa 8 GB, hoặc làm bước này trên Kaggle/Colab |
| Thiếu VRAM | Giảm `max_seq_len`, dùng 0.5B, hoặc chuyển lên Kaggle/Colab |
| SFT không tăng điểm | Kiểm tra mask, token kết thúc, prompt lệch, chất lượng nhãn |
| Rò rỉ dữ liệu | Chia theo database, test tự động |
| Model gốc có thể đã thấy BIRD | Ghi rõ trong README. So M0 với M1 vẫn có ý nghĩa vì cùng gốc |
| Nhãn BIRD sai | Kiểm tra tay 50 lỗi, báo cáo riêng |
| GRPO ăn gian reward | Bỏ mẫu rỗng, đọc mẫu bằng mắt, theo dõi `val` |
| GRPO tốn quá nhiều thời gian | Có điều kiện dừng, dự án vẫn trọn vẹn khi chỉ có SFT |

---

## 12. Prompt để bắt đầu với Claude Code

**Lần đầu:**

```text
Đọc PLAN.md. Folder hiện tại là thư mục gốc của dự án.
Tóm tắt bài toán, nêu những điểm chưa rõ hoặc mâu thuẫn.
Sau đó làm Phase 0. Báo GPU, VRAM, dung lượng ổ đĩa và đề xuất nơi train.
Chạy pytest và ruff, rồi dừng và báo cáo.
```

**Các phase sau:**

```text
Làm Phase <N> trong PLAN.md. Viết test trước cho phần logic chính.
Khi xong, đối chiếu từng mục "Xong khi", đưa bằng chứng là output thật của lệnh, rồi dừng.
```

**Để tự học sau mỗi phase:**

```text
Giải thích các quyết định thiết kế trong phase vừa rồi như đang phỏng vấn:
vì sao chọn cách này, cách khác là gì, nhược điểm ở đâu.
Rồi hỏi tôi 3 câu, chờ tôi trả lời và chỉ ra chỗ tôi hiểu sai.
```

---

## 13. Dòng CV mẫu

Chỉ điền số đo thật:

> Fine-tuned Qwen2.5-Coder-1.5B for Text-to-SQL with QLoRA, raising execution accuracy on BIRD dev from [A]% to [B]% (1,534 questions, 11 unseen databases); built the execution-based evaluation pipeline, error analysis and an English-Vietnamese comparison.
