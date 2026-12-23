# Text-to-SQL trên BIRD: kế hoạch dự án

> Tài liệu này để giao cho Claude Code. Đọc hết mục 1-6 trước khi viết code, sau đó làm lần lượt từng phase ở mục 8. Không nhảy phase.

---

## 1. Bài toán

**Đầu vào:** một câu hỏi bằng ngôn ngữ thường và một database SQLite.
**Đầu ra:** một câu `SELECT` chạy được và trả về đúng kết quả.

Ví dụ:

- Hỏi: "Which superhero is the tallest?"
- Ra: `SELECT superhero_name FROM superhero ORDER BY height_cm DESC LIMIT 1`

### Vì sao khó

| Khó khăn | Biểu hiện |
|---|---|
| Schema lớn, tên khó hiểu | AI chọn nhầm bảng hoặc cột |
| Dữ liệu bẩn | Giá trị trong câu hỏi khác giá trị lưu trong database |
| Cần kiến thức ngoài | "Tỷ lệ đạt" tính bằng công thức nào? |
| Sai mà không báo lỗi | SQL chạy được nhưng ra số sai |

### Câu hỏi dự án phải trả lời

1. Từng kỹ thuật (mô tả cột, chọn schema, tự sửa lỗi, nhiều lượt, bỏ phiếu) tăng độ chính xác bao nhiêu?
2. Mỗi phần trăm tăng thêm tốn bao nhiêu token, tiền và thời gian?
3. Khi SQL chạy được mà vẫn sai thì sai kiểu gì?

### Phạm vi

- **Làm:** pipeline chạy trên BIRD dev, đánh giá, ablation, phân tích lỗi, demo nhỏ.
- **Chưa làm:** Spider 2.0, BigQuery/Snowflake, lệnh ghi dữ liệu, đăng nhập người dùng.
- **Mở rộng sau (Phase 7-8):** tiếng Việt, fine-tune.

Đây là bản **làm lại ý tưởng** của các paper bằng model có sẵn, không phải tái lập chính xác, vì paper gốc còn huấn luyện model bằng RL.

---

## 2. Paper tham chiếu

| Paper | Lấy ý tưởng gì | Điểm BIRD dev được báo cáo |
|---|---|---|
| [BIRD](https://arxiv.org/abs/2305.03111) | Dataset và cách chấm | - |
| [SQL-Trail](https://arxiv.org/abs/2601.17699) | Nhiều lượt, dùng phản hồi từ database | 7B: 60,1% (greedy), 64,2% (bỏ phiếu) |
| [Think2SQL](https://arxiv.org/abs/2504.15077) | Reward chấm điểm từng phần (Phase 8) | 7B: 56,1%; gpt-4o: 54,1% |
| [FINER-SQL](https://arxiv.org/abs/2605.03465) | Reward chi tiết cho model nhỏ (Phase 8) | 3B: tới 67,73% |
| [ReViSQL](https://arxiv.org/abs/2603.20004) | Cảnh báo nhãn sai trong BIRD | Dùng bản BIRD đã sửa, không so ngang được |

Chỉ so với các số này khi chạy **toàn bộ** BIRD dev bằng cách chấm gốc. Điểm trên tập con phải ghi rõ là tập con.

---

## 3. Dữ liệu

**Nguồn:** [bird-bench.github.io](https://bird-bench.github.io), bản **dev** (1.534 câu hỏi, 11 database SQLite). Không tải tập train ở giai đoạn này.

Cấu trúc dự kiến, **phải kiểm tra lại sau khi giải nén**:

```
data/raw/dev/
├── dev.json
└── dev_databases/
    └── <db_id>/
        ├── <db_id>.sqlite
        └── database_description/*.csv
```

Các trường dự kiến trong `dev.json`: `question_id`, `db_id`, `question`, `evidence`, `SQL`, `difficulty`. `evidence` là gợi ý kiến thức ngoài mà BIRD cung cấp sẵn.

### Chia tập: theo database, không theo câu hỏi

| Tập | Nội dung | Dùng để |
|---|---|---|
| `smoke` | 20 câu lấy từ `tune` | Kiểm tra code chạy được |
| `tune` | Toàn bộ câu hỏi của 3 database | Sửa prompt, chọn cấu hình |
| `holdout` | Toàn bộ câu hỏi của 8 database còn lại | Báo cáo cuối, **không được nhìn để sửa prompt** |

Đề xuất `tune`: `superhero`, `california_schools`, `financial`. Cố định trong `configs/splits.yaml`. Giữ đủ 11 database, không xóa.

### Nhãn sai

Nghiên cứu trước báo cáo 52,8% mẫu BIRD Dev có lỗi. Vì vậy:

- Giữ nguyên nhãn gốc để tính điểm chính.
- Kiểm tra tay ngẫu nhiên 50 câu mà model bị chấm sai, ghi vào `data/annotations/label_audit.csv` với các cột `question_id, verdict, note`. `verdict` là `model_wrong`, `gold_wrong` hoặc `ambiguous`.
- Báo cáo tỷ lệ này bên cạnh điểm chính. Không âm thầm sửa nhãn.

---

## 4. Workflow

```mermaid
flowchart TD
    Q[Câu hỏi + evidence] --> L[Schema linking]
    DB[(SQLite, chỉ đọc)] --> S[Đọc schema, mô tả, giá trị mẫu]
    S --> L
    L --> P[Tạo prompt]
    P --> G[LLM viết SQL]
    G --> V{Guard: chỉ một câu SELECT?}
    V -- Không --> F[Tạo phản hồi]
    V -- Có --> X[Chạy SQL]
    X --> C{Lỗi hoặc rỗng?}
    C -- Có, còn lượt --> F
    F --> G
    C -- Không, hoặc hết lượt --> O[SQL cuối]
    O --> E[Chấm điểm với SQL chuẩn]
```

### Từng bước

1. **Đọc schema:** bảng, cột, kiểu, khóa chính, khóa ngoại, mô tả từ CSV, 3 giá trị mẫu mỗi cột. Cắt giá trị dài ở 50 ký tự.
2. **Schema linking:** LLM chọn bảng và cột liên quan. Luôn giữ lại khóa chính và khóa ngoại của bảng được chọn. Nếu kết quả rỗng hoặc không hợp lệ thì dùng toàn bộ schema.
3. **Sinh SQL:** LLM trả SQL trong khối ```` ```sql ````. Trích khối cuối cùng.
4. **Guard:** xem mục 6.2.
5. **Chạy:** có timeout.
6. **Phản hồi:** gửi lại SQL cũ cùng thông báo lỗi, hoặc "kết quả rỗng". Tối đa 3 lượt. Kết quả rỗng có thể là đúng, nên prompt phải cho phép model giữ nguyên SQL.
7. **Chấm điểm:** tách riêng hoàn toàn khỏi pipeline.

> **Luật quan trọng nhất:** pipeline không bao giờ được thấy SQL chuẩn, kết quả chuẩn hay việc nó đang đúng hoặc sai. Hàm `predict()` chỉ nhận object không chứa trường `SQL`.

---

## 5. Folder structure

```
text2sql-bird/
├── CLAUDE.md                  # Quy tắc cho Claude Code (mục 9)
├── PLAN.md                    # File này
├── README.md                  # Kết quả, cách chạy
├── pyproject.toml
├── .env.example
├── .gitignore                 # data/raw, runs, .cache, .env
├── configs/
│   ├── splits.yaml
│   ├── e0_zero_shot.yaml
│   ├── e1_rich_schema.yaml
│   ├── e2_linking.yaml
│   ├── e3_repair.yaml
│   ├── e4_agent.yaml
│   └── e5_voting.yaml
├── data/
│   ├── raw/                   # Không commit
│   ├── annotations/
│   │   ├── label_audit.csv
│   │   └── error_labels.csv
│   └── vi/                    # Phase 7
├── prompts/
│   ├── generate.md
│   ├── link_schema.md
│   ├── repair.md
│   └── agent.md
├── src/text2sql/
│   ├── __init__.py
│   ├── types.py               # Kiểu dữ liệu dùng chung
│   ├── config.py              # Đọc và kiểm tra YAML
│   ├── dataset.py             # Load BIRD, chia tập
│   ├── schema.py              # Đọc và in schema
│   ├── llm.py                 # Client, retry, cache, đếm token
│   ├── guard.py               # Kiểm tra SQL an toàn
│   ├── executor.py            # Chạy SQL chỉ đọc
│   ├── linking.py
│   ├── generate.py            # Prompt và trích SQL
│   ├── repair.py
│   ├── agent.py
│   ├── voting.py
│   ├── pipeline.py            # Ghép các bước theo config
│   ├── evaluate.py            # Nơi DUY NHẤT đọc SQL chuẩn
│   ├── report.py              # Bảng, khoảng tin cậy
│   └── cli.py
├── app/
│   ├── api.py                 # FastAPI
│   └── ui.py                  # Streamlit
├── tests/
│   ├── conftest.py            # Tạo SQLite nhỏ để test
│   ├── test_guard.py
│   ├── test_executor.py
│   ├── test_schema.py
│   ├── test_generate.py
│   ├── test_evaluate.py
│   └── test_no_leakage.py
├── runs/                      # Không commit
└── reports/
    ├── ablation.md
    └── error_analysis.md
```

---

## 6. Thiết kế kỹ thuật

**Stack:** Python 3.11+, `openai` (client), `pydantic`, `sqlglot`, `typer`, `pyyaml`, `pytest`, `ruff`. Demo thêm `fastapi`, `streamlit`. Không dùng LangChain: pipeline ngắn, tự viết sẽ dễ hiểu và dễ giải thích khi phỏng vấn.

### 6.1 Kiểu dữ liệu

```python
class Example(BaseModel):          # Pipeline được thấy
    question_id: int
    db_id: str
    question: str
    evidence: str = ""

class GoldExample(BaseModel):      # Chỉ evaluate.py được dùng
    question_id: int
    db_id: str
    sql: str
    difficulty: str

class ExecResult(BaseModel):
    status: Literal["ok", "empty", "error", "timeout", "blocked"]
    rows: list[tuple] = []
    error: str | None = None
    elapsed_ms: float = 0

class Prediction(BaseModel):
    question_id: int
    db_id: str
    sql: str
    attempts: list[dict]           # Mỗi lượt: sql, status, error
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
```

### 6.2 Guard và executor

Bảo vệ nhiều lớp:

1. `sqlglot` parse với dialect `sqlite`, chỉ chấp nhận đúng **một** câu, gốc là truy vấn đọc (`SELECT`, `UNION`..., cho phép `WITH`).
2. Mở SQLite ở chế độ `mode=ro`.
3. `set_authorizer` chỉ cho phép đọc.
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

Lưu ý:

- `max_rows` chỉ dùng cho demo và phản hồi gửi LLM. **Khi chấm điểm phải để `None`**, nếu không điểm sẽ sai.
- File CSV mô tả có thể không phải UTF-8: thử `utf-8-sig` trước, rồi `cp1252`.
- Tên bảng/cột có thể chứa dấu cách hoặc trùng từ khóa: luôn quote khi tự tạo SQL.

### 6.3 LLM client

- Dùng API tương thích OpenAI, đọc từ `.env`: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. Nhờ vậy đổi được giữa API thương mại, vLLM và Ollama.
- `temperature=0`, trừ E5. Nếu model không nhận tham số này thì bỏ qua và ghi vào log.
- Cache xuống đĩa. Key là hash của model, messages, tham số và `sample_id`. E5 phải có `sample_id` khác nhau, nếu không 5 mẫu sẽ y hệt nhau.
- Retry với exponential backoff khi gặp lỗi 429 hoặc 5xx.
- Ghi token từ response. Giá tiền đặt trong config, không hard-code.
- Cờ `--max-cost`: dừng run khi vượt ngân sách.

### 6.4 Chấm điểm

**Điểm chính, Execution Accuracy (EX):** chạy cả hai câu SQL, đúng khi `set(pred_rows) == set(gold_rows)`. Đối chiếu lại với script chính thức của BIRD trước khi báo cáo.

**Điểm phụ, `strict_ex`:** so cả số lần lặp của dòng, và so thứ tự nếu SQL chuẩn có `ORDER BY` ở ngoài cùng. Dùng để thấy EX dễ dãi tới đâu.

**Các chỉ số khác:**

| Chỉ số | Ý nghĩa |
|---|---|
| `valid_rate` | Tỷ lệ SQL chạy không lỗi |
| `silent_error_rate` | Tỷ lệ SQL chạy được nhưng sai kết quả |
| `linking_recall` | Bảng/cột trong SQL chuẩn có được giữ lại không |
| `repair_gain`, `repair_harm` | Số câu sửa từ sai thành đúng, và từ đúng thành sai |
| Token, chi phí, độ trễ p50/p95 | Hiệu quả |

Mọi điểm EX đi kèm khoảng tin cậy 95% (bootstrap, 1.000 lần, seed cố định). So hai cấu hình bằng bootstrap **theo cặp** trên cùng tập câu hỏi. SQL chuẩn bị lỗi hoặc timeout thì tính là sai và liệt kê riêng trong báo cáo.

### 6.5 Output mỗi lần chạy

```
runs/<ngày-giờ>_<config>_<split>/
├── config.yaml          # Bản chụp config
├── meta.json            # Model, git commit, seed, thời gian
├── predictions.jsonl    # Ghi từng dòng, chạy tiếp được khi bị ngắt
├── eval.jsonl           # Đúng/sai từng câu
└── summary.json
```

---

## 7. Thí nghiệm

Mỗi cấu hình chỉ thêm **một** thứ so với cấu hình trước để biết cái gì có tác dụng.

| Mã | Cấu hình | Thêm gì |
|---|---|---|
| E0 | Zero-shot | Tên bảng/cột, khóa, evidence |
| E1 | Rich schema | Mô tả cột và giá trị mẫu |
| E2 | Linking | Chỉ đưa bảng/cột liên quan |
| E3 | Repair | Tự sửa theo phản hồi, tối đa 3 lượt |
| E4 | Agent | Model tự gọi tool để khám phá, tối đa 8 lượt |
| E5 | Voting | Sinh 5 SQL, chọn kết quả xuất hiện nhiều nhất |

- Nếu E2 làm giảm điểm trên `tune` thì bỏ linking ở E3-E5 và ghi lại lý do. Kết quả âm vẫn là kết quả.
- E4 có ba tool: `list_tables()`, `describe_table(name)`, `run_query(sql)` (tối đa 20 dòng), và một hành động kết thúc `submit(sql)`.
- E5 xây trên cấu hình tốt nhất trong E1-E4. Bỏ các SQL lỗi trước khi bỏ phiếu.

---

## 8. Kế hoạch theo phase

Chỉ chuyển phase khi mọi mục "Xong khi" đều đạt.

### Phase 0: Dựng khung

- [ ] Tạo folder structure, `pyproject.toml`, `.env.example`, `.gitignore`, `CLAUDE.md`.
- [ ] Viết `types.py`, `config.py`, khung `cli.py`.

**Xong khi:** `pytest` và `ruff check .` chạy sạch, `text2sql --help` hoạt động.

### Phase 1: Dữ liệu và schema

- [ ] `dataset.py`: load, kiểm tra trường, chia tập theo `splits.yaml`.
- [ ] `schema.py`: đọc schema, CSV mô tả, giá trị mẫu.
- [ ] Lệnh `text2sql inspect --db superhero`.

**Xong khi:** in được thống kê số câu theo database và độ khó, schema của cả 11 database đọc không lỗi.

### Phase 2: Executor và chấm điểm (làm trước khi gọi LLM)

- [ ] `guard.py`, `executor.py`, `evaluate.py`.
- [ ] Test chặn: `DROP`, `DELETE`, `UPDATE`, `ATTACH`, `PRAGMA`, hai câu nối bằng `;`.
- [ ] Test timeout bằng recursive CTE chạy vô hạn.
- [ ] **Kiểm tra tự chấm:** đưa chính SQL chuẩn vào làm dự đoán.

**Xong khi:** SQL chuẩn tự chấm đạt 100%, trừ những câu lỗi/timeout đã được liệt kê; đưa `SELECT 1` cho mọi câu thì điểm gần 0.

### Phase 3: Baseline E0 và E1

- [ ] `llm.py`, `generate.py`, `pipeline.py`, hai prompt đầu tiên.
- [ ] Chạy `smoke`, đọc tay cả 20 kết quả, rồi mới chạy `tune`.

**Xong khi:** có `summary.json` cho E0 và E1; chạy lần hai lấy toàn bộ từ cache; `test_no_leakage.py` pass.

### Phase 4: E2 và E3

- [ ] `linking.py` cùng `linking_recall`.
- [ ] `repair.py` cùng `repair_gain` và `repair_harm`.

**Xong khi:** có bảng so sánh E0-E3 trên `tune`, kèm khoảng tin cậy và chi phí.

### Phase 5: E4, E5 và báo cáo

- [ ] `agent.py`, `voting.py`.
- [ ] Chốt prompt và config, commit, rồi mới chạy E0-E5 trên `holdout` **một lần**.
- [ ] Phân loại 50 lỗi (bảng dưới), kiểm tra tay nhãn chuẩn.

| Mã lỗi | Ý nghĩa |
|---|---|
| `wrong_table`, `wrong_column` | Chọn sai bảng, sai cột |
| `wrong_join` | Nối sai hoặc thiếu |
| `wrong_filter` | Sai điều kiện hoặc sai giá trị |
| `wrong_aggregation` | Sai SUM/COUNT/AVG, thiếu DISTINCT |
| `wrong_output` | Thừa/thiếu cột, sai định dạng |
| `misunderstood` | Hiểu sai câu hỏi |
| `gold_wrong` | Nhãn chuẩn sai |

**Xong khi:** có `reports/ablation.md` và `reports/error_analysis.md`, mỗi con số truy ngược được về một thư mục trong `runs/`.

### Phase 6: Demo

- [ ] `POST /query` nhận `db_id` và `question`, trả SQL, bảng kết quả và số lượt sửa.
- [ ] Giao diện: chọn database, nhập câu hỏi, xem SQL và bảng.
- [ ] Dockerfile. GitHub Actions chạy `ruff` và `pytest`, không gọi LLM thật.

**Xong khi:** người khác clone về, làm theo README là chạy được.

### Phase 7: Tiếng Việt

- [ ] Dịch 200 câu, rải đều theo độ khó. Giữ schema và giá trị gốc tiếng Anh. Tự đọc sửa từng câu.
- [ ] So tiếng Anh với tiếng Việt trên **cùng 200 câu**, cùng cấu hình.
- [ ] Thử phát hiện câu mơ hồ: khi 5 mẫu ở E5 cho kết quả khác nhau nhiều thì hỏi lại người dùng. Đo xem độ đồng thuận có dự đoán được đúng/sai không.

**Xong khi:** trả lời được tiếng Việt giảm bao nhiêu điểm và vì sao.

### Phase 8: Fine-tune (tùy chọn, cần GPU)

- [ ] Tải tập train BIRD, kiểm tra database không trùng với dev.
- [ ] QLoRA trên model code nhỏ (1.5B-3B), so với chính nó trước khi train.
- [ ] Sau đó mới thử GRPO với reward từ kết quả chạy SQL.

**Xong khi:** có bảng so điểm, độ trễ và chi phí giữa model nhỏ đã train với API.

---

## 9. Nội dung `CLAUDE.md`

Chép nguyên phần này vào `CLAUDE.md`:

```markdown
# Quy tắc dự án
- Đọc PLAN.md trước. Mỗi lần chỉ làm một phase, xong thì dừng và báo cáo.
- Chỉ `evaluate.py` được đọc SQL chuẩn. Không đưa SQL chuẩn vào prompt, log của pipeline hay phản hồi sửa lỗi.
- Không xem hay chỉnh prompt dựa trên tập `holdout`.
- Mọi SQL do LLM viết phải đi qua `guard.py` rồi `executor.py`.
- Trước khi gọi LLM trên hơn 20 câu, báo số câu, ước tính chi phí và chờ tôi đồng ý.
- Không bịa số liệu. Chưa chạy thì ghi "chưa chạy".
- Không tự sửa nhãn BIRD.
- Prompt nằm trong `prompts/`, tham số nằm trong `configs/`. Không hard-code.
- Mỗi module mới phải có test. Test không gọi API thật.
- Không commit `.env`, `data/raw`, `runs`.
- Nếu dữ liệu thực tế khác PLAN.md, dừng lại và nói rõ khác chỗ nào.

# Lệnh
- Test: `pytest`
- Lint: `ruff check .`
- Chạy: `text2sql run --config configs/e0_zero_shot.yaml --split smoke`
- Chấm: `text2sql eval --run runs/<tên>`
- So sánh: `text2sql compare runs/<a> runs/<b>`
```

---

## 10. Mẫu prompt và config

`prompts/generate.md`:

```text
You are an expert SQLite analyst. Write one SQLite SELECT query that answers the question.

Rules:
- Use only tables and columns in the schema.
- Return only the columns the question asks for.
- Quote identifiers that contain spaces or are reserved words.
- Think briefly, then put the final query in one ```sql block.

Schema:
{schema}

External knowledge:
{evidence}

Question:
{question}
```

`prompts/repair.md`:

```text
Your previous query did not return a usable result.

Question: {question}
External knowledge: {evidence}
Schema: {schema}
Previous query: {sql}
Database feedback: {feedback}

Find the cause and write a corrected query in one ```sql block.
If the feedback is an empty result and you believe that is the correct answer, repeat the same query.
```

`configs/e3_repair.yaml`:

```yaml
name: e3_repair
seed: 42
schema:
  descriptions: true
  sample_values: 3
linking:
  enabled: true
repair:
  enabled: true
  max_attempts: 3
agent:
  enabled: false
voting:
  n_samples: 1
llm:
  temperature: 0
  max_tokens: 2048
execution:
  timeout_s: 30
```

---

## 11. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Lộ đáp án vào pipeline | Tách `Example` và `GoldExample`, có test riêng |
| Tối ưu quá mức trên tập báo cáo | Chỉ chạy `holdout` sau khi đã chốt config |
| Model có thể đã thấy BIRD khi huấn luyện | Ghi rõ trong README; Phase 7 dùng câu hỏi tự dịch để giảm bớt, không loại bỏ được |
| Nhãn BIRD sai | Kiểm tra tay và báo cáo riêng |
| Tốn tiền API | Cache, `smoke` trước, `--max-cost` |
| Repair làm hỏng câu đang đúng | Theo dõi `repair_harm` |

---

## 12. Prompt để bắt đầu với Claude Code

**Lần đầu:**

```text
Đọc PLAN.md. Tóm tắt lại bài toán và nêu những điểm chưa rõ hoặc mâu thuẫn.
Sau đó làm Phase 0. Chạy pytest và ruff, rồi dừng và báo cáo.
```

**Các phase sau:**

```text
Làm Phase <N> trong PLAN.md. Viết test trước cho phần logic chính.
Khi xong, đối chiếu từng mục "Xong khi", đưa bằng chứng là output thật của lệnh, rồi dừng.
```

**Sau mỗi phase, để tự học:**

```text
Giải thích cho tôi các quyết định thiết kế trong phase vừa rồi như đang phỏng vấn:
vì sao chọn cách này, cách khác là gì, nhược điểm ở đâu. Hỏi lại tôi 3 câu.
```

---

## 13. Dòng CV mẫu

Chỉ điền số đo thật:

> Built an execution-guided Text-to-SQL system evaluated on BIRD dev (11 databases); improved execution accuracy from [A]% to [B]% over a zero-shot baseline through [technique], with a [C]-case error analysis and per-query cost tracking.
