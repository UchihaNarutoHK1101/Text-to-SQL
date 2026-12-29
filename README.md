# Text-to-SQL với model nhỏ

Gõ một câu hỏi bình thường, model viết câu SQL để lấy câu trả lời từ database. Dự án này train hai model nhỏ, Qwen2.5-Coder 0.5B và 1.5B, để làm việc đó tốt hơn, chỉ bằng một laptop có card RTX 4060 8 GB.

## Ví dụ

Câu hỏi: *Which team has the most victories as the home team in matches of the Bundesliga division?* (Đội nào thắng sân nhà nhiều nhất ở Bundesliga?)

Model 1.5B sau khi train viết:

```sql
SELECT T1.HomeTeam
FROM matchs AS T1
INNER JOIN divisions AS T2 ON T1.Div = T2.division
WHERE T2.name = 'Bundesliga' AND T1.FTR = 'H'
GROUP BY T1.HomeTeam
ORDER BY COUNT(T1.FTR) DESC
LIMIT 1
```

Kết quả: `Bayern Munich`, khớp đáp án. Câu này lấy từ tập val. Model còn được đọc cấu trúc database và một dòng gợi ý đi kèm câu hỏi trong bộ dữ liệu.

## Kết quả

Tỉ lệ câu có kết quả giống đáp án, đo trên 918 câu hỏi thuộc 7 database mà model không thấy khi train. Trong ngoặc là khoảng tin cậy 95%.

| Model | Trước khi train | Sau khi train |
|---|---|---|
| 0.5B | 13,7% (11,7 đến 15,9) | 36,2% (33,1 đến 39,2) |
| 1.5B | 33,1% (30,1 đến 36,5) | **48,8%** (46,0 đến 52,1) |

![Điểm và loss theo số vòng train](reports/figures/sft_phase4.svg)

Đây là điểm trên tập val, cũng là tập dùng để chọn bản tốt nhất, nên có thể hơi cao hơn thực tế. **Tập test chưa chạy.** Model còn yếu ở database địa lý `mondial_geo`, chỉ đúng 22,9%.

Thêm vòng tự sửa lỗi, tức là SQL chạy lỗi thì đưa lời báo lỗi lại cho model viết lại, tối đa 3 lần viết: bản 1.5B gốc tăng từ 33,1% lên 35,9%. Bản đã train chỉ từ 48,8% lên 49,1%, chưa đủ để nói là có tăng, nên vòng này để tắt.

### Học tăng cường (GRPO) trên bản 0.5B: chưa giúp tăng điểm

Từ bản 0.5B đã train, cho model viết 4 câu SQL cho mỗi câu hỏi, chạy thử trên database của tập train rồi thưởng theo kết quả: đúng hết được 1 điểm, đúng một phần được tối đa 0,2. Đo trên cùng 918 câu val, chênh lệch so từng câu với bản trước GRPO:

| Bước | Đúng | Chênh lệch, khoảng tin cậy 95% |
|---|---|---|
| Trước GRPO | **36,2%** | |
| 50 | 34,4% | -1,7 điểm (-4,0 đến +0,7) |
| 100 | 35,8% | -0,3 điểm (-2,7 đến +2,0) |
| 150 | 34,6% | -1,5 điểm (-4,1 đến +1,1) |
| 200 | 33,0% | -3,2 điểm (-5,8 đến -0,7) |

Điểm val giảm hai lần liền nên dừng sớm ở bước 200 trên 250. Bản tốt nhất (bước 100) không hơn bản trước GRPO, nên dự án vẫn dùng bản trước GRPO. Đây mới là một cấu hình, chạy một lần. Phân tích ở [ghi chép thí nghiệm](docs/lab_notes.md), số liệu gốc ở [reports/runs/grpo](reports/runs/grpo).

## Cách hoạt động

1. Đọc tên bảng, cột, khóa và mô tả cột của database, rút gọn nếu quá dài.
2. Ghép phần đó với câu hỏi thành prompt.
3. Model viết một câu SQL.
4. Code chặn mọi lệnh không phải `SELECT`, rồi chạy câu SQL ở chế độ chỉ đọc, có giới hạn thời gian.
5. Khi chấm điểm, so kết quả với kết quả của SQL đáp án.

Dữ liệu là [BIRD](https://bird-bench.github.io/): 8.131 câu để train, 918 câu val, 1.534 câu test. Ba phần không dùng chung database nào. Model được train bằng LoRA, tức là chỉ học một phần nhỏ gắn thêm vào model gốc.

## Cài và chạy

Cần Windows, Python 3.11 trở lên, [uv](https://docs.astral.sh/uv/) và GPU NVIDIA 8 GB. Repo **không chứa dữ liệu và model đã train**. BIRD phải tải khoảng 9,3 GB và cần thêm khoảng 24 GB trống khi xử lý.

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -e ".[train,dev]" "torch==2.16.0+cu132" --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match

# Tải và xử lý dữ liệu, làm dev trước
text2sql data download --split dev
text2sql data prepare --split dev
text2sql data download --split train
text2sql data prepare --split train

# Chấm model 1.5B gốc
text2sql run --config configs/eval/m0_b_descriptions_v2.yaml --split val
text2sql eval --run runs/<thư mục vừa tạo>

# Cho model sửa các SQL chạy lỗi trong lần chạy trên
text2sql repair --run runs/<thư mục vừa tạo>

# Train 1.5B, mất khoảng 6 tiếng rưỡi trên RTX 4060 Laptop
text2sql train sft --config configs/sft_1.5b.yaml

# Học tăng cường trên bản 0.5B đã train. Sửa dòng adapter trong config cho đúng thư mục của bạn
text2sql train grpo-pool --config configs/grpo_0.5b.yaml --folder runs/grpo/pool
text2sql train grpo --config configs/grpo_0.5b.yaml --pool runs/grpo/pool --folder runs/grpo/train
```

Kiểm tra code bằng `pytest` và `ruff check .`. Thêm `--help` sau lệnh bất kỳ để xem cách dùng.

## Tình trạng

Đã xong phần dữ liệu, bộ chấm điểm, train hai model, vòng tự sửa SQL lỗi và một lần thử học tăng cường (không tăng điểm). Chưa có giao diện để gõ câu hỏi. Còn lại: chấm trên tập test, thử câu hỏi tiếng Việt và làm bản demo.

Xem kỹ hơn: [ghi chép thí nghiệm](docs/lab_notes.md), [cách train và lý do chọn](docs/sft_plan.md), [kế hoạch đầy đủ](PLAN.md).
