# Nhật ký thí nghiệm

Mỗi mục ba dòng: thử gì, ra sao, vì sao.

## Phase 0

### 2026-12-22: kiểm tra khung code và phần cứng trên máy Windows

- **Thử gì:** tạo `.venv` bằng Python 3.12.12 (bản có sẵn của `uv`), cài `.[dev]`, chạy `pytest`, `ruff check .`, `text2sql doctor`; đọc `nvidia-smi`, dung lượng ổ đĩa, RAM, WSL.
- **Ra sao:** `ruff` sạch. `pytest` 11/11 pass khi đặt `PYTEST_DEBUG_TEMPROOT` sang thư mục khác; chạy `pytest` trơn thì 10 pass, 1 error. RTX 4060 Laptop, VRAM 8188 MB, driver 596.56, CUDA tối đa 13.2. Ổ D trống 59,8 GB, ổ C trống 9,5 GB. RAM 15,3 GB, lúc đo trống 4,7 GB. WSL2 chỉ có `docker-desktop`, chưa có Ubuntu. PyTorch chưa cài; sinh thử bằng model 0.5B: chưa chạy; nơi train: chưa chốt.
- **Vì sao:** lỗi pytest không do code: Windows từ chối truy cập thư mục tạm cũ `%TEMP%\pytest-of-<tên người dùng>` (tạo ngày 19/11/2026), nên fixture `tmp_path` không tạo được thư mục. Không dùng lệnh `python` mặc định vì nó là 3.10.6, còn dự án cần 3.11 trở lên.

### 2026-12-22: cài PyTorch CUDA, sinh thử bằng model 0.5B, thử nf4

- **Thử gì:** cài torch 2.16.0+cu132, transformers 5.27.1, trl 1.20.0, peft 0.22.0, bitsandbytes 0.51.0 (đủ danh sách ở `requirements-lock.txt`); chạy `text2sql model-check`; nạp model 0.5B dạng nf4 4-bit, gắn LoRA rồi chạy một lượt forward và backward trên GPU, không cập nhật trọng số.
- **Ra sao:** model 0.5B sinh đúng `SELECT superhero_name FROM superhero ORDER BY height_cm DESC LIMIT 1` trên `cuda`: 19 token, 1,98 giây (lần chạy sau 1,42 giây), VRAM đỉnh 961 MB. nf4: 168 lớp `Linear4bit`, 336 gradient LoRA đều hữu hạn, VRAM đỉnh 502 MB với một câu ngắn. Cài và tải mất 504 giây. `.venv` 3,8 GB, `.cache` 1,1 GB; ổ D còn 56 GB, ổ C còn 8,9 GB. **Chốt: train trên Windows**, chưa cần WSL2. VRAM và thời gian khi train thật: chưa chạy, đo ở Phase 4.
- **Vì sao:** lần thử nf4 đầu bị lỗi `No module named 'triton'`, vì transformers mặc định tự tải và chạy kernel tăng tốc từ Hugging Face Hub (`kernels-community/liger-kernels`), mà kernel này cần `triton`, gói torch chỉ kéo theo trên Linux. Đặt `USE_HUB_KERNELS=NO` thì chạy được. Phase 4 phải tắt kernel này khi train.

## Phase 1

### 2026-12-22: BIRD dev, guard, executor, schema

- **Thử gì:** tải `dev.zip` (346 MB, bản 27/06/2024, MD5 khớp ETag của server); viết `guard.py`, `executor.py`, `schema.py`, `dataset.py`, `prepare.py`; chạy `text2sql data prepare --split dev` và `data stats`.
- **Ra sao:** cấu trúc khớp PLAN: 1.534 câu, 11 database, đủ 6 trường; simple 925, moderate 464, challenging 145. Schema cả 11 database đọc không lỗi, chạy hai lần cho JSON giống hệt. Schema đầy đủ dài 539 đến 6.737 token (trung vị 2.429). Sau khi rút gọn, 1.534/1.534 câu vừa budget 2.200: 444 câu không phải rút, 770 câu dừng ở bước 2, 320 câu tới bước 3, không câu nào phải bỏ cột.
- **Vì sao:** lưu schema dạng JSON tách khỏi hàm in, vì cách in tới Phase 3 mới chốt mà database train thì đã xóa. `guard.py`, `executor.py` làm sớm hơn PLAN (Phase 2) và `prompting.py` có bản tối thiểu (Phase 3), vì lọc mẫu cần chạy SQL chuẩn và đếm độ dài prompt. Executor có thêm giới hạn 5 triệu dòng, vượt quá thì tính là lỗi chứ không cắt bớt, để truy vấn hỏng không chiếm hết RAM.

### 2026-12-22: BIRD train, dung lượng từng database

`train.zip` 8,92 GB tải trong 1.447 giây. Đúng 9.428 câu, 69 database, 4 trường (`db_id`, `question`, `evidence`, `SQL`; không có `question_id` và `difficulty`). Tổng khi giải nén: 32,41 GB.

| Database | Số câu | Giải nén (GB) |
|---|---|---|
| bike_share_1 | 113 | 5.209 |
| donor | 160 | 4.498 |
| codebase_comments | 124 | 4.498 |
| movie_platform | 167 | 4.311 |
| world_development_indicators | 157 | 2.452 |
| language_corpus | 136 | 2.383 |
| talkingdata | 206 | 1.904 |
| music_platform_2 | 69 | 1.554 |
| coinmarketcap | 48 | 1.508 |
| retails | 245 | 1.028 |
| authors | 174 | 0.616 |
| sales_in_weather | 80 | 0.464 |
| software_company | 75 | 0.342 |
| menu | 108 | 0.272 |
| food_inspection_2 | 139 | 0.217 |
| image_and_language | 139 | 0.139 |
| sales | 107 | 0.130 |
| airline | 92 | 0.123 |
| works_cycles | 474 | 0.115 |
| movielens | 98 | 0.086 |
| college_completion | 76 | 0.071 |
| social_media | 78 | 0.069 |
| chicago_crime | 188 | 0.067 |
| public_review_platform | 381 | 0.065 |
| synthea | 185 | 0.039 |
| address | 150 | 0.027 |
| retail_complains | 168 | 0.025 |
| mental_health_survey | 50 | 0.018 |
| olympics | 169 | 0.018 |
| app_store | 63 | 0.018 |
| soccer_2016 | 258 | 0.017 |
| music_tracker | 45 | 0.015 |
| movies_4 | 158 | 0.013 |
| shakespeare | 110 | 0.012 |
| european_football_1 | 57 | 0.012 |
| citeseer | 19 | 0.007 |
| hockey | 207 | 0.007 |
| professional_basketball | 157 | 0.007 |
| superstore | 116 | 0.007 |
| movie_3 | 325 | 0.006 |
| trains | 40 | 0.005 |
| food_inspection | 83 | 0.005 |
| books | 198 | 0.004 |
| legislator | 177 | 0.004 |
| video_games | 201 | 0.003 |
| regional_sales | 164 | 0.002 |
| mondial_geo | 293 | 0.002 |
| movie | 46 | 0.002 |
| genes | 23 | 0.002 |
| cookbook | 69 | 0.001 |
| ice_hockey_draft | 84 | 0.001 |
| beer_factory | 131 | 0.001 |
| restaurant | 117 | 0.001 |
| simpson_episodes | 210 | 0.001 |
| university | 150 | 0.001 |
| law_episode | 114 | 0.001 |
| car_retails | 126 | 0.000 |
| craftbeer | 6 | 0.000 |
| student_loan | 203 | 0.000 |
| disney | 115 | 0.000 |
| world | 99 | 0.000 |
| book_publishing_company | 73 | 0.000 |
| shooting | 28 | 0.000 |
| cars | 84 | 0.000 |
| shipping | 106 | 0.000 |
| retail_world | 373 | 0.000 |
| computer_student | 72 | 0.000 |
| cs_semester | 113 | 0.000 |
| human_resources | 59 | 0.000 |

### 2026-12-22: BIRD train, lọc mẫu, chia tập, schema_recall

- **Thử gì:** `text2sql data prepare --split train`: giải nén lần lượt 69 database, lưu schema, chạy SQL chuẩn (timeout 30 giây), xóa bản giải nén; rồi `text2sql data stats`.
- **Ra sao:** 69/69 database xong trong 2.725 giây, không bỏ cái nào. Train 8.131 câu (62 database), val 918 câu (7 database, 9,7%), loại 379: 355 lỗi, 18 timeout, 6 trùng, 0 quá dài. Mẫu dùng được cho GRPO: 1.710. Train, val, test không chung `db_id` hay câu hỏi. `schema_recall` trên val: 918/918 (100%). Ổ D còn 36 GB, `data/raw` 20 GB.
- **Vì sao:** 330/355 câu lỗi nằm ở `retail_world`: file database trong BIRD là phiên bản khác với bản mà SQL chuẩn được viết cho, thiếu bảng `Territories`, cột `Salary`, `ReportsTo`. Recall 100% là vì ở budget 2.200 không câu val nào phải bỏ cột; ép budget xuống 1.000 thì còn 98,6%. Riêng works_cycles: 464 câu, 455 cột, giữ trung bình 196, đủ cột 411/464 (88.6%), nên `works_cycles` trong train có câu mà schema đưa cho model bị thiếu cột.
- **Giới hạn:** bước lọc chỉ bắt được SQL không chạy được, không bắt được SQL chạy được nhưng sai nghĩa. `mondial_geo` chiếm 293/918 câu val, nên khi chọn checkpoint cần xem điểm theo từng database.

## Phase 2

### 2026-12-22: bộ chấm điểm

- **Thử gì:** viết `evaluate.py`, `report.py`, `runs.py`, lệnh `eval`, `compare`, `check-scorer`; chấm thử với dự đoán là SQL chuẩn và `SELECT 1` trên toàn bộ val và test; so với logic của script chính thức trên 2.754 cặp SQL của val (SQL chuẩn, SQL của câu khác cùng database, SQL chuẩn bị sửa).
- **Ra sao:** SQL chuẩn đạt 918/918 trên val và 1.532/1.534 trên test. Hai câu test có SQL chuẩn chạy quá 30 giây trên máy này: `test-518`, `test-701`, được liệt kê ở `broken_gold` và tính sai. `SELECT 1` đạt 2,72% trên val và 2,48% trên test. So với logic chính thức: 2.754/2.754 cặp cho cùng kết quả.
- **Vì sao:** `SELECT 1` không về đúng 0 vì một số câu có đáp án đúng bằng 1. Hai câu quá giờ làm điểm tối đa trên test là 99,87%.

Khác biệt so với [script chính thức của BIRD](https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/main/bird/llm/src/evaluation.py) (chỉ đọc, không chạy):

| | Script chính thức | Dự án này |
|---|---|---|
| So kết quả | `set(pred) == set(gold)` | Giống |
| Timeout | 30 giây cho cả cặp SQL dự đoán và SQL chuẩn | 30 giây cho từng câu, quá giờ thì chạy lại một mình |
| Chữ không phải UTF-8 | Báo lỗi, tính sai | Thay ký tự hỏng rồi so tiếp |
| Lệnh ghi dữ liệu | Không chặn | Guard và authorizer chặn |
| Kết quả quá 5 triệu dòng | Không giới hạn | Tính là lỗi |

## Phase 3

Mọi số ở phase này là của M0 (Qwen2.5-Coder-1.5B-Instruct gốc), greedy, `repetition_penalty: 1.0`. Chưa chạy trên test.

### 2026-12-22: smoke 20 câu, bf16 so với nf4

- **Thử gì:** `text2sql run` với schema đầy đủ và prompt gốc trên 20 câu smoke, lô tối đa 16, một lần bf16 và một lần nf4 4-bit; đọc tay 20 kết quả bf16.
- **Ra sao:** cả hai đúng 6/20. bf16: 36,7 giây, VRAM đỉnh 6.508 MB. nf4: 58,0 giây, 4.722 MB. 15/20 câu mở đầu bằng giải thích dù prompt cấm. Lỗi hay gặp nhất là gọi cột không có trong bảng (6 câu).
- **Vì sao:** bf16 vừa VRAM và nhanh hơn khi suy luận. 20 câu quá ít để kết luận độ chính xác của hai kiểu có khác nhau hay không. Vài câu sai do SQL chuẩn của BIRD, ví dụ `train-1501` hỏi "Lorri Simons" mà SQL chuẩn tìm "Simonis".

### 2026-12-23: 3 cách in schema và 3 prompt trên 918 câu val

- **Thử gì:** in schema (a) tên, kiểu, khóa; (b) thêm mô tả; (c) thêm giá trị mẫu. Prompt gốc; v2 bỏ dòng "Output only" và đặt câu cấm giải thích ở cuối; v3 là v2 thêm lời dặn về cột, khóa, giá trị. Ngân sách schema 2.200, bf16.
- **Ra sao:** xem bảng. Prompt gốc: (a) hơn (b) 3,9 điểm và hơn (c) 5,4 điểm, có ý nghĩa. Prompt v2: (a) và (b) ngang nhau (b hơn 0,4 điểm, CI -1,7 đến 2,9); (c) kém (b) 2,3 điểm (CI 0,4 đến 4,4). v3 không hơn v2 (-1,3 điểm, CI -3,3 đến 0,7).
- **Vì sao:** với prompt gốc, schema càng dài model càng hay giải thích trước khi viết SQL (viết SQL ngay: a 720, b 434, c 330 câu trên 918). Bắt trả SQL ngay thì (b) tăng 4,4 điểm và (c) tăng 3,6 điểm, còn (a) không đổi, nên phần lớn khoảng cách ban đầu đến từ kiểu trả lời, không hẳn từ schema dài.

| Schema | Prompt | EX | CI 95% | EX trung bình theo database | valid_rate | silent_error_rate | Giây sinh SQL |
|---|---|---|---|---|---|---|---|
| a | gốc | 32,7% | 29,6 đến 35,8 | 34,5% | 60,3% | 27,7% | 678 |
| b | gốc | 28,8% | 26,1 đến 31,9 | 29,1% | 53,9% | 25,2% | 1.452 |
| c | gốc | 27,2% | 24,5 đến 30,1 | 28,8% | 54,2% | 27,0% | 1.461 |
| a | v2 | 32,7% | 29,8 đến 35,6 | 34,4% | 61,4% | 28,8% | 255 |
| a | v3 | 31,4% | 28,4 đến 34,3 | 30,3% | 57,2% | 25,8% | 282 |
| b | v2 | 33,1% | 30,1 đến 36,5 | 36,3% | 58,9% | 25,8% | 394 |
| c | v2 | 30,8% | 27,8 đến 34,0 | 30,5% | 59,8% | 29,0% | 520 |

- **Giới hạn:** đã thử 7 tổ hợp trên cùng 918 câu, nên chênh lệch nhỏ có thể là may rủi. Trung bình theo database bị `craftbeer` (6 câu) kéo mạnh. Với `european_football_1` (57 câu), (b) v2 chỉ đúng 8,8%, còn (a) v2 đúng 19,3%. Thời gian của (b) và (c) với prompt gốc bị chậm thêm vì VRAM giữ chỗ tới 9,4 GB, vượt 8 GB của GPU; hai lần chạy sau đã giảm `batch_tokens`.

### 2026-12-23: works_cycles (455 cột)

- **Thử gì:** đếm số câu còn đủ cột cần dùng ở ngân sách 2.200; thử dạng in mỗi bảng một dòng chỉ có tên cột. SQL chuẩn chỉ dùng để đo, không dùng để chọn cột.
- **Ra sao:** đủ cột: (a) 390/464, (b) 409/464, (c) 411/464. Dạng một dòng mỗi bảng giữ đủ 455 cột trong 1.737 token, nên đủ 464/464, nhưng mất kiểu dữ liệu và khóa ngoại.
- **Vì sao:** in mỗi cột một dòng tốn khoảng 3.580 token kể cả khi không có mô tả. Dạng một dòng mỗi bảng đã có trong `schema.py` từ Phase 4: database nào quá dài cũng rơi về dạng này trước khi phải bỏ cột.

### 2026-12-23: bản thử train làm đơ máy

- **Thử gì:** đo VRAM khi train trên các mẫu dài nhất, chưa đặt trần VRAM, trong lúc máy còn chạy dự án khác và Ollama.
- **Ra sao:** bản thử chiếm 11 đến 13 GB trên card 8 GB, driver báo lỗi, ổ đĩa lên 100% và máy đơ. Không mất dữ liệu.
- **Vì sao:** có lẽ VRAM thiếu nên Windows tràn sang RAM rồi xuống pagefile (suy luận, không có số đo đúng lúc đơ). Từ nay mọi lệnh dùng GPU qua `guardrails.py`: trần 7 GB, thiếu bộ nhớ thì chờ hoặc lưu rồi dừng.

### 2026-12-23: tốc độ và VRAM khi train

- **Thử gì:** một mẫu cỡ vừa (1.454 token) và một nhóm mẫu dài (khoảng 2.440 token), đổi cách đệm và số lớp được checkpoint.
- **Ra sao:** xem bảng. trl tự đệm lên bội số 128, bỏ đi thì nhanh hơn khoảng 10%. Checkpoint cách một lớp nhanh thêm 9% nhưng VRAM sát trần nên không dùng.
- **Vì sao:** không đệm thì ít token phải tính hơn. Gradient checkpointing không lưu kết quả giữa chừng mà tính lại khi cần, nên tốn thời gian để đổi lấy VRAM.

| Model | Cách chạy | Giây mỗi mẫu vừa / dài | VRAM thực dùng, vừa / dài |
|---|---|---|---|
| 0.5B | đệm 128 | 0,74 / 1,27 | 2,9 / 3,8 GB |
| 0.5B | không đệm | 0,67 / 1,14 | 2,9 / 3,7 GB |
| 0.5B | không đệm, checkpoint cách một lớp | 0,61 / 1,04 | 4,6 / 6,2 GB |
| 1.5B | đệm 128 | 1,46 / 2,58 | 5,2 / 6,1 GB |
| 1.5B | không đệm | 1,33 / 2,26 | 5,2 / 6,0 GB |

### 2026-12-23: chỗ phí VRAM trong trl

- **Thử gì:** tự tính loss chỉ trên token của câu SQL (`answer_loss`), thay cho loss của trl.
- **Ra sao:** loss 4 bước khớp bản cũ (0,2626; 0,3101; 0,2075 so với 0,2073; 0,1796 so với 0,1804). Trên mẫu dài nhất, 1.5B còn 5,4 GB; 0.5B còn 4,7 GB khi chỉ checkpoint một nửa số lớp. Các số trong bảng tốc độ ở trên là trước khi sửa.
- **Vì sao:** trl cần triton mới bỏ qua được token prompt. Windows không có triton, nên trl tính xác suất cả bảng từ vựng cho từng token prompt rồi bỏ đi. Nhiều khả năng đây là nguyên nhân chính của mức 11 GB. Bản thử cả chuỗi từng lỗi một lần ở 1.5B vì chỗ này.

### 2026-12-23: kiểm tra trước khi train thật

- **Thử gì:** cho 0.5B học 20 mẫu trong 40 bước rồi viết lại; chạy cả chuỗi với 32 mẫu, giết giữa chừng rồi chạy lại.
- **Ra sao:** viết lại đúng nguyên văn 20/20. Chuỗi bỏ qua bước đã xong và chạy lại bước đang dở. Gộp adapter vào model trước khi chấm giảm thời gian sinh 20 câu từ 34,5 còn 17,2 giây.
- **Vì sao:** học thuộc được nghĩa là phần che prompt, loss và cập nhật trọng số đều đúng. Không gộp thì mỗi lớp phải tính thêm nhánh LoRA.

### Giải thích các lựa chọn khi SFT

- **LoRA:** giữ nguyên model gốc, chỉ học một phần nhỏ gắn thêm vào các lớp. Nhờ vậy 1.5B vừa card 8 GB.
- **r = 64:** độ lớn của phần gắn thêm. Lớn hơn thì học được nhiều hơn, nhưng tốn VRAM và dễ học vẹt hơn.
- **alpha = 128:** phần gắn thêm được nhân với alpha/r, ở đây là 2.
- **dropout = 0,05:** tắt ngẫu nhiên 5% tín hiệu vào phần gắn thêm khi train, để đỡ học vẹt.
- **Learning rate = 1e-4:** độ lớn mỗi lần sửa. Tăng dần trong 5% đầu, rồi giảm dần theo cosine.
- **Batch 1, cộng dồn 16:** card chỉ chạy được từng mẫu, nên cộng gradient của 16 mẫu rồi mới sửa một lần.
- **Tối đa 3 epoch:** khoảng 1.527 bước, LitE-SQL chạy 2.000 bước. Cứ nửa epoch chấm EX trên val, giữ bản tốt nhất, giảm hai lần liên tiếp thì dừng.
- **Chỉ học SQL:** token của prompt bị che nên không tính vào loss. Rủi ro: Think2SQL thấy SFT chỉ có SQL giúp model 3B nhưng làm model 7B kém đi.

### 2026-12-23: chuỗi SFT đầu tiên trên val (đang dở)

- **Thử gì:** train 0.5B bằng LoRA r=64 theo `docs/sft_plan.md`. Thử hai cách in schema trên 2.000 câu, rồi train trên đủ 8.131 câu với cách được chọn.
- **Ra sao:** xem bảng. S1 dừng ở bước 773/1.527, 1.5B (M1) chưa train. Hai cách in schema ngang nhau (chênh -0,5 điểm, CI -2,6 đến 1,5) nên giữ cách không có giá trị mẫu. Bản S1 tốt nhất hơn M0 (1.5B chưa train, 33,1%) 3,1 điểm, nhưng CI từ -0,2 đến 6,1 nên chưa chắc chắn.
- **Vì sao:** 0.5B gốc chỉ viết được SQL chạy được ở 35,8% câu, sau khi train là 68,4%, nên một phần lớn mức tăng có lẽ đến từ việc viết đúng cú pháp và đúng tên cột. Chưa xem từng câu lỗi. Chuỗi dừng vì ổ C xuống dưới 5 GB khi Lenovo Vantage tự tải driver, sau đó bị tắt lúc Windows đăng xuất.

| Model | Dữ liệu train | Bước | EX trên val | CI 95% | valid_rate |
|---|---|---|---|---|---|
| 0.5B gốc (S0) | không | 0 | 13,7% | 11,7 đến 15,9 | 35,8% |
| 0.5B, có mô tả | 2.000 câu | 188 | 30,1% | 27,2 đến 33,1 | 60,7% |
| 0.5B, có mô tả | 2.000 câu | 375 | 30,9% | 28,1 đến 33,9 | 56,6% |
| 0.5B, thêm giá trị mẫu | 2.000 câu | 188 | 29,6% | 26,9 đến 32,7 | 58,8% |
| 0.5B, thêm giá trị mẫu | 2.000 câu | 375 | 30,4% | 27,7 đến 33,6 | 58,9% |
| 0.5B (S1), có mô tả | 8.131 câu | 254 | 28,4% | 25,6 đến 31,4 | 56,8% |
| 0.5B (S1), có mô tả | 8.131 câu | 509 | **36,2%** | 33,1 đến 39,2 | 68,4% |
| 0.5B (S1), có mô tả | 8.131 câu | 764 | 36,2% | 33,2 đến 39,4 | 65,8% |

Số gốc của mọi lần chạy nằm trong `reports/runs/`.

### 2026-12-23: 0.5B sai ở đâu trên val (S1, chưa train xong)

- **Thử gì:** chia lỗi của các bản đã chấm theo loại và theo database; với lỗi "no such column", tra xem cột đó có trong schema không.
- **Ra sao:** xem bảng. Từ bước 509 tới 764 số câu đúng giữ nguyên 332, còn lỗi sai cột tăng từ 274 lên 300. Trong 274 lỗi đó, 134 là cột có thật nhưng gắn nhầm bảng, 131 là cột có thật mà câu SQL thiếu bảng chứa nó, chỉ 9 là tên không có trong schema.
- **Vì sao:** model nhớ tên cột nhưng chưa nối được cột với đúng bảng. `mondial_geo` chiếm 130 trong 274 lỗi. valid_rate giảm vì hai bản đổi nhiều câu cho nhau (43 câu đang đúng thành sai cột, 44 câu ngược lại) và thêm câu vốn chạy được nhưng sai kết quả nay sai cột. Chưa biết đây là xu hướng hay dao động giữa hai lần chấm.

| Loại (918 câu) | S0 | S1 bước 254 | S1 bước 509 | S1 bước 764 |
|---|---|---|---|---|
| Đúng | 126 | 261 | 332 | 332 |
| Sai cột | 536 | 376 | 274 | 300 |
| Chạy được, sai kết quả | 124 | 179 | 211 | 196 |
| Chạy được, kết quả rỗng | 79 | 81 | 85 | 76 |
| Khác | 53 | 21 | 16 | 14 |

| Database | Số câu | M0 (1.5B gốc) | S0 | S1 bước 509 |
|---|---|---|---|---|
| books | 198 | 46,5% | 18,7% | 59,6% |
| craftbeer | 6 | 50,0% | 16,7% | 16,7% |
| european_football_1 | 57 | 8,8% | 3,5% | 24,6% |
| image_and_language | 139 | 40,3% | 18,7% | 37,4% |
| mondial_geo | 293 | 18,8% | 7,5% | 16,4% |
| synthea | 185 | 39,5% | 13,0% | 43,8% |
| trains | 40 | 50,0% | 35,0% | 45,0% |

### 2026-12-23: train ban ngày cùng Chrome, Docker, ChatGPT

- **Thử gì:** chạy tiếp S1 từ bước 773 trong lúc máy đang được dùng.
- **Ra sao:** chốt an toàn dừng ở bước 863 và 867 vì bộ nhớ cấp phát được còn 2,8 rồi 1,1 GB (mức cần 3,0). Checkpoint đều được lưu.
- **Vì sao:** Windows tính cả VRAM vào bộ nhớ cấp phát, nên một lượt train cần khoảng 7 GB, cộng Chrome, WSL và ChatGPT là chạm trần. Trước đó mỗi lần dừng bị tính là một lần lỗi, ba lần là bỏ qua S1. Nay dừng an toàn không tính là lỗi, bước đó chờ máy rảnh rồi đi tiếp.

### 2026-12-23: 0.5B train xong (S1)

- **Thử gì:** train 0.5B đủ 3 epoch trên 8.131 câu, chấm val sau mỗi nửa epoch, so từng cặp với S0.
- **Ra sao:** EX theo mốc: 28,4; 36,2; 36,2; 35,8; 35,8; 35,1%. Giữ bản bước 509 (1 epoch). So với S0 tăng 22,4 điểm (CI 19,3 đến 25,6): 234 câu từ sai thành đúng, 28 câu ngược lại.
- **Vì sao:** từ sau epoch 1, loss train còn giảm (khoảng 0,18 xuống 0,06) mà EX không tăng, giống dấu hiệu học thuộc tập train. Bản tốt nhất được chọn trên chính val nên 36,2% có thể hơi cao hơn thực tế.

### 2026-12-23: 1.5B train xong (M1)

- **Thử gì:** train 1.5B đủ 3 epoch trên 8.131 câu, cùng cách với S1, chấm val sau mỗi nửa epoch, so từng cặp với M0 ở cùng prompt và cách in schema.
- **Ra sao:** EX theo mốc: 44,7; 47,4; 48,8; 45,9; 46,5; 47,1%. Giữ bản bước 764 (1,5 epoch): 48,8% (CI 46,0 đến 52,1), valid_rate 85,0%. So với M0 (33,1%) tăng 15,7 điểm (CI 12,5 đến 19,1): 196 câu từ sai thành đúng, 52 câu ngược lại. Dừng một lần vì thiếu bộ nhớ (21:07 đến 21:17), không mất bước nào.
- **Vì sao:** loss train giảm thành bậc ngay đầu epoch 2 và epoch 3, còn EX thì không tăng nữa, giống dấu hiệu học thuộc. Bước 764 không hơn bước 509 hay 1527 ngoài sai số, chỉ hơn rõ bước 1018. Bản được chọn trên chính val nên 48,8% có thể hơi cao hơn thực tế.

![Điểm val và loss theo số epoch](../reports/figures/sft_phase4.svg)

### 2026-12-23: 1.5B sai ở đâu trên val (M1)

- **Thử gì:** chia 918 câu theo loại lỗi và theo database, cùng cách với S1.
- **Ra sao:** xem bảng. Trong 132 lỗi sai cột của bản được chọn, 129 là cột có thật trong schema nhưng dùng sai chỗ; 97 lỗi nằm ở `mondial_geo`.
- **Vì sao:** SFT chữa được phần lớn lỗi sai cột (327 xuống 132). Lỗi còn lại nhiều nhất là SQL chạy được nhưng sai kết quả, tăng từ 173 lên 245, vì nhiều câu trước bị lỗi nay chạy được mà vẫn sai nghĩa. Bước tự sửa lỗi ở Phase 5 chỉ thấy được lỗi có thông báo và kết quả rỗng.

| Loại (918 câu) | M0 | M1 bước 254 | M1 bước 509 | M1 bước 764 | M1 bước 1018 | M1 bước 1527 |
|---|---|---|---|---|---|---|
| Đúng | 304 | 410 | 435 | 448 | 421 | 432 |
| Sai cột | 327 | 135 | 117 | 132 | 163 | 158 |
| Chạy được, sai kết quả | 173 | 275 | 273 | 245 | 260 | 247 |
| Chạy được, kết quả rỗng | 64 | 87 | 85 | 87 | 66 | 72 |
| Khác | 50 | 11 | 8 | 6 | 8 | 9 |

| Database | Số câu | M0 | M1 bước 764 |
|---|---|---|---|
| books | 198 | 46,5% | 75,8% |
| craftbeer | 6 | 50,0% | 0,0% |
| european_football_1 | 57 | 8,8% | 50,9% |
| image_and_language | 139 | 40,3% | 65,5% |
| mondial_geo | 293 | 18,8% | 22,9% |
| synthea | 185 | 39,5% | 46,5% |
| trains | 40 | 50,0% | 62,5% |

### 2026-12-23: tải lại bản M1 đã lưu và chấm lại

- **Thử gì:** nạp adapter trong `m1-train/best` ở tiến trình mới (`configs/eval/m1.yaml`), chấm lại 918 câu val.
- **Ra sao:** SQL giống hệt 918/918 câu, EX vẫn 48,8%.
- **Vì sao:** sinh kiểu greedy, cùng lô và cùng kiểu số nên kết quả lặp lại được. Bản S1 chưa chấm lại.

### Setting thật của S1 và M1

Lấy từ `config.yaml` trong thư mục train, `training/sft.py`, `configs/eval/` và `configs/safety.yaml`. PLAN mục 7.3 vẫn ghi bản đầu (r=16, alpha=32, 2 epoch, nf4, val 200 câu); chỗ khác nhau nằm ở mục 5 của [kế hoạch SFT](sft_plan.md).

| Nhóm | Setting | S1 (0.5B) | M1 (1.5B) |
|---|---|---|---|
| Model | Bản gốc | Qwen2.5-Coder-0.5B-Instruct | Qwen2.5-Coder-1.5B-Instruct |
| | Kiểu số | bf16, không nén | như S1 |
| LoRA | r / alpha / dropout | 64 / 128 / 0,05 | như S1 |
| | Lớp áp dụng | `all-linear` | như S1 |
| Tối ưu | Optimizer | AdamW (`adamw_torch_fused`), weight decay 0,01 | như S1 |
| | Learning rate | 1e-4, warmup 5% số bước, rồi giảm theo cosine | như S1 |
| | Cắt gradient | 1,0 | như S1 |
| | Batch | 1, cộng dồn 16 | như S1 |
| | Số vòng, số bước | 3 epoch, 1.527 bước, chạy hết | như S1 |
| | Seed | 42 | như S1 |
| Dữ liệu | Số mẫu | 8.131 | như S1 |
| | Độ dài tối đa | 3.072 token, không ghép mẫu, không đệm | như S1 |
| | Schema | tên, kiểu, khóa, mô tả; không có giá trị mẫu; tối đa 2.200 token | như S1 |
| | Prompt | `prompts/generate_v2.md` | như S1 |
| | Loss | chỉ tính trên token của câu trả lời | như S1 |
| Tiết kiệm VRAM | Gradient checkpointing | cách một lớp | mọi lớp |
| Chọn bản | Chấm | EX trên 918 câu val, mỗi nửa epoch | như S1 |
| | Dừng sớm | hai lần chấm liên tiếp đều giảm | như S1 |
| | Bản được giữ | bước 509 (1 epoch) | bước 764 (1,5 epoch) |
| Sinh SQL khi chấm | Cách sinh | greedy, repetition penalty 1,0, tối đa 512 token, dừng khi viết xong khối SQL | như S1 |
| | Lô | 64 câu, tối đa 40.000 token | 48 câu, tối đa 40.000 token |
| | Giới hạn mỗi câu SQL | 30 giây | như S1 |
| An toàn | Trần VRAM | 7 GB | như S1 |
| | Lưu rồi tạm dừng khi | RAM dưới 1,5 GB hoặc bộ nhớ cấp phát dưới 3 GB, ba lần đo liền, cách nhau 10 giây | như S1 |

Phiên bản: Python 3.12.12, torch 2.16.0+cu132, transformers 5.27.1, trl 1.20.0, peft 0.22.0. Danh sách đầy đủ ở `requirements-lock.txt`.

## Phase 5: tự sửa lỗi, 25/12/2026

`text2sql repair` chạy lại lần viết đầu đã lưu, SQL nào bị chặn, lỗi hoặc quá 30 giây thì đưa câu cũ và lời báo lỗi lại cho model (`prompts/repair.md`), tối đa 3 lần viết tính cả lần đầu. Model lặp lại đúng câu cũ thì dừng. Vòng này không đọc đáp án. Chỉ thử một bản prompt, đúng bản trong PLAN, không chỉnh theo val.

| Model (1.5B, 918 câu val) | Câu bị lỗi | EX trước | EX sau | Chênh lệch, 95% CI | Cứu được | Làm hỏng |
|---|---|---|---|---|---|---|
| M0+R, bản gốc | 377 | 33,1% | 35,9% (32,9 đến 39,2) | +2,8 điểm (1,9 đến 3,9) | 26 | 0 |
| M1+R, sau SFT | 138 | 48,8% | 49,1% (46,2 đến 52,3) | +0,3 điểm (0,0 đến 0,8) | 3 | 0 |

- **Thử gì:** cho M0 và M1 (bước 764) tự sửa SQL chạy lỗi trên val, dùng lại lần viết đầu đã chấm.
- **Ra sao:** M0 tăng rõ, M1 gần như không: cứu 3 câu, khoảng tin cậy chạm 0. Làm hỏng bằng 0 là do cách làm, vì chỉ sửa câu đã lỗi, mà câu lỗi thì chắc chắn đang sai. Cái giá thật là lỗi nhìn thấy được biến thành kết quả sai không báo: 35 câu ở M0, 6 câu ở M1. Mất thêm khoảng 1 giây cho mỗi câu phải sửa.
- **Vì sao:** M1 chép lại y nguyên câu SQL cũ ở lần sửa đầu trong 114/138 câu (M0: 234/377). Khả năng cao vì SFT chỉ dạy viết một lượt từ prompt sinh SQL, không có mẫu sửa lỗi; chưa làm thí nghiệm để chứng minh. Ở `mondial_geo` 98 câu bị lỗi, chỉ cứu được 2.

**Quyết định đề xuất:** tắt với M1, vẫn báo M1+R trong bảng cuối như PLAN yêu cầu.

M1 bị chốt an toàn dừng hai lần khi bộ nhớ cấp phát còn dưới 3 GB, chạy tiếp từ `attempts.jsonl`, không mất câu nào. Báo cáo ở `reports/runs/repair/`.

## Phase 6: học tăng cường (GRPO) trên 0.5B

### 2026-12-28: chạy thử, chưa train chính

- **Thử gì:** cho S1 (0.5B, bước 509) viết thử 96 câu của tập train, mỗi câu 8 lần ở nhiệt độ 1,0, rồi chạy 15 bước GRPO (4 câu hỏi x 4 bản viết mỗi bước) và thử lưu ở bước 3, chạy tiếp tới bước 6.
- **Ra sao:** 60/96 câu vừa sức (31 câu luôn sai, 5 câu luôn đúng). Khoảng 18,5 giây mỗi bước. Điểm thưởng từng bước 0,25 đến 0,81, chưa nói lên xu hướng vì mỗi bước là câu hỏi khác nhau. Lưu và chạy tiếp được. Chưa chấm trên val.
- **Vì sao:** hai lần thử đầu bị chốt an toàn dừng ở bước 4 vì PyTorch giữ 7 GB VRAM dù chỉ cần 5,6 GB, mà Windows tính cả phần giữ thừa vào bộ nhớ cấp phát. Giảm lô từ 4 xuống 2 câu và trả phần thừa sau mỗi lượt thì VRAM giữ còn 5,9 GB.

Luật thêm so với PLAN: SQL chỉ in hằng số được 0 điểm, kể cả khi trùng đáp án.

### 2026-12-28: train chính, dừng sớm ở bước 200

S1 trước GRPO đúng 36,2% trên 918 câu val, SQL chạy được 68,4%. Chênh lệch dưới đây so từng câu với S1.

| Bước | EX | Chênh lệch, 95% CI | Sai thành đúng | Đúng thành sai | SQL chạy được |
|---|---|---|---|---|---|
| 50 | 34,4% | -1,7 điểm (-4,0 đến +0,7) | 54 | 70 | 69,5% |
| 100 | 35,8% | -0,3 điểm (-2,7 đến +2,0) | 64 | 67 | 71,9% |
| 150 | 34,6% | -1,5 điểm (-4,1 đến +1,1) | 71 | 85 | 69,4% |
| 200 | 33,0% | -3,2 điểm (-5,8 đến -0,7) | 63 | 92 | 70,0% |

Điểm thưởng lúc train, cạnh điểm của S1 trên chính các câu đó lúc chọn câu:

| Bước | S1 | Lúc train | Câu có 4 bản viết cùng điểm | Entropy |
|---|---|---|---|---|
| 1 đến 50 | 0,45 | 0,52 | 33% | 0,124 |
| 51 đến 100 | 0,44 | 0,61 | 47% | 0,057 |
| 101 đến 150 | 0,44 | 0,63 | 56% | 0,054 |
| 151 đến 200 | 0,42 | 0,56 | 59% | 0,040 |

- **Thử gì:** chọn 1.000 câu vừa sức từ 1.683 câu train (515 câu luôn sai, 75 câu luôn đúng), rồi chạy GRPO từ S1 bước 509, 4 câu hỏi x 4 bản viết mỗi bước, learning rate 2e-5, định chạy 250 bước.
- **Ra sao:** không có lợi. Bản tốt nhất (bước 100) ngang S1, bản bước 200 kém S1 rõ. Val giảm hai lần liền nên dừng sớm. Lỗi "không có cột" giảm từ 274 xuống 247 câu ở bước 100, nhưng số câu chạy được mà sai kết quả tăng từ 32,2% lên 36,1%. Đọc 40 mẫu: không thấy lách luật, có vài câu được điểm nhờ trùng kết quả may mắn (hỏi sản phẩm trên 10 đánh giá, SQL không hề đếm đánh giá mà vẫn đúng).
- **Vì sao:** model giỏi lên trên database của tập train nhưng không mang sang database lạ. Ở `books`, câu bị lỗi tăng từ 53 lên 72, trong đó 8 câu gọi bảng `language` không tồn tại (S1: 0 câu); bảng này có trong `movie_3`, database chiếm 194/1.000 câu của tập chọn. Tập chọn chỉ có 12 database. Càng về sau model càng viết giống nhau nên nhiều câu không còn tín hiệu học. Đây là suy đoán từ số liệu, chưa có thí nghiệm để chứng minh.

**Quyết định đề xuất:** giữ S1 làm bản 0.5B chính, vẫn báo S2 (bước 100) trong bảng cuối. Đây là cấu hình GRPO đầu tiên, PLAN cho thử tối đa hai.

Bộ nhớ đo được: train giữ cao nhất 9,5 GB bộ nhớ cấp phát, chấm val 5,5 GB. Chốt an toàn dừng một lần ở bước chọn câu, chạy tiếp không mất gì. Báo cáo ở `reports/runs/grpo/`.
