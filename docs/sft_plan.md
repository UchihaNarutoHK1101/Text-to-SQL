# Cách SFT ở Phase 4

Đã được duyệt ngày 2026-12-23: train 0.5B rồi 1.5B, LoRA r=64 theo LitE-SQL.

Mục tiêu: dạy Qwen2.5-Coder đọc schema và câu hỏi rồi viết đúng một câu SQL. Mốc để so là M0 = 33,1% trên 918 câu val.

## 1. Các paper làm thế nào

| Paper | Model | Cách SFT | Kết quả liên quan |
|---|---|---|---|
| [LitE-SQL](https://arxiv.org/abs/2510.09014) | Qwen2.5-Coder 1.5B, 3B, 7B | LoRA r=64, alpha=128, dropout 0,05; LR 1e-4 (1.5B); cosine, warmup 5%; lô 16; 2.000 bước. Đầu ra chỉ có SQL | 1.5B: 51,4% BIRD dev sau SFT và một bước DPO, chưa tính tự sửa lỗi. Với bản 7B, SFT tăng từ 43,2% lên 58,2% |
| [Think2SQL](https://arxiv.org/abs/2504.15077) | Qwen2.5-Coder 3B, 7B (phần SFT) | 5 epoch, LR 4e-5, lô 128, 1.142 mẫu có lời suy luận do DeepSeek-R1 viết | SFT **không** suy luận: 3B 38,2% lên 42,7%, nhưng 7B **giảm** 47,6% xuống 44,3%. Có suy luận: 46,0% và 49,4% |
| [SLM-SQL](https://arxiv.org/abs/2507.22478) | Có Qwen2.5-Coder 0.5B, 1.5B | 2 epoch, LR 2e-5, lô 1.024, 916 nghìn mẫu tổng hợp có suy luận | 1.5B: bỏ SFT thì từ 67,1% còn 58,2%. Các số này có lấy nhiều mẫu rồi bỏ phiếu |
| [OmniSQL](https://arxiv.org/abs/2503.02240) | Qwen2.5-Coder 7B đến 32B | 2 epoch, warmup 5%, cosine, 2,5 triệu mẫu; bản 32B dùng LoRA r=256, LR 2e-4 | Càng nhiều dữ liệu càng tốt. Bản 7B train toàn bộ trọng số tốt hơn LoRA ở đa số phép đo |
| [CodeS](https://arxiv.org/abs/2402.16347) | StarCoder 1B đến 15B | 4 epoch, LR 5e-6, lô 128, cosine, warmup 5% | Prompt có kiểu, chú thích, giá trị mẫu, khóa; lọc bớt bảng thừa |
| [LIMIT](https://arxiv.org/abs/2609.24186) | Qwen3-8B | 15 epoch, LR 1e-5, 796 mẫu chọn lọc cho BIRD | Ít mẫu nhưng sạch có thể gần bằng 24 nghìn mẫu |
| [DB-GPT-Hub](https://arxiv.org/abs/2406.11434) | Nhiều model | So LoRA với QLoRA | Độ chính xác gần nhau; QLoRA ít VRAM hơn nhưng lâu hơn |
| [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) | Không riêng SQL | Gắn LoRA vào mọi lớp linear, gồm MLP | LR tốt nhất của LoRA gấp khoảng 10 lần train toàn bộ; lô quá lớn làm LoRA kém đi |

Điểm giữa các paper không so ngang được: khác prompt, dữ liệu, cách sinh và có hay không bước tự sửa. Paper gần dự án nhất là LitE-SQL vì cùng model 1.5B, cùng LoRA, đầu ra chỉ có SQL.

## 2. Thiết kế

**Một mẫu train**
- Đầu vào: prompt v2, schema có mô tả và không có giá trị mẫu, `evidence`, câu hỏi. Tạo bằng đúng `prompting.py` dùng lúc chấm.
- Đầu ra: một khối ```` ```sql ```` rồi token kết thúc. Không có lời giải thích.
- Loss chỉ tính trên phần đầu ra. trl 1.20.0 tự làm việc này khi dữ liệu có cột `prompt` và `completion`; vẫn in một mẫu ra kiểm tra.
- 8.131 mẫu từ 62 database. Đo trên 1.200 mẫu (không tính `works_cycles`): trung bình 1.173 token, dài nhất 2.534, không mẫu nào vượt 3.072. Phần SQL trung bình chỉ 58 token.

**Tham số**

| Tham số | Giá trị | Lý do |
|---|---|---|
| LoRA | r=64, alpha=128, dropout 0,05, mọi lớp linear | Trùng LitE-SQL cho 1.5B. PLAN ghi r=16, alpha=32; tỉ lệ alpha/r vẫn là 2 |
| Learning rate | 1e-4, cosine, warmup 5% | Trùng LitE-SQL cho 1.5B. 0.5B dùng chung |
| Lô | 1 x tích lũy 16 | Trùng lô 16 của LitE-SQL, vừa 8 GB |
| Epoch | Tối đa 3, khoảng 1.525 bước | PLAN ghi 2. LitE-SQL chạy 2.000 bước. Giữ bản tốt nhất nên train dư không làm hỏng kết quả |
| Bản gốc khi train | bf16 nếu đủ VRAM, không thì nf4 như PLAN | Mọi model được chấm bằng bf16, nên train cùng kiểu số thì không bị lệch. Đo cả hai trong 20 bước thử |
| Khác | AdamW, cắt gradient 1,0, gradient checkpointing, seed 42 | Giá trị thông dụng |

**Chọn checkpoint:** chấm mỗi nửa epoch trên đủ 918 câu val, lấy bản có EX cao nhất, không chọn theo loss. PLAN ghi 200 câu, nhưng sai số khi đó khoảng 6 đến 7 điểm, quá lớn để chọn. Vì chọn trên val nên điểm val của bản được chọn hơi lạc quan; con số cuối cùng là trên test ở Phase 7.

## 3. Thứ tự chạy

Kiểm tra trước: in mẫu đã che prompt, token kết thúc, học thuộc 20 mẫu, VRAM và thời gian mỗi bước, ngắt rồi chạy tiếp, chạy cả chuỗi ở cỡ rất nhỏ. Sau đó `text2sql train night` chạy lần lượt:

1. Đo S0 (0.5B gốc) trên val.
2. Train 0.5B trên cùng 2.000 câu với hai cách in schema: có mô tả; có mô tả và giá trị mẫu. Chỉ đổi sang cách sau khi nó hơn rõ ràng theo bootstrap từng cặp.
3. Train 0.5B trên toàn bộ dữ liệu thành S1, so với S0.
4. Train 1.5B trên toàn bộ dữ liệu thành M1, so với M0 ở cùng cách in schema và prompt.

Lần train 1.5B với 1.000 mẫu ở PLAN chưa nằm trong chuỗi này.

Mỗi đoạn train và mỗi lần chấm là một tiến trình riêng. Chạy lại lệnh thì đi tiếp từ chỗ dở.

**Chốt an toàn** (`configs/safety.yaml`): PyTorch không được dùng quá 7 GB VRAM. Trước mỗi tiến trình phải đủ RAM, VRAM và ổ đĩa, thiếu thì chờ. Khi đang chạy mà máy thiếu bộ nhớ thì lưu rồi dừng.

## 4. Rủi ro và cách xử lý

- **SFT chỉ với SQL có thể giúp ít.** Think2SQL thấy bản 3B tăng 4,5 điểm còn bản 7B giảm. Nếu M1 không hơn M0 rõ ràng sau hai cấu hình khác nhau thì dừng và phân tích. Hướng tiếp theo là thêm lời suy luận vào dữ liệu train như Think2SQL; việc này cần model lớn viết hộ, tốn chi phí và nằm ngoài PLAN hiện tại.
- **Nhãn sai trong BIRD.** Không dùng val hay test để lọc. So bản 2.000 câu với bản toàn bộ ở 0.5B cho biết thêm dữ liệu có còn giúp không.
- **`works_cycles`** (464 mẫu, 5,7% tập train) dùng dạng một dòng mỗi bảng, nên khác định dạng các database còn lại.

## 5. Chỗ khác PLAN

- PLAN mục 2 ghi Think2SQL là "SFT rồi GRPO". Bản paper hiện tại ghi các model Think2SQL, gồm 0.5B (25,4%) và 1.5B (44,2%), chỉ train bằng học tăng cường. Vì vậy 44,2% không phải mốc cho SFT.
- LoRA r=16 thành r=64; epoch 2 thành tối đa 3; val 200 câu thành 918 câu; nf4 thành bf16 nếu đủ VRAM; schema bỏ giá trị mẫu.
