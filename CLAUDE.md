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
