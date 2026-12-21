# Demo guide

> Trạng thái P9 (07/12/2026): backend **76/76**, UI browser **30/30**, live benchmark 3 chế độ trên 11 hóa đơn held-out. Báo cáo: [P9_FINAL_EVALUATION_REPORT.md](../P9_FINAL_EVALUATION_REPORT.md); checklist nghiệm thu tay: [MANUAL_TEST_CHECKLIST.md](../deliverables/p9_test_suite_handoff/MANUAL_TEST_CHECKLIST.md).

## Chuẩn bị

1. Mở PowerShell tại thư mục repository.
2. Kích hoạt `.venv` và kiểm tra `python scripts\check_gpu_env.py`.
3. Nếu demo nhanh không cần model, dùng `IDP_USE_PADDLE=false` và tạo sidecar text cạnh một ảnh.
4. Khởi động API:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

5. Mở `http://127.0.0.1:8000/`.

## Kịch bản trình bày 5–7 phút

### A. Health và engine

- Cho người xem `/docs` hoặc chip trạng thái trên UI.
- Giải thích `PaddleOCR · GPU (CUDA)` chỉ xuất hiện khi GPU stack đã sẵn sàng.
- Nếu chưa cài Paddle, chip phải nói rõ `chưa sẵn sàng`; không trình bày sidecar như OCR thật.

### B. Upload và preprocessing

- Chọn ảnh thật trong `data/uploads/`.
- Nhấn `Xem xử lý ảnh`.
- Chuyển `Ảnh gốc`, `Tăng cường`, `Nhị phân`.
- Mở tùy chọn preprocessing để bật/tắt perspective, deskew, CLAHE và binarize.
- Kiểm tra metrics kích thước, deskew, blur, contrast và cảnh báo chất lượng.

### C. Extract và provenance

- Nhấn `Rút trích dữ liệu`.
- Kiểm tra form header, line items, subtotal/tax/total và status.
- Chọn một token OCR hoặc một field detail; field form và vùng bbox tương ứng phải highlight.
- Dùng wheel/+ để zoom, kéo ảnh khi zoom, rồi `Đặt lại`. Bbox phải nằm trên chữ, không lệch khi resize.
- Với Hybrid, chỉ ra fallback reason, nguồn `KIE/VLM/KIE+VLM`, evidence và conflict.

### D. Human review

- Sửa seller hoặc một dòng hàng.
- Nhấn `Lưu chỉnh sửa`; mở `Lịch sử hiệu chỉnh & hóa đơn đã lưu` để xem correction history.
- Nếu còn critical validation error, nhấn `Xác minh` để thấy API chặn.
- Bật override, nhập lý do, rồi xác minh; hoặc thử `Từ chối` với note.
- Mở lại invoice sau refresh để chứng minh dữ liệu và audit history được lưu.

### E. Duplicate và export

- Upload/tạo lại cùng invoice để thấy duplicate candidate/HTTP 409.
- Chỉ bật duplicate override sau khi nhập reason.
- Nhấn `Xuất CSV` và `Xuất Excel`; mở file để kiểm tra header, validation issues và items.

## Demo offline sidecar

Tạo `demo.jpg` và `demo.txt` cạnh nhau:

```text
CỬA HÀNG MINH AN
Địa chỉ: 123 Nguyễn Huệ, Quận 1, TP.HCM
Số hóa đơn: HD-2026-001
Ngày: 22/10/2026 14:30
Cà phê sữa 2 30.000 60.000
Bánh mì 1 25.000 25.000
Thuế VAT: 8.500
Tổng cộng: 93.500
```

Chạy với `IDP_USE_PADDLE=false`. Sidecar có confidence 0.55 nên trạng thái `NEEDS_REVIEW` là có chủ đích. Không dùng kết quả sidecar để báo cáo accuracy OCR GPU.

## Checklist trước presentation

- [ ] `/health` trả 200.
- [ ] `/api/ocr/status` trả JSON, kể cả khi Paddle chưa cài.
- [ ] Có ít nhất một ảnh gốc và sidecar để demo fallback offline.
- [ ] Có một invoice đã lưu để dashboard KPI không rỗng.
- [ ] Đã kiểm tra export CSV/XLSX.
- [ ] Đã chuẩn bị câu trả lời cho hạn chế: chưa có auth, benchmark live **chỉ 11 mẫu** (chỉ báo, chưa đủ kết luận thống kê), Float DB, bbox VLM chưa có tọa độ, VLM thỉnh thoảng trả JSON hỏng.
- [ ] Không gọi benchmark token replay là OCR inference ảnh mới.
- [ ] Khi trình bày live benchmark P9: nêu rõ VLM-only thắng field-acc (80.6%) nhưng chậm ~59×; Hybrid sau tinh chỉnh đạt 71.1% field-acc / 90.9% total-cost, chưa vượt VLM-only tổng thể.
