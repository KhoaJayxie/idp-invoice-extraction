# MANUAL TEST CHECKLIST — Nghiệm thu tay trên trình duyệt

Dành cho **Khang / Khoa** chạy trước khi gửi bộ test cho Nhi.
Điền cột `Kết quả` (`PASS` / `FAIL`), ghi `Người test`, và mô tả ngắn vào `Ghi chú` (số liệu, ảnh chụp, thông báo lỗi).

---

## 0. Chuẩn bị (làm 1 lần)

```powershell
cd C:\idp-invoice-extraction

# Chọn 1 trong 2 chế độ:

# (A) DEMO OFFLINE — không cần GPU, dùng văn bản sidecar gõ tay (khuyến nghị cho test tay nhanh)
$env:IDP_USE_PADDLE="false"; $env:IDP_OCR_STRICT="false"; $env:IDP_VLM_PROVIDER="mock"

# (B) REAL GPU — PaddleOCR GPU thật + Qwen2.5-VL local
$env:IDP_USE_PADDLE="true";  $env:IDP_OCR_STRICT="true";  $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"

.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000/ — chờ chip `API sẵn sàng` chuyển xanh.
Ảnh mẫu: `data/uploads/7e1b36af656041d7a50e1143e54c29b4_1131w-I0bkvSytJQE.webp`.
Văn bản sidecar mẫu (dán vào mục "Văn bản OCR demo"):

```
CỬA HÀNG P9 TEST
Địa chỉ: 1 Lê Lợi, Đà Nẵng
Số hóa đơn: P9-UI-001
Ngày: 22/10/2026 14:30
Cà phê 2 30.000 60.000
Bánh mì 1 25.000 25.000
Thuế VAT: 8.500
Tổng cộng: 93.500
```

Kết thúc: `Ctrl+C` ở cửa sổ uvicorn. Xác nhận không còn tiến trình: `netstat -ano | findstr :8000` (phải rỗng).

> Quy ước: mỗi lần làm lại một case nên nhấn **Làm mới biểu mẫu** rồi tải lại ảnh, để trạng thái sạch.

---

## Bảng test tay

| Mã | Tình huống | Các bước | Kết quả mong đợi | Kết quả (PASS/FAIL) | Người test | Ghi chú |
|---|---|---|---|---|---|---|
| M-01 | Mở workspace | Mở `/` | Tiêu đề "Kiểm duyệt hóa đơn", chip "API sẵn sàng", dashboard + panel review hiển thị, không lỗi console | | Khang | |
| M-02 | Upload ảnh hợp lệ | Nhấn "Chọn ảnh" → chọn WEBP mẫu | Ảnh hiện trong khung, toast "Đã chọn …", **ô "Kéo ảnh hóa đơn vào đây" phải biến mất** (đây là bug UI-02 đã sửa) | | Khang | |
| M-03 | Từ chối file sai loại | Chọn file `.pdf` bất kỳ | Toast đỏ "Vui lòng chọn file ảnh JPG, PNG…", không gửi API | | Khoa | |
| M-04 | Preview preprocessing | Chọn ảnh → "Xem xử lý ảnh" | 3 chip metric (kích thước/biên/độ nét…), đổi được Ảnh gốc / Tăng cường / Nhị phân | | Khoa | |
| M-05 | Extract (sidecar) | Dán văn bản mẫu → "Rút trích dữ liệu" | Form điền: Đơn vị bán = `CỬA HÀNG P9 TEST`, Tổng = `93500`, 2 dòng hàng, trạng thái "! Cần kiểm tra" | | Khang | |
| M-06 | Bbox & tooltip | Rê chuột lên vùng ảnh | Tooltip hiện text + confidence, vùng được highlight, bbox không lệch khỏi chữ | | Khoa | |
| M-07 | Zoom / pan | Lăn chuột, nút +/−, kéo ảnh | % zoom đổi, ảnh phóng quanh con trỏ, "Đặt lại" về 100% | | Khoa | |
| M-08 | Field highlighting 2 chiều | Click thẻ trường "Đơn vị bán" ở panel "Độ tin cậy theo trường"; click 1 token OCR | Trường tương ứng được viền xanh; bbox + token được highlight khớp nhau | | Khang | |
| M-09 | Sửa / thêm / xóa dòng hàng | Sửa tên dòng 1; bấm "+ Thêm dòng"; bấm "×" dòng cuối | Bảng cập nhật đúng; math-check đổi theo (lệch/khớp) ngay lập tức | | Khoa | |
| M-10 | Math-check | Đổi "Tổng thanh toán" thành `1` | Dòng math-check báo "lệch …", tô màu cảnh báo | | Khoa | |
| M-11 | Validation panel | Để tổng sai → xem panel lỗi | Hiện issue `WARNING · …` (ví dụ seller/độ tin cậy thấp) | | Khang | |
| M-12 | Lưu chỉnh sửa | Sửa "Đơn vị bán" → "Lưu chỉnh sửa" | Toast "Đã lưu hóa đơn #N", lịch sử hiệu chỉnh có bản ghi mới | | Khang | |
| M-13 | Chặn xác minh khi tổng sai | Đặt tổng sai (còn critical) → "Xác minh" | Toast lỗi validation, KHÔNG chuyển VERIFIED (trừ khi bật override + nhập lý do) | | Khoa | |
| M-14 | Override xác minh | Bật "Cho phép xác minh…" + nhập lý do → "Xác minh" | Chuyển "✓ Đã xác minh", lý do được lưu vào audit | | Khoa | |
| M-15 | Từ chối | Nhấn "Từ chối" → nhập lý do ở hộp thoại | Trạng thái "× Đã từ chối", lịch sử có note lý do | | Khang | |
| M-16 | Lịch sử & mở lại | Mở "Lịch sử hiệu chỉnh & hóa đơn đã lưu" → click một dòng | Ảnh/form/trạng thái tải lại đúng; sửa seller vẫn còn sau khi mở lại | | Khoa | |
| M-17 | Trùng hóa đơn | Lưu lại cùng hóa đơn lần nữa | Báo trùng (409) rõ ràng; chỉ lưu được khi bật duplicate override + nhập lý do | | Khang | |
| M-18 | Dashboard lọc | Đổi "Khoảng thời gian" 7 ngày / Toàn bộ → "Làm mới" | KPI và biểu đồ cập nhật, không lỗi | | Khoa | |
| M-19 | Xuất CSV / Excel | Bấm "Xuất CSV", "Xuất Excel" | Tải file `.csv` / `.xlsx` mở được, có dữ liệu hóa đơn | | Khoa | |
| M-20 | Theme sáng/tối | Bấm nút ◐ | Đổi sáng/tối mượt, độ tương phản đọc được, relabel đúng | | Khang | |
| M-21 | Bàn phím / accessibility | Tab qua các control, Enter/Space kích hoạt | Focus hiển thị rõ, aria-label có nghĩa, thao tác được bằng bàn phím | | Khoa | |
| M-22 | Responsive | Thu cửa sổ về ~820px và ~560px | Grid xếp dọc, toolbar wrap, KHÔNG cuộn ngang trang | | Khang | |
| *(B) M-23* | Real GPU OCR | Ở chế độ (B), chọn ảnh thật → "Rút trích" (không dán sidecar) | Chip "OCR: PaddleOCR · GPU…", boxes thật, timings OCR hiện; KHÔNG dùng sidecar | | Khang | |
| *(B) M-24* | Hybrid fallback | Chế độ (B), Pipeline = "Hybrid · VLM dự phòng", ảnh thiếu seller | Provenance hiện "VLM dự phòng: ĐÃ CHẠY — …", trường VLM điền vào có nguồn `VLM` | | Khoa | |

---

## Tình huống biên cần thử thêm

| Mã | Tình huống | Kỳ vọng |
|---|---|---|
| E-01 | Ảnh > 12 MB | Toast "Ảnh vượt giới hạn 12 MB", không upload |
| E-02 | Ảnh mờ mạnh / nghiêng | Vẫn extract; warning chất lượng; người dùng phải kiểm tra/sửa tay |
| E-03 | Sidecar trống | Vẫn cho bấm extract; kết quả rỗng + cảnh báo, không crash |
| E-04 | Bấm extract hai lần liên tiếp | Nút bị disable trong lúc chạy, không tạo 2 invoice trùng |
| E-05 | Mở lịch sử khi DB rỗng | Hiện "Chưa có hóa đơn đã lưu.", không lỗi |
| E-06 | Xóa nội dung bắt buộc rồi lưu | Validation chặn đúng, thông báo tiếng Việt rõ ràng |
| E-07 | Tải lại trang giữa chừng | Trang mở sạch, không kẹt trạng thái spinner |

---

## Tổng hợp kết quả nghiệm thu

| Hạng mục | Kết quả | Người xác nhận | Ngày |
|---|---|---|---|
| Test tự động backend (74) | ☐ PASS ☐ FAIL | | |
| Test tự động UI (30) | ☐ PASS ☐ FAIL | | |
| Test tay M-01 … M-22 | ☐ PASS ☐ FAIL | | |
| Test tay GPU (B) M-23/M-24 | ☐ PASS ☐ FAIL ☐ N/A | | |
| Biên E-01 … E-07 | ☐ PASS ☐ FAIL | | |
| Benchmark live 3 chế độ | ☐ Đã xem ☐ Chấp nhận | | |

**Ký xác nhận:** Khang: ____________  Khoa: ____________  Chuyển Nhi: ____________
