# P9 Test Suite Handoff — Invoice IDP

Bộ bàn giao QA cho đồ án **Vietnamese Invoice IDP**. Thư mục này chứa toàn bộ
script test, dữ liệu ground-truth, log chạy thực tế và checklist test tay để
người nghiệm thu chạy lại và xác nhận độc lập.

> Trạng thái tóm tắt (cập nhật 2026-12-07):
> **30/30 UI browser tests PASS**, **76/76 backend tests PASS**,
> **live benchmark 3 chế độ** trên 11 hóa đơn thật (xem `P9_FINAL_EVALUATION_REPORT.md` ở thư mục gốc).
> Chi tiết số liệu benchmark nằm trong `benchmark_run_final.log`.

---

## 1. Nội dung thư mục

| Tệp / thư mục | Mô tả |
|---|---|
| `run_ui_tests.py` | 30 test case Playwright (headless Chromium). Tự boot uvicorn + DB tạm, tự tắt server. |
| `backend_tests/` | Bản sao 76 backend test (`pytest`) để chạy độc lập trong bundle. |
| `pytest_run_final.log` | Log `pytest -v` thực tế — **76 passed**. |
| `ui_test_run_final.log` | Log chạy UI thực tế — **passed: 30, failed: 0** (JSON). |
| `ui_test_results.json` | Kết quả máy đọc được của lần chạy UI cuối. |
| `ui_screenshots/` | Ảnh chụp các màn hình chính (workspace, extract, validation, history, reopen, responsive 560px). |
| `benchmark_run_final.log` | Log live benchmark 3 chế độ (OCR+Spatial KIE / VLM-only / Hybrid). |
| `heldout_manifest.json` | Manifest tập hóa đơn kiểm thử held-out + ground truth + provenance. |
| `heldout_receipts/` | Ảnh hóa đơn thật dùng cho held-out (SROIE + 1 phiếu nhập kho tiếng Việt). |
| `MANUAL_TEST_CHECKLIST.md` | Checklist test tay trên trình duyệt, kèm bảng PASS/FAIL cho Khang / Khoa. |
| `CLI_COMMANDS.md` | Danh sách câu lệnh chính xác để chạy lại từng bộ test. |

---

## 2. Yêu cầu môi trường

- Windows 11, Python 3.12.
- Venv chính `.venv` (FastAPI/uvicorn/pytest/PaddleOCR/Playwright + Chromium).
- VLM worker venv riêng `.venv-vlm` (torch 2.8 cu128 + transformers + bitsandbytes) — chỉ cần cho live VLM/Hybrid benchmark.
- GPU NVIDIA (đã kiểm chứng: RTX 5060 Ti 16 GB; PaddleOCR dùng GPU, Qwen2.5-VL 4-bit ~2.5 GB VRAM).

Kiểm tra nhanh môi trường:

```powershell
.\.venv\Scripts\python.exe scripts\check_gpu_env.py
.\.venv\Scripts\python.exe -c "import playwright; print('playwright ok')"
```

---

## 3. Chạy lại nhanh toàn bộ

```powershell
# Backend (76 test)
.\.venv\Scripts\python.exe -m pytest -v

# UI (30 test) — tự quản lý server
.\.venv\Scripts\python.exe scripts\run_ui_tests.py

# Live benchmark 3 chế độ (GPU thật, ~20–30 phút cho 11 hóa đơn)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
.\.venv\Scripts\python.exe scripts\run_live_benchmark.py --out evaluation\benchmarks\benchmark_p9_live.json
```

Chi tiết từng lệnh và tuỳ chọn: xem `CLI_COMMANDS.md`.

---

## 4. Nguyên tắc đo lường (đọc trước khi nghiệm thu)

- **UI test**: mỗi case nhận trang mới tinh + DB tạm riêng; mọi `wait` đều dựa trên tín hiệu thật
  (`POST /api/extract` trả về, `#invoice-form[aria-busy]` được gỡ) chứ không dựa vào nhãn tĩnh
  đã hiển thị sẵn. Đây là điểm sửa gốc của 7 test từng flaky.
- **Benchmark**: số liệu là **live inference thật** trên GPU (PaddleOCR PP-OCRv6 + Qwen2.5-VL 3B 4-bit).
  Không có replay/mock. Nếu một chiến lược lỗi, nó được ghi `failed` kèm exception, không được tính điểm.
- **Ground truth**: 10 hóa đơn SROIE dùng key in sẵn (`company/date/address/total`); 1 phiếu nhập kho
  tiếng Việt dùng annotation gốc (đã map field, ghi rõ trong manifest). CER/WER chỉ tính cho 10 dòng
  SROIE vì chỉ chúng có bản transcription từ box OCR in sẵn.
- **Leakage**: toàn bộ ảnh held-out nằm riêng trong `evaluation/heldout/`, không dùng để phát triển KIE.
  `sroie_000` trùng fixture regression `sroie_bookta`; nó được đánh dấu `group=clean` và báo cáo riêng.

---

## 5. Liên hệ

- Người bàn giao: Khang (Mac Minh Khang).
- Người nghiệm thu test tay: **Khang / Khoa** — điền trực tiếp vào `MANUAL_TEST_CHECKLIST.md`.
- Người nhận bộ test: **Nhi**.
