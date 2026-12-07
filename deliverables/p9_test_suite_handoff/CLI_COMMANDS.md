# CLI Commands — chạy lại từng bộ test

Tất cả lệnh chạy từ thư mục gốc repo `C:\idp-invoice-extraction` trong PowerShell.
Môi trường chính là `.venv`; VLM dùng `.venv-vlm` (đã cấu hình tự động trong script).

---

## 0. Kiểm tra môi trường

```powershell
# GPU + PaddleOCR thật
.\.venv\Scripts\python.exe scripts\check_gpu_env.py

# Playwright + Chromium đã cài chưa
.\.venv\Scripts\python.exe -c "import playwright; print('playwright ok')"

# VLM venv có torch/transformers chưa
.\.venv-vlm\Scripts\python.exe -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

---

## 1. Backend tests (76 test)

```powershell
# Chạy toàn bộ, verbose, ghi log
.\.venv\Scripts\python.exe -m pytest -v | Tee-Object -FilePath deliverables\p9_test_suite_handoff\pytest_run_final.log

# Chạy nhanh
.\.venv\Scripts\python.exe -m pytest -q
```

Kết quả mong đợi: `76 passed`.

Phân bố (dùng để khoanh vùng khi có lỗi):
`test_adapters` 4, `test_api` 8, `test_benchmark` 4, `test_evaluation` 2,
`test_hybrid` 24, `test_kie_extractor` 17, `test_postprocessing` 13, `test_preprocessor` 4.

---

## 2. UI tests (30 test Playwright)

```powershell
.\.venv\Scripts\python.exe scripts\run_ui_tests.py
```

- Tự boot uvicorn trên cổng 8767 với DB tạm (`%TEMP%`), tự tắt khi xong.
- Ghi `ui_test_results.json`, `ui_test_run_final.log`, và ảnh vào `ui_screenshots/`.
- Exit code `0` khi cả 30 PASS.

Tuỳ chọn:
```powershell
$env:IDP_UI_TEST_PORT = "8899"           # đổi cổng nếu 8767 bận
.\.venv\Scripts\python.exe scripts\run_ui_tests.py --help
```

Kết quả mong đợi: `"passed": 30, "failed": 0`.

---

## 3. Live benchmark 3 chế độ (GPU thật)

```powershell
$env:IDP_USE_PADDLE   = "true"
$env:IDP_OCR_STRICT   = "true"
$env:IDP_VLM_PROVIDER = "local"
$env:IDP_VLM_WORKER_PYTHON = "C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"

.\.venv\Scripts\python.exe scripts\run_live_benchmark.py `
    --out evaluation\benchmarks\benchmark_p9_live.json
```

- Chạy đủ 11 hóa đơn held-out × 3 chiến lược (OCR+Spatial KIE, VLM-only, Hybrid) — khoảng 20–30 phút.
- Smoke nhanh trước: `--limit 1`. Chỉ một chiến lược: `--only ocr_kie vlm`.
- Ghi JSON đầy đủ (prediction theo từng trường, latency, VRAM, VLM trigger) vào `--out`.

Chuyển log JSON thành bảng đọc được:

```powershell
.\.venv\Scripts\python.exe scripts\format_benchmark_report.py `
    --in evaluation\benchmarks\benchmark_p9_live.json `
    --out deliverables\p9_test_suite_handoff\benchmark_run_final.log
```

---

## 4. Rebuild tập held-out (chỉ khi cần tái tạo dữ liệu)

```powershell
.\.venv\Scripts\python.exe scripts\build_heldout_dataset.py `
    --scratch <thư_mục_chứa_ảnh_VN_đã_tải> `
    --pool-ocr <thư_mục_OCR_json>
```

Manifest kết quả: `evaluation/heldout/manifest.json`. Dữ liệu này không nằm trong
đường phát triển KIE nên không gây evaluation leakage.

---

## 5. Chạy demo thủ công (release)

```powershell
# Môi trường thật (PaddleOCR GPU)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Môi trường demo offline (sidecar text, không cần GPU)
$env:IDP_USE_PADDLE="false"; $env:IDP_OCR_STRICT="false"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Mở trình duyệt: http://127.0.0.1:8000/ — xem `MANUAL_TEST_CHECKLIST.md` để test tay.
Tắt server sau khi xong: `Ctrl+C` (hoặc đóng cửa sổ terminal).
