# CLAUDE.md — Vietnamese Invoice IDP V2

Bối cảnh ngắn cho agent/người tiếp nhận. Trạng thái hiện tại: **P9 hoàn tất (07/12/2026)**.
Đọc thêm: [P9_FINAL_EVALUATION_REPORT.md](P9_FINAL_EVALUATION_REPORT.md) (số liệu chuẩn), [PROGRESS.md](PROGRESS.md) (lịch sử P1–P9), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Kiến trúc 2 venv / 2 process (điểm quan trọng nhất)

Trên Windows, **PaddlePaddle (cuDNN 9.9)** và **PyTorch (cuDNN 9.10)** không chung được một process vì DLL CUDA trùng tên (`cudnn64_9.dll`, `cublas64_12.dll`) → import bên sau gãy `WinError 127`. Do đó:

| Venv | Chứa | Vai trò |
|---|---|---|
| `.venv` | FastAPI, SQLAlchemy, OpenCV, **PaddleOCR 3.7.0** (PP-OCRv6 medium) + **PaddlePaddle-GPU 3.4.0** (CUDA 12.9), pytest, Playwright | API chính, OCR, KIE, validation, UI, test. **Không cài torch.** |
| `.venv-vlm` | torch 2.8.0+cu128 + transformers 4.57.6 + bitsandbytes 0.50.2 | Worker phụ chạy **Qwen2.5-VL-3B-Instruct** 4-bit, giao tiếp **JSON qua stdin/stdout**. Model giữ resident giữa các lần gọi. |

`IDP_VLM_WORKER_PYTHON` trỏ tới python của `.venv-vlm`. API process **không bao giờ** import torch. Pipeline: Preprocess → PaddleOCR GPU → Spatial KIE → Validation → Quality gate → [VLM local nếu cần] → KIE-first Reconciliation → Human review.

## Lệnh chạy

```powershell
# Python chính (dùng .venv, KHÔNG activate nhầm .venv-vlm)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000   # UI + API ở http://127.0.0.1:8000/
.\.venv\Scripts\python.exe -m streamlit run dashboard.py                                   # dashboard benchmark (Streamlit)

# Test
.\.venv\Scripts\python.exe -m pytest -v                       # backend: 76 passed (~4s)
.\.venv\Scripts\python.exe scripts\run_ui_tests.py            # UI Playwright: 30/30, tự boot/tắt server (cổng 8767, DB tạm)

# Live benchmark 3 chế độ trên GPU thật (~20–30 phút cho 11 hóa đơn)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"
.\.venv\Scripts\python.exe scripts\run_live_benchmark.py --out evaluation\benchmarks\benchmark_p9_live.json
.\.venv\Scripts\python.exe scripts\format_benchmark_report.py --in evaluation\benchmarks\benchmark_p9_live.json --out deliverables\p9_test_suite_handoff\benchmark_run_final.log
```

Demo offline không cần GPU: đặt `IDP_USE_PADDLE=false`, `IDP_OCR_STRICT=false`, tạo file `.txt` sidecar cùng tên ảnh.

## Trạng thái P9 (07/12/2026)

- Backend `pytest`: **76/76 passed**. UI Playwright: **30/30 passed** (đã sửa 7 flaky).
- Live benchmark (11 held-out, 6 nhóm, GPU thật, không replay/mock):
  - OCR+Spatial KIE: field-acc **64.4%**, exact **9.1%**, CER **0.142**, WER **0.163**, **879 ms**.
  - VLM-only (n=9 JSON hợp lệ): field-acc **80.6%**, exact **44.4%**, **51,966 ms**, VRAM **2,805 MB**.
  - Hybrid: field-acc **71.1%**, exact **18.2%**, total-cost **90.9%**, **50,428 ms**, VLM trigger **81.8%**.
- `deliverables/p9_test_suite_handoff/` là bộ bàn giao QA đầy đủ (log, JSON, screenshot, checklist).

## Quy ước & lưu ý kỹ thuật

- **Không đổi luồng nghiệp vụ để "làm đẹp" số liệu.** Benchmark ghi `failed` trung thực; VLM JSON hỏng → degrade về KIE, không bịa.
- **KIE-first reconciliation:** KIE mạnh (`kie_conf ≥ 0.75`) không bị VLM đè. Ngoại lệ P9 có bằng chứng: nếu khối tiền KIE tự mâu thuẫn (`|subtotal+tax−discount+rounding−total| > 1%`) thì cho VLM lấn riêng `total_cost`, conflict để `unresolved` → `NEEDS_REVIEW`.
- **Validation có 19 mã lỗi** ổn định trong `postprocessor.validate_invoice`; severity `info/warning/error/critical`. Review không cho `VERIFIED` khi còn `critical` trừ khi override + reason.
- **16 API endpoint** (15 dưới `/api` + `GET /health`). Xem [docs/API.md](docs/API.md).
- Mọi biến cấu hình dùng prefix `IDP_` (xem `.env.example` và `backend/app/config.py`).
- Baseline `158/176 (89.8%)` là KIE-level P3 trên 11 fixture; benchmark replay P7 (82.86%/89.09%) là **replay token dump**, không phải live — đừng trộn với số liệu live P9.
- Chỉ sửa code/docs khi có yêu cầu; `.venv`/`.venv-vlm` được ignore, không commit. Artifact `evaluation/benchmarks/*.json` được sinh lại.
