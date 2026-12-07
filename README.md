# Vietnamese Invoice IDP

Hệ thống demo **Intelligent Document Processing (IDP)** rút trích dữ liệu hóa đơn tiếng Việt từ ảnh. Có hai chế độ: demo offline nhanh (preprocessing + KIE + validation không cần model) và **real mode với PaddleOCR chạy GPU NVIDIA** cho nhận diện thật.

## Điểm nổi bật

- **Image preprocessing đầy đủ**: đọc EXIF và xoay đúng chiều, chuẩn hóa màu/alpha, giới hạn kích thước, phát hiện tờ giấy bằng contour tứ giác, perspective warp, deskew, khử bóng/ánh sáng không đều, denoise, CLAHE, unsharp mask, adaptive/Otsu threshold và đo chất lượng ảnh.
- **OCR thật trên GPU**: PaddleOCR 3.7 + PaddlePaddle 3.4 (CUDA 12.9) cho tiếng Việt lẫn tiếng Anh, bật/tắt linh hoạt bằng `.env`. Tự chọn GPU/CPU, giới hạn VRAM (batch size, memory fraction), tự fallback CPU khi GPU lỗi, và tắt hoàn toàn sidecar/mock ở real mode.
- **Hybrid OCR + VLM cục bộ (P4)**: quality gate sau KIE — chỉ gọi Qwen2.5-VL-3B (4-bit, chạy GPU máy này, không cần API key) khi thiếu trường quan trọng, confidence thấp hoặc validation lỗi; đối soát KIE-first giữ nguyên giá trị tin cậy, điền trường thiếu bằng VLM có bằng chứng, xung đột chưa rõ → `NEEDS_REVIEW`; UI hiển thị nguồn từng trường (KIE/VLM), lý do fallback và xung đột.
- **Strategy Pattern**: chuyển giữa pipeline 2-stage OCR + KIE, Hybrid và VLM structured JSON bằng biến môi trường hoặc query `mode`.
- **Human-in-the-loop**: giao diện split-screen có canvas bounding boxes, preview các bước xử lý, chỉnh sửa header/line items và lưu lại hóa đơn.
- **Validation**: chuẩn hóa số tiền/ngày giờ tiếng Việt (cả dạng "Ngày 16 tháng 6 năm 2025"), kiểm tra `Sum(items) + tax - discount = total`, cảnh báo confidence thấp và trạng thái `NEEDS_REVIEW`.
- **Backend**: FastAPI, SQLAlchemy, SQLite mặc định; có thể chuyển sang MySQL/PostgreSQL bằng `IDP_DATABASE_URL`.
- **Evaluation**: CER, WER, Entity Precision/Recall/F1 trên JSONL, kèm script chạy pipeline thật trên ảnh và so với ground truth.

> Chế độ sidecar text/mock chỉ phục vụ demo offline. Khi báo cáo đồ án, hãy dùng model và tập test có ground truth để đo accuracy thực tế — xem mục Đánh giá bên dưới.

## Cấu trúc

```text
idp-invoice-extraction/
├── backend/app/
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models/
│   ├── schemas/
│   ├── api/routes.py
│   └── idp_engine/
├── backend/tests/
├── evaluation/evaluate_metrics.py
├── evaluation/benchmark_manifest.json
├── evaluation/benchmark_runner.py
├── evaluation/heldout/            # tập held-out P9 (11 hóa đơn thật) + manifest
├── scripts/                       # check_gpu_env, benchmark_ocr, run_live_benchmark, run_ui_tests, ...
├── deliverables/p9_test_suite_handoff/  # bộ bàn giao QA P9 (test, log, screenshot, checklist)
├── dashboard.py                  # Streamlit dashboard P7
├── P9_FINAL_EVALUATION_REPORT.md # báo cáo đánh giá cuối P9
├── CLAUDE.md                     # tóm tắt ngữ cảnh cho agent/người tiếp nhận
├── docs/                         # Kiến trúc, API, setup, demo và test plan
├── frontend/{index.html,app.js,styles.css}
├── notebooks/train_finetune_guide.ipynb
├── data/uploads/       # ảnh upload, tạo tự động
├── data/processed/     # ảnh sau preprocessing, tạo tự động
├── requirements.txt
├── requirements-dashboard.txt    # dependency tùy chọn cho dashboard
└── RUN_DEMO.md
```

## Chạy nhanh trên Windows

```powershell
cd C:\idp-invoice-extraction
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Mở <http://127.0.0.1:8000/>. API docs ở <http://127.0.0.1:8000/docs>.

Nếu chạy từ thư mục `backend`, dùng `python -m uvicorn app.main:app --reload`; README này ưu tiên chạy từ root để các đường dẫn mặc định nhất quán.

### Bật OCR GPU (PaddleOCR + CUDA)

```powershell
python scripts\check_gpu_env.py              # xác minh Python/Paddle/CUDA/NVIDIA driver
pip uninstall -y opencv-python-headless      # paddleocr cần opencv-contrib-python
pip install -r requirements-gpu.txt          # paddlepaddle-gpu 3.4.0 (cu129) + paddleocr 3.7.0
copy .env.example .env                       # rồi đặt IDP_USE_PADDLE=true trong .env
```

### Bật Hybrid VLM cục bộ (tùy chọn, P4 — venv riêng)

```powershell
py -3.12 -m venv C:\idp-invoice-extraction\.venv-vlm   # venv riêng: paddle và torch không chung process được
C:\idp-invoice-extraction\.venv-vlm\Scripts\Activate.ps1
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # Blackwell sm_120
pip install -r requirements-vlm.txt          # transformers + accelerate + bitsandbytes (4-bit)
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct   # ~7 GB, chạy 1 lần, cache dùng chung
# trong .env: IDP_VLM_PROVIDER=local + IDP_VLM_WORKER_PYTHON=<đường dẫn python của .venv-vlm>
```

Chi tiết cấu hình, VRAM và benchmark xem [RUN_DEMO.md](RUN_DEMO.md).

## Demo không cần OCR model

Tạo một ảnh bất kỳ tên `invoice.jpg` và file `invoice.txt` cạnh nó:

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

Upload ảnh trong UI. Khi PaddleOCR chưa cài hoặc không load được model, detector sẽ đọc sidecar `.txt`, nhưng vẫn chạy toàn bộ KIE, chuẩn hóa và validation.

## OCR/VLM tùy chọn

- OCR thật: cài theo mục "Bật OCR GPU" ở trên rồi đặt `IDP_USE_PADDLE=true`. Bỏ cài hoặc đặt `false` sẽ về chế độ sidecar demo. Khi PaddleOCR bật, sidecar/mock bị tắt (`IDP_OCR_STRICT=true` là mặc định): engine lỗi sẽ trả lỗi rõ ràng thay vì bịa kết quả.
- VietOCR: cài thêm `vietocr` và `torch` (GPU: build cu128), bật `IDP_USE_VIETOCR=true`; dùng PaddleOCR để detect và VietOCR để nhận diện crop.
- VLM: đặt `IDP_PIPELINE_MODE=vlm`, `IDP_VLM_PROVIDER=openai` hoặc `gemini`, cùng API key. Adapter yêu cầu structured JSON theo schema trong `backend/app/schemas/invoice.py`. Provider `local` (Qwen2.5-VL, cài theo mục Hybrid) cũng dùng được cho chế độ này.
- Hybrid: đặt `IDP_PIPELINE_MODE=hybrid` (hoặc chọn trong UI) — OCR+KIE vẫn chạy trước, VLM cục bộ chỉ làm fallback theo quality gate; xem RUN_DEMO.md mục Hybrid.

Các dependency model nặng không nằm trong requirements mặc định để demo cài đặt nhanh và ổn định trên Windows.

## API chính

| Method | Endpoint | Mục đích |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/ocr/status` | Trạng thái engine OCR (backend, thiết bị GPU/CPU) + sẵn sàng của VLM fallback |
| `POST` | `/api/preprocess/preview` | Xem các ảnh trung gian preprocessing |
| `POST` | `/api/extract` | Upload và rút trích hóa đơn (`mode=heuristic/ocr_kie/hybrid/vlm`) |
| `GET/POST` | `/api/invoices` | Liệt kê/tạo hóa đơn |
| `GET/PUT/DELETE` | `/api/invoices/{id}` | Xem/sửa/xóa hóa đơn |
| `GET` | `/api/stats` | KPI và thống kê chi tiêu |
| `GET` | `/api/export?format=csv` | Xuất CSV hoặc XLSX |

## Scripts

| Script | Mục đích |
|---|---|
| `scripts/check_gpu_env.py` | Kiểm tra chuỗi Python → Paddle/CUDA/NVIDIA trước khi cài |
| `scripts/benchmark_ocr.py` | Đo thời gian OCR trên ảnh thật, xuất JSON vào `evaluation/benchmarks/` |
| `scripts/evaluate_pipeline.py` | Chạy pipeline thật trên ground truth, tính CER/WER/Entity F1 |
| `scripts/benchmark_evaluation.py` | Chạy benchmark P7 theo split, strategy, repeats; ghi provenance rõ ràng |
| `evaluation/benchmark_runner.py` | Replay token OCR thật đã capture, tính field/entity/line-item metrics |
| `dashboard.py` | Dashboard Streamlit lọc strategy/category/fixture, xem metrics và provenance |

## P7 — Benchmark và dashboard

Manifest P7 chia 11 fixture thành `dev` (4) và `test` holdout (7). Runner mặc định replay **OCR token dumps thật đã capture**, không gọi lại OCR và không được trình bày như một lần inference ảnh mới. VLM/Hybrid chỉ được báo `unavailable` nếu manifest không có ảnh gốc hoặc backend live chưa sẵn sàng; không thay thế bằng số liệu giả.

```powershell
# Cài dependency dashboard tùy chọn
pip install -r requirements-dashboard.txt

# Chạy benchmark holdout (mặc định: OCR+KIE, VLM, Hybrid)
python scripts\benchmark_evaluation.py --split test --repeats 3

# Chạy cả dev + holdout để xem tổng quan, vẫn giữ split trong JSON
python scripts\benchmark_evaluation.py --split all --repeats 3 --out evaluation\benchmarks\benchmark_all.json

# Mở dashboard (chạy từ thư mục root)
streamlit run dashboard.py
```

Dashboard đọc các file `evaluation/benchmarks/benchmark_*.json` (artifact sinh lại, không commit), hiển thị KPI, so sánh strategy, category/field/fixture, latency và leakage/provenance. Kết quả đã đo trên máy phát triển ngày **27/11/2026**: holdout 7 mẫu có OCR+KIE field accuracy **82.86%**, Entity F1 **79.21%**; toàn bộ 11 mẫu field accuracy **89.09%**, Entity F1 **88.27%**. Đây là KIE replay từ token dump, chưa phải benchmark live công bằng giữa ba strategy.

## P8 — Kiểm thử cuối, tối ưu và tài liệu

P8 đã khóa lại bộ kiểm thử backend, smoke test API/dashboard, xử lý lỗi OCR status khi dependency tùy chọn chưa cài và hoàn thiện tài liệu:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): kiến trúc và giới hạn thiết kế.
- [docs/API.md](docs/API.md): endpoint, request/response và lỗi thường gặp.
- [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md): thiết lập Windows 11, venv OCR và venv VLM.
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md): kịch bản demo từng bước.
- [docs/P8_TEST_PLAN.md](docs/P8_TEST_PLAN.md): test result và bảng test case tự động/manual tiếng Việt (bản ghi lịch sử P8; P9 đã kế tiếp).
- [CLAUDE.md](CLAUDE.md): tóm tắt ngữ cảnh dự án cho agent/người tiếp nhận.

Kết quả chạy trong workspace ngày **04/12/2026**: `pytest -q` → **74 passed**; compileall và `git diff --check` pass. Dashboard Streamlit 1.67.0 khởi động qua agent API, render không exception. API offline smoke test đã đi qua extract sidecar → lưu DB → review → duplicate lookup → CSV/XLSX → delete. Workspace này chưa có PaddlePaddle/Playwright/Chromium, do đó không ghi nhận thêm benchmark GPU hoặc screenshot browser mới; số liệu RTX 5060 8GB trong báo cáo vẫn là số liệu lịch sử đã ghi ở P4/P7.

> Ghi chú lịch sử: kết quả trên là của **P8** (04/12/2026). P9 (07/12/2026) sau đó đã bổ sung Paddle/Playwright và nâng lên **76 backend test** + **30 UI test** + live benchmark — xem mục P9 ngay dưới.

> Lưu ý: benchmark P7 mặc định là replay từ OCR token dumps thật. VLM/Hybrid được đánh dấu `unavailable` nếu manifest thiếu ảnh gốc; không dùng các dòng đó để kết luận accuracy live.

## P9 — Đánh giá cuối, live benchmark & bàn giao QA

P9 hoàn tất trên môi trường GPU thật (RTX 5060 Ti 16 GB) ngày **07/12/2026**. Báo cáo đầy đủ: [P9_FINAL_EVALUATION_REPORT.md](P9_FINAL_EVALUATION_REPORT.md); bộ bàn giao QA: [deliverables/p9_test_suite_handoff/](deliverables/p9_test_suite_handoff/).

- **Backend `pytest`: 76/76 PASS** (~4 s) — thêm 2 unit test cho quy tắc reconciliation so với P8 (74).
- **UI browser E2E (Playwright): 30/30 PASS** (`scripts/run_ui_tests.py`); sửa dứt điểm 7 test flaky (23/30 → 30/30) bằng `[hidden]{display:none!important}`, `_digit_blocks_shop_name` và hợp đồng `#invoice-form[aria-busy]`.
- **Live benchmark 3 chế độ** (`scripts/run_live_benchmark.py`, PaddleOCR GPU + Qwen2.5-VL local, không replay/mock) trên **11 hóa đơn held-out** (6 nhóm):

| Chiến lược | Field-acc | Exact match | CER | WER | Latency (median) | VRAM đỉnh | VLM trigger |
|---|---|---|---|---|---|---|---|
| OCR + Spatial KIE | 64.4% (29/45) | 9.1% (1/11) | 0.142 | 0.163 | **879 ms** | — | n/a |
| VLM-only (n=9) | **80.6%** (29/36) | **44.4%** (4/9) | n/a | n/a | 51,966 ms | 2,805 MB | 100% |
| Hybrid (sau tinh chỉnh) | 71.1% (32/45) | 18.2% (2/11) | 0.142 | 0.163 | 50,428 ms | 2,805 MB | 81.8% (9/11) |

**Kết luận có đo lường:** VLM-only dẫn đầu field-accuracy (đọc tổng tiền đúng 100%) nhưng chậm ~59×; OCR+KIE nhanh nhất với CER/WER tốt; Hybrid — sau quy tắc "khối tiền tự mâu thuẫn thì cho VLM lấn" trong `reconcile()` — nâng field-acc 64.4% → **71.1%**, exact 9.1% → 18.2%, total-cost 63.6% → **90.9%** trên cùng 11 mẫu, nhưng vẫn chưa vượt VLM-only tổng thể. `sroie_000` trùng fixture regression, báo cáo riêng; chi tiết hạn chế ở báo cáo P9 mục 8.

```powershell
# Backend
.\.venv\Scripts\python.exe -m pytest -v
# UI browser E2E (tự boot/tắt server, DB tạm)
.\.venv\Scripts\python.exe scripts\run_ui_tests.py
# Live benchmark 3 chế độ (GPU thật)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"
.\.venv\Scripts\python.exe scripts\run_live_benchmark.py --out evaluation\benchmarks\benchmark_p9_live.json
```

## Evaluation

Mỗi dòng JSONL có dạng:

```json
{"reference":{"text":"...","entities":{"TOTAL_COST":93500}},"prediction":{"text":"...","entities":{"TOTAL_COST":93500}}}
```

Chạy:

```powershell
python evaluation\evaluate_metrics.py path\to\predictions.jsonl
```

## Kiểm thử

```powershell
pytest -q
```

Chi tiết cấu hình, preprocessing và cách lấy model xem [RUN_DEMO.md](RUN_DEMO.md).
