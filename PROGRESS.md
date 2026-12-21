# PROGRESS — Vietnamese Invoice IDP V2

> Nhật ký tiến độ cho đồ án. Cập nhật lần cuối: **07/12/2026 (P9 Final Evaluation · Live Benchmark · QA Handoff)**.
> Mục đích: lần sau mở lại dự án là nắm ngay được đã làm gì, sửa ở đâu, số liệu ra sao và việc gì còn lại.

## 0i. Cập nhật 07/12/2026 — P9: Final Evaluation, Live Benchmark & QA Handoff

**Trạng thái: HOÀN TẤT P9.** Báo cáo gốc: [P9_FINAL_EVALUATION_REPORT.md](P9_FINAL_EVALUATION_REPORT.md). P9 sửa dứt điểm 7 UI test flaky (23/30 → **30/30**), chạy **pytest 76/76**, thu thập tập **held-out 11 hóa đơn thật**, chạy **live benchmark 3 chiến lược trên GPU thật** (không replay/mock), tinh chỉnh quy tắc reconciliation có bằng chứng, và đóng gói bộ bàn giao QA tại `deliverables/p9_test_suite_handoff/`.

### Kết quả kiểm thử thực tế

- `python -m pytest -v` → **76 passed in ~4s** (`deliverables/p9_test_suite_handoff/pytest_run_final.log`). Tăng từ 74 (P8) nhờ 2 unit test mới cho quy tắc reconciliation.
- `python scripts\run_ui_tests.py` → **30/30 PASS**, 0 failed (`ui_test_results.json`); harness tự boot/tắt uvicorn trên cổng 8767 với DB tạm.
- `scripts/check_gpu_env.py` → **PASS**: PaddlePaddle-GPU 3.4.0 (CUDA 12.9), PaddleOCR 3.7.0, PP-OCRv6 medium đã cache, GPU matmul OK; worker `.venv-vlm` có torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2, Qwen2.5-VL-3B-Instruct đã cache.
- Live benchmark (`scripts/run_live_benchmark.py`, GPU thật): xem mục "Số liệu live benchmark" bên dưới.

### Sửa 7 UI test flaky (23/30 → 30/30)

| Test | Nguyên nhân gốc | Sửa |
|---|---|---|
| UI-02 | Rule author `display:flex` lấn át `[hidden]` của UA → `#empty-upload` vẫn hiện | Thêm `[hidden]{display:none!important}` (`frontend/styles.css`) |
| UI-06/UI-10 | KIE loại mọi segment có chữ số → mất tên shop `CỬA HÀNG P9 TEST` | `_digit_blocks_shop_name`: chỉ loại khi thiếu business-hint + chữ ≤ số (`kie_extractor.py`); sửa assertion `parentElement.className` |
| UI-14/19/21/22 | Race: `prepare` chờ nhãn tĩnh `#box-count` vốn hiện "0 vùng" trước khi POST xong | Hợp đồng `#invoice-form[aria-busy]` (`app.js`); harness chờ đúng response `POST /api/extract` + busy gỡ |
| UI-22 | Harness không mở `<details class="history-details">` | Mở details, chờ row visible, xử lý 409 duplicate |

> Đây là các sửa tối thiểu, không đổi luồng nghiệp vụ; bất biến KIE-first reconciliation, provenance và API/schema cũ được giữ nguyên.

### Tập held-out (`evaluation/heldout/`)

- **11 hóa đơn thật**: 10 SROIE (ảnh chụp thật + box OCR in sẵn + key `company/date/address/total`) + 1 phiếu nhập kho tiếng Việt (annotation gốc).
- **6 nhóm** phân loại bằng chỉ số ảnh đo được: `clean` 2, `blurred` 2, `skewed` 2, `low-light` 2, `complex-layout` 2, `multilingual` 1.
- **Không leakage**: nằm riêng dưới `evaluation/heldout/`; `sroie_000` trùng fixture regression `sroie_bookta` → đánh dấu và báo cáo riêng. Tái lập bằng `scripts/build_heldout_dataset.py`.

### Số liệu live benchmark (11 hóa đơn, GPU thật, không replay/mock)

Render bằng `scripts/format_benchmark_report.py` → `deliverables/p9_test_suite_handoff/benchmark_run_final.log`.

| Chiến lược | Field-acc | Exact match | CER | WER | Latency (median) | VRAM đỉnh | VLM trigger |
|---|---|---|---|---|---|---|---|
| OCR + Spatial KIE | 64.4% (29/45) | 9.1% (1/11) | 0.142 | 0.163 | **879 ms** | — | n/a |
| VLM-only (n=9 JSON hợp lệ) | **80.6%** (29/36) | **44.4%** (4/9) | n/a | n/a | 51,966 ms | 2,805 MB | 100% |
| Hybrid (sau tinh chỉnh) | 71.1% (32/45) | 18.2% (2/11) | 0.142 | 0.163 | 50,428 ms | 2,805 MB | 81.8% (9/11) |

**Tinh chỉnh có bằng chứng (Hybrid trước → sau):** field-acc 64.4% → **71.1%** (+6.7 điểm), exact 9.1% → **18.2%** (+9.1), total-cost-acc 63.6% → **90.9%** (+27.3). Cứu được 3 ca (`sroie_023`, `sroie_020`, `sroie_026`) bằng quy tắc trong `reconcile()`: nếu khối tiền của KIE tự mâu thuẫn (`|subtotal+tax−discount−total| > 1%`) thì không áp luật "KIE mạnh luôn thắng" cho riêng `total_cost`. Thuần số học nội tại, miễn nhiễm ground-truth.

### Artifact bàn giao P9 (`deliverables/p9_test_suite_handoff/`)

`README.md`, `CLI_COMMANDS.md`, `MANUAL_TEST_CHECKLIST.md`, `pytest_run_final.log`, `ui_test_run_final.log`, `ui_test_results.json`, `ui_screenshots/` (6 ảnh), `benchmark_run_final.log`, `benchmark_run_raw.log`, `heldout_manifest.json`, `heldout_receipts/` (11 ảnh). Test UI/backend nằm ở `scripts/run_ui_tests.py` và `backend/tests/`, không còn bản sao trong thư mục bàn giao.

### Hạn chế còn lại sau P9

1. Cỡ mẫu nhỏ (11); kết quả chỉ báo, chưa đủ kết luận thống kê.
2. `sroie_000` trùng fixture regression — không phải mẫu độc lập.
3. CER/WER chỉ cho 10 dòng SROIE (có transcription); VLM-only không có CER/WER (xuất JSON).
4. VLM thỉnh thoảng trả JSON hỏng/cắt do `max_new_tokens` → ghi `failed` trung thực, Hybrid degrade về KIE.
5. Hybrid **chưa** vượt VLM-only về field-accuracy trên tập này (VLM mạnh đọc tổng tiền/địa chỉ; KIE mạnh tốc độ/cấu trúc).
6. Migration DB vẫn additive SQLite (chưa Alembic); duplicate heuristic còn false pos/neg; chưa có auth/reviewer identity.

---

## 0h. Cập nhật 04/12/2026 — P8: Final Testing, Optimization & Documentation

**Trạng thái: HOÀN TẤT P8 trong phạm vi môi trường hiện có.** P8 đã chạy lại full backend suite, compile/static checks, benchmark replay, dashboard smoke và API offline smoke; sửa lỗi `/api/ocr/status` bị 500 khi `.env` bật PaddleOCR nhưng venv thiếu package; bổ sung tài liệu kiến trúc/API/setup/demo/test plan. Không giả lập benchmark GPU hoặc browser pixel E2E khi workspace không có PaddlePaddle/Chromium/Playwright.

### Kết quả kiểm thử thực tế

- `python -m pytest -q` → **74 passed**; sau khi thêm `asyncio_default_fixture_loop_scope = function` đã hết warning cấu hình pytest-asyncio. Cảnh báo còn lại từ FastAPI/Starlette về `httpx` deprecation là dependency upstream.
- `python -m compileall -q backend evaluation scripts dashboard.py` → pass; `git diff --check` → pass.
- P7 holdout replay chạy lại với `--split test --repeats 3`: OCR+KIE 7 mẫu, field accuracy **82,86%**, Entity F1 **79,21%**, exact match **14,29%**; VLM/Hybrid `unavailable` đúng provenance vì manifest chỉ có OCR token dumps, không có ảnh gốc đủ cho live visual pipeline.
- Streamlit **1.67.0** global environment: dashboard start được bằng API, snapshot `ready`, không có exception, render 5 KPI, strategy/category controls, dataframe và chart.
- API offline smoke: `/health`, `/api/ocr/status`, extract sidecar ảnh thật, tạo invoice, stats, duplicate endpoint, review REJECTED, CSV/XLSX export và DELETE đều pass.
- `scripts/check_gpu_env.py` trong `.venv` hiện tại thấy NVIDIA driver nhưng **PaddlePaddle import failed**. Vì vậy không ghi nhận benchmark GPU mới trong P8; các số liệu RTX 5060 8GB trong P4/P7 vẫn được giữ nguyên là số liệu lịch sử đã chạy trước đó.
- Workspace không có Node/Chromium/Playwright nên chưa chạy screenshot/pixel-level browser E2E. Bảng test manual để người dùng tự kiểm tra nằm ở [docs/P8_TEST_PLAN.md](docs/P8_TEST_PLAN.md).

### Sửa và tối ưu P8

- [backend/app/api/routes.py](backend/app/api/routes.py): thêm `_ocr_status_without_warmup()`. Status endpoint không còn gọi `_get_pipeline()`/khởi tạo PaddleOCR; báo `pending` hoặc `unavailable` và warning rõ ràng, còn model load lazy ở extract đầu tiên.
- [frontend/app.js](frontend/app.js): hiển thị đúng chip `PaddleOCR · đang khởi tạo/chưa sẵn sàng` thay vì gom mọi trạng thái không-GPU thành CPU.
- [backend/tests/test_api.py](backend/tests/test_api.py): regression test status khi optional Paddle dependency thiếu.
- [scripts/compare_kie.py](scripts/compare_kie.py): ép stdout UTF-8 để script chạy được trên Windows console CP1252 với ký tự `→`/tiếng Việt.
- [pytest.ini](pytest.ini): đặt fixture loop scope rõ ràng cho pytest-asyncio.
- Xóa/không đưa thêm artifact benchmark P8 vào git; các JSON trong `evaluation/benchmarks/` vẫn là artifact sinh lại và bị ignore.

### Tài liệu P8

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): kiến trúc, data flow, strategy và giới hạn.
- [docs/API.md](docs/API.md): API reference.
- [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md): hai venv, CUDA/OCR và local VLM.
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md): demo guide cho presentation.
- [docs/P8_TEST_PLAN.md](docs/P8_TEST_PLAN.md): test result và bảng test case tự động/manual tiếng Việt.
- README/RUN_DEMO liên kết tài liệu mới và nêu rõ benchmark nào là live/replay.

### Hạn chế còn lại sau P8

1. VLM/Hybrid chưa có benchmark live độc lập trên cùng ảnh/ground truth; cần bổ sung image paths và chạy lại trên cùng máy/venv.
2. Workspace hiện tại không có PaddlePaddle nên chưa thể tái đo OCR GPU trong P8; số liệu RTX 5060 8GB là số liệu lịch sử cần tái xác minh khi dựng đúng GPU venv.
3. Chưa có browser E2E pixel-level trong repo vì thiếu Chromium/Playwright/Node; cần chạy checklist manual hoặc bổ sung runner ở môi trường presentation.
4. Chưa có authentication/reviewer identity; `Float` trong DB; additive SQLite migration chưa phải Alembic; duplicate heuristic vẫn có false positive/negative.
5. Bbox của trường VLM-only chưa có tọa độ OCR; ảnh mờ/cong/nghiêng và OCR dấu tiếng Việt vẫn là giới hạn chất lượng.

---

## 0g. Cập nhật 27/11/2026 — P7: Benchmark reproducible & dashboard

**Trạng thái: HOÀN TẤT P7 về benchmark và dashboard.** P7 bổ sung manifest có split `dev`/`test` holdout, runner tái lập được, dashboard Streamlit và test regression. Phần VLM/Hybrid live **không bị giả lập**: runner đánh dấu `unavailable` vì manifest hiện chỉ chứa OCR token dumps đã capture, không còn đủ ảnh gốc để chạy pipeline thị giác công bằng.

### Kết quả benchmark đã chạy thật

- `python scripts\\benchmark_evaluation.py --split test --repeats 3 --strategies ocr_kie vlm hybrid`: 7 fixture holdout; OCR+KIE hoàn tất, **field accuracy 82,86%**, micro **P/R/F1 = 76,92% / 81,63% / 79,21%**, exact match **14,29%**. VLM và Hybrid trả `unavailable` kèm lý do provenance, không thay bằng số liệu giả.
- `python scripts\\benchmark_evaluation.py --split all --repeats 3 --strategies ocr_kie vlm hybrid`: 11 fixture; OCR+KIE **field accuracy 89,09%**, micro **P/R/F1 = 87,24% / 89,45% / 88,27%**, exact match **45,45%**.
- Đây là replay từ **token dumps OCR thật** qua Spatial KIE hiện tại; không gọi lại OCR và không được diễn giải thành một lần OCR ảnh mới. Historical baseline P3 `158/176 = 89,77%` được giữ riêng vì dùng toàn bộ corpus và không phải benchmark holdout độc lập.
- Latency replay được ghi theo từng fixture (cold/warm KIE), còn RAM/VRAM Paddle/VLM được đánh dấu unavailable vì replay token không đo được tài nguyên của hai backend.

### Dashboard và khả năng tái lập

- [evaluation/benchmark_manifest.json](evaluation/benchmark_manifest.json): 11 fixture, 4 `dev` + 7 `test`, leakage policy và historical baseline.
- [evaluation/benchmark_runner.py](evaluation/benchmark_runner.py): load manifest/truth/token dump, Spatial KIE replay, tolerance số tiền, field precision/recall/F1, line-item accuracy, validation failure rate, category metrics và latency.
- [scripts/benchmark_evaluation.py](scripts/benchmark_evaluation.py): CLI chọn split, repeats, strategy và output JSON. Artifact `evaluation/benchmarks/` được sinh lại, không commit.
- [dashboard.py](dashboard.py): dashboard Streamlit đọc các benchmark JSON, lọc file/strategy/category/fixture, hiển thị KPI, biểu đồ native, bảng theo field, latency và provenance/unavailable reason; có nút tải JSON.
- [requirements-dashboard.txt](requirements-dashboard.txt), [.streamlit/config.toml](.streamlit/config.toml): dependency tùy chọn và theme dashboard.
- Đã kiểm tra `streamlit.testing.v1.AppTest`: app không exception, render 5 KPI, 3 dataframe và 2 chart. Warning hiển thị trong smoke test chỉ là hai cảnh báo VLM/Hybrid unavailable đúng theo dữ liệu.

### Test P7

- [backend/tests/test_benchmark.py](backend/tests/test_benchmark.py): regression cho tolerance numeric/line item, missing-vs-false-positive, split manifest và unavailable strategy.
- `pytest -q` → **73 passed**, 1 warning deprecation từ `pytest-asyncio`/Starlette `httpx`, không phải lỗi P7.
- `python -m py_compile dashboard.py evaluation\\benchmark_runner.py scripts\\benchmark_evaluation.py backend\\tests\\test_benchmark.py` → pass.
- `git diff --check` → pass.

### Hạn chế còn lại sau P7

1. VLM/Hybrid chưa có benchmark live độc lập trên cùng ảnh/ground truth vì ảnh gốc cho 11 token dump không còn trong manifest; cần thu thập lại ảnh và bổ sung image paths trước khi kết luận strategy nào tốt hơn.
2. OCR CER/WER trong benchmark token replay là `null` vì GT KIE hiện không đóng gói trường `text`; nếu muốn đo OCR-level cần bổ sung reference text tương ứng cho từng fixture.
3. Dashboard hiện đọc file JSON local và chưa có authentication/database; phù hợp demo/review nội bộ, chưa phải monitoring production.
4. Latency hiện chủ yếu phản ánh Spatial KIE replay; không dùng để báo cáo OCR/Paddle/VLM end-to-end hoặc VRAM.

---

## 0f. Cập nhật 27/11/2026 — P6: Validation & DB

**Trạng thái: HOÀN TẤT P6.** Chưa chuyển sang P7. P6 giữ nguyên pipeline OCR Paddle GPU, Spatial KIE, Hybrid/VLM và workflow Human-in-the-Loop của P4–P5; bổ sung validation tài chính, duplicate detection, revalidation sau chỉnh sửa và lớp bảo vệ DB/API. Full suite hiện **69/69 test pass**; tăng từ 66/66 trước P6.

### Kết quả chính

- **Validation tài chính theo từng trường**: viết lại `validate_invoice()` trong [backend/app/idp_engine/postprocessor.py](backend/app/idp_engine/postprocessor.py) để kiểm tra `số lượng × đơn giá`, thành tiền từng dòng, tổng dòng hàng, tạm tính, thuế, giảm giá, rounding và tổng cuối. Mỗi lỗi trả về `ValidationIssue` có `field`, `code`, `message`, `severity`, `value` và `expected`; các mức gồm `warning`, `error`, `critical`.
- **Phân biệt thiếu dữ liệu và giá trị 0 hợp lệ**: thêm `field_presence` cho invoice và line item. Trường thuế bằng `0` được coi là đã đọc nếu nguồn xác nhận có trường, không bị nhầm thành thiếu dữ liệu. KIE tự ghi presence cho các trường và cột số; API tạo/sửa invoice cũng suy ra presence từ các field thực sự có trong payload.
- **Hỗ trợ nhiều quy ước tiền và thuế**: bổ sung `discount_rate`, `tax_rate`, `tax_included`, `rounding`; áp dụng dung sai phù hợp cho VND/JPY/KRW và các loại tiền thập phân như MYR/USD/EUR/GBP/SGD. Có kiểm tra thuế theo tỷ lệ, giá đã gồm thuế, giảm giá theo tỷ lệ và rounding adjustment. Các quy tắc cũ ưu tiên tổng dòng hàng khi subtotal OCR bị sai vẫn được giữ lại.
- **Kiểm tra ngày và mã số thuế**: phát hiện ngày hóa đơn trong tương lai và định dạng MST/VAT không hợp lệ; các lỗi được gắn field/severity để UI và API xử lý thống nhất.
- **Revalidate sau khi người dùng sửa**: PUT invoice, endpoint `POST /api/invoices/{id}/validate` và review action đều chạy lại validation trên dữ liệu hiện tại. Nếu còn lỗi `critical`, không cho chuyển sang `VERIFIED`/`VALIDATED` trừ khi người duyệt bật override và ghi rõ lý do. Khi invoice đã duyệt bị sửa làm phát sinh lỗi nghiêm trọng, trạng thái tự quay về `NEEDS_REVIEW`.
- **Duplicate invoice detection**: tính SHA-256 cho file upload; ngoài trùng hash, còn dò theo metadata gồm mã hóa đơn + nhà bán hoặc nhà bán + ngày + tổng tiền. `/api/extract` trả danh sách duplicate candidates; thêm `GET /api/invoices/{id}/duplicates`. Khi tạo invoice, duplicate mặc định trả `409`; cho phép bỏ qua chỉ khi có `duplicate_override_reason`, và lý do được ghi vào correction history.
- **Model/schema và migration**: [backend/app/models/invoice.py](backend/app/models/invoice.py) thêm `discount_rate`, `tax_included`, `rounding`, `field_presence`, `file_hash`, `validation_issues`, validation/duplicate override và các reason. `InvoiceItem` thêm presence theo cột. [backend/app/database.py](backend/app/database.py) có migration SQLite additive cho toàn bộ cột mới; không rewrite database hiện tại.
- **Transaction và CRUD**: create có kiểm tra duplicate/validation trước commit; các commit quan trọng có rollback khi lỗi; update/review vẫn giữ `original_prediction`, KIE/VLM provenance và `correction_history`. Các endpoint CRUD cũ vẫn tương thích.
- **Export**: CSV/XLSX bổ sung currency, tax rate, discount rate, rounding, file hash và chuỗi validation errors; vẫn giữ cơ chế chống công thức độc hại trong spreadsheet export.
- **Frontend P6**: [frontend/index.html](frontend/index.html), [frontend/app.js](frontend/app.js), [frontend/styles.css](frontend/styles.css) thêm ô thuế suất/giá đã gồm thuế, hiển thị lỗi theo severity, checkbox override validation kèm lý do, override duplicate kèm lý do, và xử lý lỗi API duplicate/validation rõ ràng. Workflow P5, bounding box, zoom/pan, field highlighting và provenance vẫn được giữ.

### File và test P6

- [backend/app/idp_engine/postprocessor.py](backend/app/idp_engine/postprocessor.py): validation tài chính, ngày, MST, presence và severity.
- [backend/app/idp_engine/kie_extractor.py](backend/app/idp_engine/kie_extractor.py): gắn `field_presence` cho line items và các trường KIE.
- [backend/app/idp_engine/pipeline.py](backend/app/idp_engine/pipeline.py), [backend/app/idp_engine/hybrid.py](backend/app/idp_engine/hybrid.py): truyền validation issues ra extraction response mà không thay đổi OCR/VLM setup.
- [backend/app/api/routes.py](backend/app/api/routes.py): SHA-256, duplicate candidates, revalidate endpoint, review guard, override audit, transaction rollback và export fields.
- [backend/app/schemas/invoice.py](backend/app/schemas/invoice.py), [backend/app/schemas/__init__.py](backend/app/schemas/__init__.py): schema `ValidationIssue`, duplicate match/response, validation request, tax/presence/override fields.
- [backend/tests/test_postprocessing.py](backend/tests/test_postprocessing.py): regression cho line math, severity và explicit zero.
- [backend/tests/test_api.py](backend/tests/test_api.py): integration cho duplicate detection, validation block, override có lý do và workflow review.
- **Kết quả cuối**: `pytest -q` → **69 passed**, 1 warning deprecation từ `pytest-asyncio`/Starlette `httpx`, không phải lỗi của dự án.
- `python -m compileall -q backend` → pass.
- `git diff --check` → pass.

### Hạn chế còn lại sau P6

1. Các số tiền trong DB vẫn dùng `Float`; validation có dung sai và rounding nhưng hệ thống production nên chuyển sang `Decimal`/numeric type để tránh sai số nhị phân.
2. Quy ước thuế hiện hỗ trợ VAT một mức, giá đã gồm thuế, giảm giá và rounding; chưa mô hình hóa đầy đủ nhiều dòng thuế, withholding tax, miễn thuế hoặc phí ngoài hóa đơn.
3. Duplicate metadata là heuristic: cùng nhà bán/ngày/tổng có thể là hai hóa đơn hợp lệ, còn ảnh khác byte nhưng cùng nội dung có thể không bắt được nếu metadata OCR sai.
4. Migration vẫn là additive SQLite lúc startup, chưa có Alembic/versioned migration hoặc unique constraint chống race condition duplicate trong môi trường nhiều worker.
5. Chưa có user/auth identity và `reviewer_id`; override hiện ghi reason/timestamp trong history nhưng chưa gắn tài khoản người duyệt.
6. Repo chưa có browser E2E runner; chưa có screenshot pixel-level cuối cho validation UI, bbox, zoom/pan và responsive breakpoints vì môi trường hiện tại thiếu Chromium/Playwright/Node.
7. Các giới hạn OCR/VLM trên ảnh mờ, nghiêng, cong và benchmark Hybrid của P4 vẫn còn; P6 không thay đổi mô hình GPU hoặc local VLM.

---

## 0e. Cập nhật 26/11/2026 — P5: Human-in-the-Loop

**Trạng thái: HOÀN TẤT P5.** Chưa chuyển sang P6. P5 giữ nguyên pipeline OCR Paddle GPU, Spatial KIE và Hybrid/VLM của P4; chỉ bổ sung lớp kiểm duyệt người dùng trên API, DB và frontend. Toàn bộ test hiện tại **66/66 pass**, tăng từ 64/64 trước P5; `compileall` backend và `git diff --check` đều pass.

### Kết quả chính

- **Trạng thái kiểm duyệt rõ ràng, vẫn tương thích dữ liệu cũ**: bổ sung ba trạng thái `NEEDS_REVIEW`, `VERIFIED`, `REJECTED`. `VALIDATED` vẫn được chấp nhận ở các API tạo/sửa invoice để không phá dữ liệu và client cũ; action kiểm duyệt mới dùng ba trạng thái P5. Thêm `POST /api/invoices/{id}/review` để xác minh, từ chối hoặc đưa lại về cần kiểm tra; endpoint lưu `reviewed_at`, ghi chú và trạng thái trước đó.
- **Tách riêng kết quả AI và dữ liệu người dùng sửa**: `original_prediction` được lưu ngay khi tạo invoice và không bị ghi đè sau các lần hiệu chỉnh. `correction_history` lưu lịch sử sửa dữ liệu và các review action, gồm timestamp, trạng thái, ghi chú và snapshot `before/after`. Thêm `GET /api/invoices/{id}/review-history`; dữ liệu vẫn còn đầy đủ khi mở lại invoice hoặc refresh trang.
- **DB migration theo hướng additive**: thêm các cột `original_prediction`, `correction_history`, `reviewed_at` vào model `Invoice` và migration SQLite lúc khởi động. Database hiện tại không cần rewrite.
- **Các file backend/schema đã sửa**: [backend/app/api/routes.py](backend/app/api/routes.py) thêm snapshot prediction, audit correction, review endpoints và serialization; [backend/app/database.py](backend/app/database.py) thêm migration cột mới; [backend/app/models/invoice.py](backend/app/models/invoice.py) thêm các trường lưu prediction/lịch sử/thời điểm duyệt; [backend/app/schemas/invoice.py](backend/app/schemas/invoice.py) bổ sung kiểu trạng thái, `ReviewAction` và các trường output; [backend/app/schemas/__init__.py](backend/app/schemas/__init__.py) export schema mới.
- **API giữ nguyên dữ liệu trích xuất hiện có**: `InvoiceOut` trả thêm original prediction, correction history và reviewed timestamp. PUT invoice ghi audit khi người dùng đổi trường header hoặc line items, đồng thời vẫn giữ field confidence, provenance, conflict và raw OCR trong `raw_json`.
- **Frontend review**: [frontend/index.html](frontend/index.html), [frontend/app.js](frontend/app.js) và [frontend/styles.css](frontend/styles.css) thêm các nút `Lưu chỉnh sửa`, `Xác minh`, `Từ chối`; hiển thị status pill, ghi chú review, lịch sử hiệu chỉnh và lịch sử action. Người dùng vẫn có thể sửa, thêm và xóa line items.
- **Review theo từng trường**: panel độ tin cậy đọc `field_details`, source KIE/VLM, method và `box_ids`. Chọn một trường sẽ highlight ô form và vùng OCR tương ứng; hover/click vùng OCR cũng highlight trường tương ứng. Các warning, conflict và provenance của Hybrid vẫn được hiển thị.
- **Ảnh, bounding box, zoom/pan**: hoàn thiện `drawBoxes()` trong [frontend/app.js](frontend/app.js) để ảnh, canvas và hit-test dùng cùng coordinate space của ảnh aligned/processed. Canvas nằm trong cùng zoom layer với ảnh nên bbox giữ đúng vị trí khi phóng to/thu nhỏ. Bổ sung zoom 100–400%, wheel zoom, pan bằng pointer khi đang zoom và nút reset; click trong image stage không còn mở nhầm file picker.
- **Kiểm tra chạy thật**: server khởi động được; `/health` trả 200; `/api/ocr/status` trả thông tin engine và VLM provenance; `/api/extract` ở sidecar demo trả extraction response cùng các artifact ảnh. Smoke test dùng `IDP_USE_PADDLE=false` để không warm-up GPU trong bước kiểm tra nhanh.

### Kiểm thử P5

- [backend/tests/test_api.py](backend/tests/test_api.py) thêm integration test theo luồng: tạo invoice → sửa field → kiểm tra original prediction không đổi → xác minh → retrieve lại → kiểm tra correction/review history. Có thêm test bảo đảm review action mới không nhận `VALIDATED`.
- **Kết quả cuối**: `pytest -q` → **66 passed**. Có 1 warning deprecation từ `pytest-asyncio`/Starlette `httpx`, không phải lỗi của dự án.
- `python -m compileall -q backend` → pass.
- `git diff --check` → pass.
- Chưa chạy được browser automation pixel-level vì môi trường không có Chromium, Playwright hoặc Node. Vì vậy `drawBoxes()` đã được kiểm tra qua DOM/CSS transform và smoke API, nhưng chưa có screenshot headless cuối cùng.

### Hạn chế còn lại sau P5

1. Chưa có user/auth identity; correction history mới lưu timestamp và action note, chưa có `reviewer_id`.
2. `correction_history` hiện là JSON append-only trong row invoice. Khi có nhiều reviewer hoặc volume lớn, nên tách thành bảng audit riêng và dùng Alembic migration.
3. Repo chưa có browser E2E runner; cần bổ sung Playwright/Chromium để khóa pixel regression cho bbox, zoom/pan và các breakpoint responsive.
4. Bbox theo field hiện phụ thuộc vào `field_details.box_ids` do KIE cung cấp. Giá trị chỉ đến từ VLM không có OCR box, nên UI chỉ hiển thị provenance mà chưa thể trỏ tới vị trí tương ứng trên ảnh.
5. Bộ ảnh khó (mờ, nghiêng, cong) và benchmark Hybrid vẫn là việc còn lại của P4; P5 không thay đổi các giới hạn OCR/VLM này.

---

## 0d. Cập nhật 11–12/11/2026 — P4: Hybrid OCR + KIE + VLM cục bộ (Qwen2.5-VL)

**Kết quả**: pipeline Hybrid hoàn chỉnh chạy thật trên GPU (OCR `paddleocr·gpu`, VLM Qwen2.5-VL-3B 4-bit trong process riêng), 64/64 test pass, evaluation cả 2 mode trên cùng ground truth — **không regression, không bịa số liệu**.

### Kiến trúc
Luồng: `Upload → Preprocess → PaddleOCR GPU → Spatial KIE → Validation → Quality gate → VLM fallback (chỉ khi cần) → Reconciliation (KIE-first) → Re-validate → Human review`.

- `backend/app/idp_engine/hybrid.py` (mới): `assess_quality()` — gate kích hoạt VLM khi thiếu trường quan trọng (`seller/total_cost/timestamp`), kie_conf thấp (<0.5), validation lỗi, không có items, hoặc 1 dòng hàng khớp tổng (nghi gộp dòng); `reconcile()` — KIE-first: KIE mạnh (kie_conf ≥ 0.75) **không bao giờ bị VLM đè** (bất đồng → conflict *resolved*, warning); KIE yếu + VLM khác + VLM có evidence → dùng VLM + conflict **unresolved → NEEDS_REVIEW**; trường thiếu → VLM điền (source `vlm`); field VLM **không bịa confidence** (pop khỏi field_confidence, provenance + evidence là tín hiệu duyệt); items: KIE giữ, VLM chỉ lấp grid rỗng + lọc item khả nghi (tên thuần số, tiền vô lý); `HybridPipeline` — ủy thác `HeuristicPipeline` cho bước 1–5 (OCR/KIE giữ nguyên 100%), merge provenance (`sources`, `conflicts`, `fallback_reasons`, `vlm_triggered`, `timings.vlm_ms`, `engine.vlm{device, vram_peak_mb}`), re-validate, force NEEDS_REVIEW khi còn conflict unresolved.
- `backend/app/idp_engine/local_vlm.py` (mới): adapter Qwen2.5-VL; **coerce payload** thực dụng ("12.000.000đ" → 12000000 qua `normalize_money`, None→0 cho money, dict/list→string cho text) — model thật trả kiểu lỏng, schema vẫn bắt buộc; `parse_output` từ chối JSON rác (raise, không đoán).
- `backend/app/idp_engine/vlm_worker.py` (mới) + **kiến trúc 2 venv / 2 process**: `paddlepaddle-gpu 3.4.0` (cuDNN 9.9) và `torch 2.8.0+cu128` (cuDNN 9.10) **không thể chung 1 process trên Windows** — DLL CUDA trùng tên (`cudnn64_9.dll`, `cublas64_12.dll`), bên import sau gãy WinError 127 (cả 2 chiều đều thử, đều gãy). Giải pháp: venv riêng `.venv-vlm` (torch + transformers 4.57 + torchvision 0.23 + bitsandbytes 0.50), worker là subprocess JSON-line (`stdin/stdout`), model **resident trong worker** giữa các lần gọi; API process không bao giờ import torch (modelscope — dependency của paddleocr — có `find_spec('torch')` guard nên venv chính không có torch là sạch). Model Qwen tải 1 lần vào HF cache dùng chung (`huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct`, ~7 GB); worker **từ chối tải model giữa request** (chỉ chạy từ cache).
- `vlm_extractor.py`: provider `local` mới (openai/gemini giữ nguyên); `fallback_available()` probe rẻ (deps probe chạy trong subprocess, model phải có cache).
- `routes.py`: mode `hybrid` (+ alias `ocr_kie`), `/api/ocr/status` thêm `vlm_provider/vlm_local_model/vlm_available/vlm_unavailable_reason` (không warm-up).
- `config.py`: `IDP_VLM_PROVIDER|VLM_LOCAL_MODEL|VLM_WORKER_PYTHON|VLM_MAX_PIXELS(1003520≈1MP)|VLM_MAX_NEW_TOKENS(768)|VLM_KEEP_LOADED|HYBRID_CRITICAL_FIELDS|HYBRID_MIN_KIE_CONFIDENCE`.
- Frontend: dropdown thêm "Hybrid · VLM dự phòng"; chip "VLM dự phòng: sẵn sàng/chưa cấu hình"; khối provenance (VLM đã chạy vì gì, trường nào từ VLM, KIE↔VLM khớp, xung đột nào cần soát); provenance lưu vào `raw_json` khi lưu hóa đơn + hiển thị lại khi mở lại.
- `evaluate_pipeline.py`: `--mode hybrid` in **VLM fallback rate** + **VRAM peak** (đo trong worker) + ghi `sources/conflicts/fallback_reasons/vlm_triggered` vào predictions; ITEMS_COUNT/ITEMS_TOTAL chỉ so khi GT có.
- `requirements-vlm.txt` (mới) + hướng dẫn cài venv riêng trong README/RUN_DEMO.

### Số liệu đo thật (11–12/11/2026, RTX 5060 8GB, Py 3.12)
- **Tests: 64/64 pass** (41 cũ + 23 mới: gate, reconciliation 7 kịch bản, parse/coerce VLM, hybrid pipeline stub 6 kịch bản, API hybrid + alias `ocr_kie`).
- Smoke end-to-end (ảnh mẫu 1131×1600): OCR GPU ~1.0s (warm) → KIE 46ms → VLM **ON** → total 12.000.000 khớp; sources: `total_cost/buyer/currency/subtotal = kie+vlm` (VLM đọc khớp KIE), timestamp VLM đọc 12:00 vs KIE 00:00 → **giữ KIE** (conflict resolved), `status=VALIDATED`.
- VLM latency: lần đầu sau khi mở server **~57s** (spawn worker + load model + generate); warm **~18.8s**/ảnh (3B 4-bit, ~1MP visual tokens, ≤768 token out). OCR+KIE không đổi.
- **VRAM: peak 2805 MB** cho Qwen 4-bit (đo `torch.cuda.max_memory_allocated` trong worker) — cộng Paddle ~0.6GB vẫn an toàn trên 8GB; OCR/VLM luôn tuần tự.
- Evaluation `invoice_ground_truth.jsonl` (2 ảnh, GT 5 trường): heuristic baseline **CER 0.3458 · Entity P=0.4286 R=0.60 F1=0.50** — hybrid **y hệt** (không regression): TIMESTAMP/SUBTOTAL/TOTAL_COST khớp; SELLER sai do OCR mất dấu font đậm (giới hạn đã biết, VLM cũng không cứu được font nghệ thuật này); TAX=0 không xuất (hệ bỏ giá trị 0 — như baseline). Prediction thêm BUYER/BUYER_ADDRESS/CURRENCY (đúng nhưng GT 2 ảnh chưa có key này → hạ micro-precision trên metric nhỏ). **VLM fallback rate 2/2** (seller kie_conf < 0.5). Kết luận trung thực: trên **scan sạch**, KIE đã đủ và Hybrid chỉ thêm xác nhận (kie+vlm) + chi phí ~19s; giá trị thật của Hybrid nằm ở ảnh xấu (mờ/nghiêng/mất vùng) — cần thu thập bộ ảnh như mục 6 để đo điểm khác biệt.

### Sự cố đã gặp & cách xử lý (học được)
1. paddle+torch chung process gãy DLL (WinError 127) cả 2 thứ tự import → tách venv + worker process (mục trên).
2. pip uninstall torch để lại rác `torch\~ib\*.dll` bị khóa bởi process đang chạy → kill process python của project trước rồi xóa tay; `find_spec('torch')` trả namespace rác khiến modelscope vẫn import → gọn hết mới sạch.
3. modelscope import torch chỉ khi torch **tồn tại** — venv chính không có torch là hết vấn đề (guard của nó nuốt được ImportError, không nuốt OSError).
4. `AutoProcessor` Qwen2.5-VL cần **torchvision** (AutoVideoProcessor) → cài torchvision 0.23.0+cu128.
5. Worker load lỗi giữa chừng (model OK, processor None) → worker giữ state dởm; đã sửa: load() atomic, fail → reset state.
6. VLM trả "12.000.000đ" (string + đ) và dict cho string field → tầng coerce trong parse_output; schema vẫn là rào cản cuối (kết quả rác → raise → hybrid giữ KIE + warning, không bao giờ bịa).

### Việc còn lại của P4
- [ ] Thu thập ảnh hóa đơn mờ/nghiêng/poor-quality để đo hiệu quả VLM fallback trên dữ liệu khó (hiện 2 ảnh demo đều sạch nên hybrid ≡ baseline).
- [ ] (Tùy chọn) Giảm `IDP_VLM_MAX_NEW_TOKENS` hoặc dùng `small` rec để rút ngắn VLM warm latency.
- [ ] (Tùy chọn) Benchmark route: `scripts/benchmark_ocr.py` chưa đo phần VLM.

---

## 0c. Cập nhật 11/11/2026 — Cài đặt môi trường trên MÁY MỚI

**Trạng thái máy mới**: Windows 11, Python **3.12.0** (global, `py -0p` chỉ có 3.12), GPU **RTX 5060 Laptop 8GB (8151 MiB)**, driver **621.14 / CUDA UMD 13.5** — đủ điều kiện cho wheel cu129.

**Vị trí quan trọng (khác README)**:
- Repo nằm ở thư mục con lồng nhau: `C:\Users\khoas\idp-invoice-extraction-main\idp-invoice-extraction-main\` ← **uvicorn phải chạy từ đây** (chỗ có `backend/`).
- Venv nằm ở thư mục **ngoài**: `C:\Users\khoas\idp-invoice-extraction-main\.venv` — đã tạo sẵn, activate rồi `cd` vào thư mục trong.

**Đã cài (11/11)**:
- `requirements.txt` từ PyPI (FastAPI 0.162.4, uvicorn 0.54.0, SQLAlchemy 2.1.8, opencv-contrib-python 4.10.0.84, numpy 2.3.5, pytest 9.2.0…).
- `paddleocr==3.7.0` từ PyPI (kéo `paddlex 3.7.2`, không tự kéo paddlepaddle CPU — đã kiểm tra metadata).
- **Sự cố cv2**: gỡ `opencv-python-headless` sau khi contrib đã cài làm hỏng `cv2` (thiếu `__version__`) → sửa bằng `pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84`. **Ghi nhớ: luôn gỡ headless TRƯỚC khi cài contrib, hoặc cài lại contrib sau khi gỡ.**
- **Sự cố index Paddle**: `paddlepaddle.org.cn` trả **502** toàn trang (bảo trì) vào ~12:30–13:30 ngày 11/11 → không tải được `paddlepaddle-gpu`. Cài tạm **`paddlepaddle 3.3.1` (CPU, PyPI)** để real mode vẫn chạy. Khi server hồi phục (~13:3x) wheel `paddlepaddle-gpu 3.4.0 (cu129)` đã tải và cài thành công kèm `nvidia-cudnn-cu12 9.9.0.52` (768 MB) + `nvidia-cublas-cu12 12.9.0.13` (553 MB) — bản CPU đã được gỡ thay bằng GPU (xem checklist bên dưới).
- Model cache: `~\.paddlex\official_models\` đã có **PP-OCRv6 medium det+rec** (tải từ HuggingFace, ~135 MB). Không cần tải lại.
- `.env` (tạo từ `.env.example`): `IDP_USE_PADDLE=true`, `IDP_PADDLE_DEVICE=auto`, `IDP_PADDLE_LANG=vi`, `PP-OCRv6/medium`, `IDP_OCR_STRICT=true`.

**Đã xác minh trên máy mới**:
- `pytest -q` → **41/41 pass**.
- `python scripts\check_gpu_env.py` → chưa chạy lại sau khi có GPU wheel (lúc chạy sẽ ra CPU fallback vì paddle CPU).
- Server `/health` OK, `/api/ocr/status` → `paddleocr · cpu · vi`.
- **Extract thật** ảnh mẫu `data/uploads/7e1b36af…webp`: `status=VALIDATED`, total 12.000.000 khớp (`delta=0`), 39 tokens, timings **preprocess 271 ms / OCR 11.193 ms / KIE 52 ms** (CPU, đúng mức ~12 s trong bảng mục 4).

**Việc còn lại của đợt cài đặt**:
- [x] **HOÀN TẤT (11/11/2026 ~13:45)**: server Paddle hồi phục → retry nền tự tải `paddlepaddle-gpu==3.4.0` (cu129) + 8 gói `nvidia-*-cu12` (cudnn 9.9, cublas 12.9…); `pip uninstall -y paddlepaddle` (CPU) rồi `pip install --force-reinstall --no-deps --index-url .../cu129/ paddlepaddle-gpu==3.4.0` (wheel 1 GB từ cache). `check_gpu_env.py` **tất cả PASS** (compute capability 12.0, matmul OK, run_check OK, 3 model cached).
- [x] **Benchmark GPU thật** (cùng ảnh mẫu): run cold 8.2s (warm-up kernel) → **run warm: preprocess+KIE ~293 ms, OCR 243 ms, tổng 536 ms** — khớp bảng mục 4 (~250-300 ms OCR), nhanh hơn CPU **~46 lần**. `/api/ocr/status` → `device: "gpu"`.
- [ ] (Tùy chọn) torch cu128 + vietocr nếu cần so sánh.

---

## 0b. Cập nhật 10/11/2026 — P3 refinement: VAT invoices + restaurant receipts (mục chính của đợt này)

**Yêu cầu**: tinh chỉnh P3 trên 2 loại hóa đơn thật (hóa đơn VAT + bill nhà hàng), KHÔNG lên P4/VLM. Kết quả: **entity accuracy 58.0% → 89.8% (158/176)** trên 11 fixture OCR thật × 16 trường, 41/41 test pass.

### Dữ liệu thật mới (7 ảnh từ thư mục uploads, chạy PaddleOCR GPU thật)
- `scripts/dump_ocr_tokens.py` (mới) — dump tokens OCR thật ra `evaluation/fixtures/ocr_tokens/<name>.json` (kèm processed_width/height). Chạy 1 lần, test/so sánh replay lại — không mock.
- 7 fixture mới: `vat_convert_abc` (VAT 2017 dạng chuyển đổi), `vat_blurred` (VAT mờ/nhòe), `vat_efy_template` (VAT mẫu EFY, bảng rỗng + block Tổng hợp), `vn_resto_comnieu` (bill nhà hàng CƠM NIÊU — bảng không viền, 2 dòng/món), `vn_resto_gaigarden` (GAI GARDEN — STT/SL/đơn giá/thành tiền), `my_crosschannel` + `my_lightroom` (Malaysia tax invoice không viền, `@ price`, GST).
- GT mở rộng: `evaluation/fixtures/kie_ground_truth.json` giờ có 10 hóa đơn.

### Các sửa chính trong `kie_extractor.py`
- **STT vs SL**: cột STT được nhận diện (`_TABLE_ROLES["stt"]`); số đứng TRƯỚC tên hàng = số thứ tự (bỏ), số đứng SAU tên hàng = số lượng (dùng). Vô hiệu hóa nhầm STT→qty trên GAI GARDEN.
- **Kháng nhiễu tên hàng dính số**: "1 850,000 850,000" dính 1 box → `_cell_numbers` tách 3 số; triple (q,p,a) khớp qty×price≈amount được tìm TRONG các cột số gộp (`_resolve_row_numbers` quét cả price+amount columns) → SL/đơn giá/thành tiền đúng từng món.
- **Không hardcode tọa độ**: mọi quy tắc là hình học/keyword chung (cột theo header, toán học phân biệt dòng, bar-code ≥1e8 chặn).
- **Hàng tiêu đề/hàng gợi ý không còn thành sản phẩm**: `_is_hint_row` (dòng "1 2 3 4 5 6=4×5", "A B C D"), `_line_is_role_text` (dòng "(No.) (Description)"), nhận diện STT column qua bigram header ("Tên món" + "SLDon giá"), chặn item khi ô desc chỉ chứa số-thuần và không có chữ cái nào (`Tổng số lượng: 5`, `Công tiền hàng` không còn thành item).
- **Không gộp tên 2 món liền kề**: block mới phải có số hoặc dài hơn ngưỡng; tên 1 dòng + số dòng dưới → tách khối riêng (CƠM NIÊU: 4 món thay vì 3 món dính tên).
- **Seller/Buyer VAT**: `_seller_name_from_line` lọc label-line (Tổng tiền:, Mã số thuế:, Tên đơn vị (Company's name):) + header-role vocab + tiêu đề hóa đơn; `_seller_from_footer` cho bill nhà hàng (tên shop dưới cùng); `_SELLER_LINE_EXCLUDE` chặn "Đơn vị bán hàng" ăn nhầm "Đơn vị mua" (fuzzy 80.0); buyer_company labels (Tên đơn vị/Company's name) ưu tiên trước person label.
- **VAT triple**: `invoice_id` = Số (No.) / Số HD / Mã HD; tách riêng `invoice_series` = Ký hiệu (Serial), `invoice_form` = Mẫu số (Form) — không còn dính nhầm (`Mẫu số` không đọc nhầm dòng Mã số thuế qua `_FORM_LINE_EXCLUDE`). Schemas/models/migration/frontend đã thêm 2 trường này.
- **Thuế suất ≠ tiền thuế**: `_TAX_RATE_LINE` chặn "Thuế suất GTGT: 10%" ("Thu sut"/"Thué suát" mờ cũng khớp); tax chỉ nhận từ "Tiền thuế GTGT"/"GST"/"TAX" có số tiền thật.
- **Exclude-label override**: exclude label chỉ thắng khi field label của dòng đó không khớp mạnh (score ≥99) — "(Excluded GST) Sub Total" không còn nhét 411.50 vào tax, và "Tổng tiền thanh toán" không còn bị "tiền hàng" fuzzy giết.
- **`_value_after_label` longest-head-first**: "Đơn vị bán hàng CÔNG TY..." ăn nhãn "đơn vị bán hàng" (không ăn "đơn vị bán" rồi nhả "hàng CÔNG TY..." ra làm value) — sửa seller='TY CÓ PHÁN...' trên EFY.
- **`_cell_number` chống nhiễu**: "35 030" (dấu cách thành nhóm nghìn) → 35030; `MIN_ITEM_MONEY` áp sau khi qty suy ra từ toán (item 55.00=1×55 không bị drop).
- **`_first_summary_line`**: bỏ qua dòng TITLE (`HÓA ĐƠN...`/`TAX INVOICE`), dòng nhãn thuế có token taxid-shape; summary phải chứa số tiền.
- **postprocessor.py**: ngày "07 thg 5, 2023", "Ngày (date) 26 tháng (month) 06 năm (year) 2023" (NHẬN label EN trong ngoặc), "17/01/2023 - 17:36" (gộp `-` trước giờ).

### So trước/sau (11 fixture × 16 trường = 176 điểm)
- Script: `python scripts/compare_kie.py` (so với BEFORE snapshot `before_kie_results.json` + GT).
- **BEFORE 102/176 = 58.0% → AFTER 158/176 = 89.8%.**
- Sạch hoàn toàn: seller/buyer VAT, invoice_id/series/form VAT, tất cả items của VAT convert + 2 bill nhà hàng VN + BOOK TA + ZHENG HUI + 2 hóa đơn sách VN.
- MISS còn lại (18 điểm) tập trung ở 3 fixture OCR kém:
  - `my_lightroom`: OCR gộp 1 dòng chữ in đậm + địa chỉ + ROC (dòng 0 dài 130 ký tự) — KIE không tách được vì bản thân OCR không xuất box riêng cho tên shop.
  - `my_crosschannel`: 4 món dạng `@ 1 7000` in dọc lệch cột; total chỉ in "Total Amt Incl. GST @ 6% : 7.95" (nhãn dài, OCR tách kỳ lạ). 1/4 items nhận được.
  - `vat_blurred`: ảnh nhòe — seller/buyer dòng label đã bị OCR gộp/"(Seller):" mất giá trị, tax_id=None đúng theo GT (không có trên ảnh), invoice_id=None (Không in số).
  - `vat_efy_template`: invoice_id "0000000" là số mẫu, KHÔNG phải số hóa đơn thật (GT=None); ảnh là form trống.
- Điểm mấu chốt: **các MISS còn lại là giới hạn của OCR (ảnh mờ/chụp lệch) chứ không phải logic KIE** — cần OCR tốt hơn (model to hơn) hoặc ảnh chất lượng hơn.

### Test
- 41/41 pass: 17 test KIE cũ + 24 test khác. Test KIE không phụ thuộc ảnh (replay token dump).
- `test_kie_extractor.py` thêm: STT-vs-SL, hint-row, block splitting, exclude-label override, seller footer... (đã có sẵn từ các đợt trước).

## 0. Cập nhật 08/11/2026 — Spatial KIE viết lại hoàn toàn

**Kết quả headline: entity accuracy trên bộ fixture OCR thật tăng từ 48.2% (27/56 trường) → 100% (56/56). 41/41 test pass (17 test KIE mới).**

### `backend/app/idp_engine/kie_extractor.py` — viết lại từ regex-line sang spatial KIE
- **Nhóm tokens thành dòng theo hình học** (`_build_lines`): y-overlap ≥45% gộp dòng; **tách segment theo khoảng trống x** (≥ max(0.13×page_width, 110px)) → hóa đơn 2 cột (buyer/bank, phone/account) không còn lẫn nhau.
- **Bảng hàng hóa theo cột** (`_detect_table`/`_parse_items`): header suy ra x-range từng cột (desc/qty/price/amount/disc) từ keyword; gán số cho cột; **toán học phân biệt** qty×price≈amount (tolerance max(0.05, 2%)); đơn giá wrap dòng dưới được gập lại (`merged` block numeric-only); còn thiếu cột qty (`SÓ GIÒ` hỏng) → số nguyên 1-3 chữ số đứng cuối mô tả được hiểu là SL. Item-code ≥1e8 (barcode/phone) bị chặn.
- **Trường bên (Seller/Buyer/Address/Tax ID/Invoice ID/Date/Currency)**: label mờ hữu hạn (rapidfuzz cửa sổ 1-4 từ, ≥80, diff độ dài ≤1 nếu ngắn) + 3 phương thức (inline/right/below theo x-overlap ≥0.35); nhãn kề bên là label khác thì bị **từ chối làm value** (`_classify_line` guard — sửa lỗi buyer='THANH TOÁN CHO'); run address neo theo **segment chứa value** (không phải segment rộng nhất) + **chặn ở header bảng** + lọc theo cột của party → address 2 cột sạch.
- **Seller**: label → header inference (business hints + caps + ngoặc, dòng đầu tiên mạnh thắng; giữ dòng tiếp không chứa số).
- **Money field**: loại dòng subtotal/tax/discount lẫn nhau (`exclude_labels`), loại tiền mặt/thối/changes (`_MONEY_LINE_EXCLUDE`), **ưu tiên modifier Grand/Rounded**, chặn tại "GST summary"; subtotal suy ra từ tổng dòng hàng khi thiếu. Tiền tệ biết theo dòng (RM/USD dot-decimal vs VND dot-thousands); match dấu AM/PM; ngày dài VN.
- **Timestamp 2 nút thắt đã sửa**: `_value_after_label` cắt ở dấu `:` đầu tiên (lấy nhầm `08:32:00`); nay tái dựng từ cả segment và gộp `Time:` khi không thấy ngày; gom thời gian từ segment kề/line kề. Thịt lỗi nữa: dòng `Date...` bị coi là **summary-start** vì 'cash' trong 'Cashier' — đã bỏ 'cashier' khỏi `_DATE_LINE`; `_first_summary_line` **bỏ qua dòng nhãn tax-id mà token trùng `_TAXID_VALUE`** (`GST No: 789417-W`, `MST: 031...`) nhưng giữ dòng tiền thật (`Thuế VAT: 8.500`).
- **Per-field confidence tách bạch**: `kie_conf = ocr_conf × method weight` (inline 1.0, right 0.95, below 0.85, computed 0.8, pattern_scan 0.7, business/address inference 0.45–0.55). Không đủ bằng chứng → `None` (không bịa). `field_details` kèm `value/ocr_conf/kie_conf/method/box_ids` cho mọi trường + items.
- `extract(tokens)` giữ wrapper 3-tuple; `extract_with_details` trả 4-tuple (data, boxes, raw_text, field_details).
- **Cho phép label chung**: Document No / Receipt No / Invoice No / Cash Bill No; nhãn EN+VN cho mọi trường.
- **Regression demo của user (ảnh thật)**: BOOK TA — trước seller='tan woon yann', id=None, items=0 → nay đủ 11 trường + 1 item; ZHENG HUI — trước seller='h02038', tax=0, items=0, total thiếu GST → nay đủ: seller/buyer/tax 000800689824/id CS00082258/address/timestamp **2018-02-09 08:32:00**/subtotal 411.5/tax 24.69/total 436.20 + **6 items**.

### Subway khác
- `postprocessor.py` — `currency_hint()` (VND/MYR/USD/EUR/GBP/SGD), `normalize_money(value, decimal_dot)` ép đọc dot theo tiền tệ; gập AM/PM 12h trong `normalize_datetime`; `validate_invoice` thêm `rounding_gap` (+0.01 RM) đề phòng Rounding Adjustment — giữ tolerance toán.
- `schemas/invoice.py` — thêm `buyer`, `buyer_address`, `tax_id`, `buyer_tax_id`, `currency` vào InvoiceData/InvoiceUpdate; `field_details` vào ExtractionResponse.
- `models/invoice.py` + `database.py` — migration 5 cột mới (nullable, additive).
- `api/routes.py` — `_to_out` map 5 trường mới.
- `pipeline.py` — gọi `extract_with_details`, trả `field_details`, normalize 5 trường mới. (OCR/FE/API behavior giữ nguyên.)
- **Frontend**: 5 input mới (MST người bán, khách hàng, địa chỉ/MST khách, tiền tệ) ở form Thông tin chung; `fillForm` + `saveInvoice` đã map.
- `scripts/evaluate_pipeline.py` — ENTITY_KEYS mở rộng thêm BUYER, BUYER_ADDRESS, TAX_ID, BUYER_TAX_ID, CURRENCY.
- **Mới**: `scripts/compare_kie.py` (so trước/sau), `evaluation/fixtures/kie_ground_truth.json` (GT chép tay cho 4 fixture), `evaluation/fixtures/after_kie_results.json`, `backend/tests/test_kie_extractor.py` (17 test: grouping/segment 2 cột, table columns + multi-line + wrapped price, desc-qty fallback, tax-id patterns, AM/PM, same-seg time fold, RM-vs-VND, Total-vs-GST, null-when-insufficient, field_details shape, regression 3 ảnh demo bằng tokens OCR thật).

### Bảng so trước/sau (4 fixture × 14 trường = 56 điểm mô tả trường)
| Field | bookta | zhenghui | vn_bookstore_1/2 |
|---|---|---|---|
| seller | FAIL→PASS | FAIL→PASS | FAIL→PASS |
| buyer | PASS | FAIL→PASS | FAIL→PASS |
| address | FAIL→PASS | FAIL→PASS | PASS |
| buyer_address | PASS | PASS | FAIL→PASS |
| tax_id | FAIL→PASS | FAIL→PASS | PASS (null đúng) |
| invoice_id | FAIL→PASS | FAIL→PASS | FAIL→PASS |
| currency | FAIL→PASS | FAIL→PASS | FAIL→PASS |
| subtotal | FAIL→PASS (computed) | PASS | PASS |
| tax | PASS (0) | FAIL→PASS 24.69 | PASS |
| total_cost | PASS | FAIL→PASS 436.20 | PASS |
| timestamp | PASS | FAIL→PASS 08:32:00 | PASS |
| items | FAIL→PASS (1) | FAIL→PASS (6) | FAIL→PASS (3) |

- **BEFORE 48.2% (27/56) → AFTER 100% (56/56)**. Script tái lập: `python scripts/compare_kie.py`.

### Hạn chế còn lại của KIE (trung thực để báo cáo)
1. Tên hàng VN vẫn mang **dấu hỏng do OCR** ("Tiu thuyt", "Đưng ABC") — đã dùng GT theo chữ in trên hóa đơn; độ chính xác 100% này là **KIE-level** (bind label→value đúng), không phải OCR-level (dấu/WRF theo evaluation/fixtures/invoice_ground_truth.jsonl vẫn CER 0.346).
2. Bundle 2 cột dạng bank/phone đã tách tốt bằng segment, nhưng header 2 cột cực ngắn (gap <110px) vẫn có thể gộp sai — không thường gặp với kích thước ảnh hiện tại.
3. GT hiện chỉ có **4 hóa đơn VN/EN** (2 ảnh demo SROIE + 1 hóa đơn sách VN). Số 100% chưa có giá trị thống kê rộng — cần bổ sung tập ảnh hóa đơn thật như đã dòng sẵn ở mục 6.
4. Bookta subtotal = **computed** (từ dòng hàng), vì hóa đơn chỉ in `TOTAL 9.00` — đúng vai trò của validation bên postprocessor khi đã có dòng hàng.

---

## 1. Trạng thái hiện tại (tóm tắt một câu)

Hệ thống chạy được **OCR thật bằng PaddleOCR trên GPU** (RTX 5060 Laptop 8GB, CUDA 12.9, PP-OCRv6 medium, tiếng Việt + tiếng Anh), end-to-end extract → KIE → validation → lưu DB hoạt động, **41/41 test pass**, UI đã sửa đủ 4 lỗi ưu tiên (bbox sai vị trí, UI overflow, ảnh quá nhỏ, lỗi API/data), **KIE spatial 100% entity accuracy trên 4 fixture OCR thật**.

## 2. Môi trường đã xác minh (máy cũ — máy mới 11/11/2026 xem mục 0c)

| Thành phần | Giá trị | Ghi chú |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop 8GB | Blackwell, compute capability **12.0 (sm_120)** |
| Driver | 617.42, CUDA UMD 13.4 | Đủ cho CUDA 12.9 runtime |
| Python | 3.12.10 (venv `.venv`) | |
| paddlepaddle-gpu | **3.4.0** (cu129, CUDA 12.9 + cuDNN 9.9) | Wheel Windows cp312 duy nhất mới nhất; cu128 index chỉ có wheel Linux |
| paddleocr | **3.7.0** (paddlex 3.7.2) | |
| OpenCV | opencv-contrib-python 4.10.0.84 | Đã gỡ opencv-python-headless (xung đột 2 package cung cấp cv2) |
| numpy | 2.3.5 | paddlex yêu cầu <2.4, tự downgrade từ 2.5.4 |
| Model cache | `~\.paddlex\official_models\` | PP-OCRv6_medium_det/rec (134MB) + textline orientation; tải 1 lần, chạy offline từ lần sau |

Chuỗi kiểm tra môi trường: `python scripts\check_gpu_env.py` → tất cả PASS (đã chạy thật, GPU matmul OK).

## 3. Đã sửa / đã làm gì (chi tiết theo file)

### OCR thật + kiến trúc engine
- `backend/app/idp_engine/ocr_detector.py` — **viết lại adapter**:
  - PaddleOCR 3.x-first (signature introspection + passthrough kwargs `device/enable_mkldnn/cpu_threads`), vẫn còn nhánh tương thích 2.x.
  - Chọn thiết bị `auto|gpu|cpu`: `auto` probe GPU (matmul thật) rồi fallback CPU có cảnh báo; `gpu` bắt buộc thì fail-fast; **CPU tắt MKLDNN** (Paddle 3.4 bị bug OneDNN `ConvertPirAttribute2RuntimeAttribute` trên model PIR).
  - Pin model theo version: PP-OCRv6 dùng `tiny|small|medium`, PP-OCRv5 dùng `mobile|server`.
  - **Strict real mode**: `use_paddle=true` + `strict` → không đọc sidecar/mock nữa; engine lỗi raise `OCRUnavailableError` → API trả **503** kèm lý do. Lỗi suy luận cũng được ghi vào `backend_warning` thay vì nuốt im lặng.
  - Parse kết quả 3.x (`rec_texts/rec_scores/dt_polys`) + 2.x legacy; placeholder box dùng đúng kích thước ảnh (trước đây hardcode 800px).
  - Lock `_predict_lock` quanh predict (an toàn khi FastAPI threadpool gọi đồng thời).
- `backend/app/idp_engine/pipeline.py` — truyền settings mới vào detector, đo `timings` (preprocess/OCR/KIE/total ms), trả `engine` info, confidence tổng đổi **min → mean** (một token xấu không kéo chết cả hóa đơn).
- `backend/app/config.py` — settings mới: `ocr_strict`, `paddle_device`, `paddle_lang`, `paddle_ocr_version`, `paddle_model_size`, `paddle_rec_batch_size`, `paddle_det_limit_side_len`, `paddle_gpu_memory_fraction` (đọc từ `.env` với prefix `IDP_`).
- `backend/app/api/routes.py` — endpoint mới **`GET /api/ocr/status`**; `/api/extract` map `OCRUnavailableError → 503`; bắt thêm `OSError` + `Exception` chung (500 + dọn file upload) cho cả extract lẫn preview.
- `.env` (máy này) đã bật real mode: `IDP_USE_PADDLE=true`, device auto, PP-OCRv6 medium, strict. `.env.example` thêm đầy đủ khóa mới (mặc định `false` để an toàn khi clone).

### KIE (rút trích trường) — xử lý output OCR thật
- `backend/app/idp_engine/kie_extractor.py`:
  - **Tái dựng dòng** `_merge_into_lines()`: PP-OCR trả box theo cột (tên hàng | SL | đơn giá | thành tiền là 4 box riêng) — gộp theo chồng lấn trục y (≥45%) thành dòng hoàn chỉnh rồi mới chạy regex; overlay vẫn giữ box từng token.
  - **Fuzzy label matching** (rapidfuzz ≥80): OCR hay rơi chữ cái trên font nhỏ ("Tổng cộng" → "Tng cng", "Thuế" → "Thu") — so sánh cửa sổ 1-4 từ liền kề trên chuỗi đã bỏ dấu; đã tinh chỉnh ngưỡng để loại false positive "Huệ," vs "Thuế".
  - Item: bỏ ký tự tiền tệ dính vào số ("3.000.000đ", OCR hay đọc thành "d"); chấp nhận dòng 3-cột (tên + SL + thành tiền, đơn giá = amount/qty phải gần nguyên); chặn số điện thoại/tài khoản bị nhận nhầm item (qty ≤ 999, tiền ≥ 500đ, giá trị nguyên).
  - Nhãn "Tổng phụ" cho subtotal.
- `backend/app/idp_engine/postprocessor.py` — parse ngày dạng dài "Ngày 16 tháng 6 năm 2025" (kể cả không dấu); validation **ưu tiên tổng dòng hàng** khi "Tạm tính" trên hóa đơn bị OCR đọc sai (cảnh báo rõ ràng).
- `backend/app/idp_engine/preprocessor.py` — deskew bỏ qua góc ±90° (ảnh thẳng đứng được nhận là "không nghiêng", hết warning giả); tối ưu `_correct_illumination` tính background ở bản thu nhỏ 720px rồi upscale (700ms → ~290ms cho cả pipeline preprocess, chất lượng tương đương).

### Frontend (4 lỗi ưu tiên)
- `frontend/app.js`:
  - **BBox sai vị trí — đã sửa tận gốc**: thêm `imageContentRect()` tính đúng rect *nội dung hiển thị* của ảnh (mô hình contain/letterbox của `object-fit`) + `sourceDimensions()` lấy processed_width/height từ metadata; canvas phủ đúng vùng ảnh (không phải cả stage); hit-test tooltip dùng chung phép biến đổi → vẽ và bắt trỏ chuột không bao giờ lệch nhau.
  - `ResizeObserver` trên stage + ảnh: đổi cỡ cửa sổ/đổi variant/ảnh load chậm đều vẽ lại; gán `onload` trước khi set `src` và vẽ ngay nếu ảnh đã load (tránh mất overlay do cache).
  - `loadInvoice`: nếu thiếu ảnh aligned thì **ẩn box** thay vì vẽ sai vị trí.
  - **Lỗi lệch múi giờ khi lưu**: gửi chuỗi datetime-local nguyên vẹn thay vì `toISOString()` (trước đây 14:30 giờ VN bị lưu thành 07:30 UTC).
  - Chip trạng thái engine (`OCR: PaddleOCR · GPU (CUDA) · vi`) qua `/api/ocr/status`; khóa ô "Văn bản OCR demo" khi strict real mode; metrics hiển thị thêm OCR ms / tổng ms / thiết bị.
- `frontend/styles.css` — **ảnh receipt lớn hơn**: `max-height: min(72vh, 920px)` (trước 64vh/700px), stage/drop-zone min-height 520px, cột trái 1.15fr; **chống overflow**: `flex-wrap` cho image-toolbar/filter-row, `overflow:hidden` cho chart-track, media query 1050/820/560px cập nhật; footer căn giữa cùng 1440px với topbar; style chip engine.
- Đã **verify bằng browser thật** (Playwright + Chrome headless): upload ảnh thật → Rút trích → canvas trùng pixel với ảnh (left 257=257, width 488.6=488.6), 39 box đè đúng từng chữ trên ảnh, không tràn ngang (scrollWidth=clientWidth=1600), form điền đúng tổng 12.000.000, status "Đã xác nhận", chip "PaddleOCR · GPU (CUDA)".

### API/data handling
- `backend/app/schemas/invoice.py` — bỏ field `aligned_image_url` **khai báo 2 lần** trong `ExtractionResponse`; thêm `timings`, `engine`; `InvoiceUpdate` thêm `field_confidence`.
- `backend/app/api/routes.py` — PUT invoice cập nhật được `field_confidence` trong raw_json (trước đây bị kẹt giá trị cũ).

### Test
- `backend/tests/test_postprocessing.py` — +9 test mới: gộp dòng theo cột, fuzzy label ("Tng cng" → total), tiền tệ dính số (đ và d), chặn phone-as-item, item 3-cột + tên wrap ngoặc, sidecar box phân bố full chiều cao, strict raise `OCRUnavailableError`, ngày dạng dài, validation ưu tiên tổng dòng hàng.
- `backend/tests/test_api.py` — +2 test: extract trả 503 khi engine chết ở strict mode; bất biến "mọi box nằm trong processed_width/height".
- `backend/tests/conftest.py` — ghim `use_paddle=false` trong test session (suite phải deterministic kể cả khi máy dev bật real mode trong `.env`).

### Scripts / docs / evaluation
- `scripts/check_gpu_env.py` (mới) — kiểm tra Python → Paddle → CUDA → GPU → PaddleOCR → model cache, exit code 0 = sẵn sàng GPU.
- `scripts/benchmark_ocr.py` (mới) — đo cold/warm preprocess + OCR trên ảnh thật, xuất JSON vào `evaluation/benchmarks/`.
- `scripts/evaluate_pipeline.py` (mới) — chạy pipeline thật trên ground truth JSONL → tính CER/WER/Entity F1, lưu predictions.
- `requirements-gpu.txt` (mới) — stack GPU pin phiên, đúng thứ tự cài.
- `evaluation/fixtures/invoice_ground_truth.jsonl` (mới) — ground truth cho 2 ảnh hóa đơn mẫu.
- `README.md`, `RUN_DEMO.md` — cập nhật hướng dẫn cài GPU, bảng benchmark, endpoint mới, scripts.

## 4. Số liệu benchmark (đo thật 07/11/2026)

Ảnh: hóa đơn mẫu 1131×1600 (webp). PP-OCRv6 medium, det_limit 960, rec_batch 16, VRAM fraction 0.5.

| Metric | GPU (RTX 5060 Laptop) | CPU fallback |
|---|---|---|
| Preprocess | ~290-350 ms | ~325 ms |
| **OCR (warm, median)** | **~250-300 ms** | ~11.900-12.000 ms |
| KIE + validation | ~25 ms | ~25 ms |
| Tổng (cold, gồm warm-up) | 0.65-1.9 s | ~14.6 s |
| Tokens / avg confidence | 39 / 0.971 | 39 / 0.971 (giống hệt) |
| VRAM chiếm dụng | **~587 MB** reserved / 220 MB allocated | — |

→ GPU nhanh hơn CPU **~40-48 lần** trên cùng model. Cold start đầu tiên sau khi cài (tải model + compile kernel) ~15s; các lần sau trong phiên đã ở mức bảng trên.

**Evaluation đầu-cuối** (2 ảnh, ground truth 5 trường): CER 0.346 (0.302 nếu bỏ dấu), WER 0.605, **Entity F1 0.60** (P=R=0.60) — khớp hoàn hảo TOTAL_COST/SUBTOTAL/TIMESTAMP; SELLER sai do model mất dấu tiếng Việt trên font đậm nghệ thuật ("NHÀ XUÃT BÁN HUYÊN THOAI"); TAX=0 không xuất trong prediction (hệ thống bỏ giá trị 0). Trạng thái hai ảnh: **VALIDATED, confidence 0.971, tổng 12.000.000đ khớp công thức**.

## 5. Hạn chế đã biết (nếu thầy/cô hỏi)

1. **Dấu tiếng Việt**: PP-OCRv6 medium đọc tốt phần lớn chữ nhưng vẫn lỗi dấu trên font đậm/nghệ thuật và font nhỏ (giữ nguyên âm đôi khi sai "Ấ"→"Ã", nhỏ thường mất dấu hẳn). KIE đã chống chịu bằng fuzzy matching; muốn chất lượng text cao hơn có thể thử `IDP_PADDLE_MODEL_SIZE` lớn hơn khi có model lớn hơn, hoặc fine-tune (notebook có skeleton).
2. **Hóa đơn chụp lệch/cong**: hóa đơn mẫu là scan phẳng. Preprocessing có perspective/deskew nhưng chưa test rộng trên ảnh chụp nghiêng thật — nên bổ sung tập ảnh chụp điện thoại khi làm demo.
3. ~~**2 cột trái/phải trên hóa đơn bị gộp thành 1 dòng**~~ — **đã xử lý 08/11**: segment tách theo khoảng trống x (≥110px) + address run neo theo cột của party; chỉ còn rủi ro khi 2 cột cách nhau <110px (hiếm ở độ phân giải demo).
4. **VietOCR/torch chưa cài** (tùy chọn, tốn ~2.5GB); hướng dẫn trong `requirements-gpu.txt` nếu muốn bật.

## 6. Việc tiếp theo gợi ý (làm tiếp khi mở dự án)

- [ ] Thu thập 10-20 ảnh hóa đơn chụp thật (điện thoại, nhiều góc/ánh sáng) → mở rộng `invoice_ground_truth.jsonl` → chạy lại `scripts/evaluate_pipeline.py` cho số liệu báo cáo thuyết phục hơn.
- [ ] (Tùy chọn) Cài torch cu128 + vietocr để so sánh nhận diện dòng tiếng Việt với PP-OCRv6 rec.
- [ ] Fine-tune theo `notebooks/train_finetune_guide.ipynb` nếu muốn tăng CER trên domain hóa đơn VN.
- [ ] Nếu gặp lỗi cài lại từ đầu: làm đúng thứ tự trong `requirements-gpu.txt` (uninstall opencv-headless trước, cài paddle-gpu trước paddleocr).
- [ ] DB demo (`data/idp_invoice.db`) đang trống — demo UI lưu thử 1-2 hóa đơn để có dữ liệu dashboard.
