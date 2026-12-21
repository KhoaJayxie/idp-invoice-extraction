# P8 test plan và kết quả

> **Đã được P9 (07/12/2026) kế tiếp.** Tài liệu này giữ nguyên bản ghi lịch sử P8. Các cập nhật P9: backend **76/76 passed** (thêm 2 test reconciliation), **UI browser E2E 30/30 PASS** (đã có Playwright/Chromium — khắc phục 7 test flaky), **live benchmark 3 chế độ** trên 11 hóa đơn held-out trên GPU thật. Báo cáo và checklist nghiệm thu mới nhất: [P9_FINAL_EVALUATION_REPORT.md](../P9_FINAL_EVALUATION_REPORT.md) và [MANUAL_TEST_CHECKLIST.md](../deliverables/p9_test_suite_handoff/MANUAL_TEST_CHECKLIST.md). Các mục "Chưa chạy browser" và "74 passed" bên dưới phản ánh đúng trạng thái P8 tại thời điểm đó.

Ngày kiểm tra: 04/12/2026 trong workspace hiện tại. Các kết quả dưới đây chỉ ghi những gì đã chạy, không suy diễn thành benchmark GPU khi môi trường không có Paddle.

## Tóm tắt tự động

| Nhóm | Lệnh/phạm vi | Kết quả thực tế |
|---|---|---|
| Unit + integration | `python -m pytest -q` | **74 passed**, 1 warning deprecation từ FastAPI/Starlette `httpx` |
| Compile | `python -m compileall -q backend evaluation scripts dashboard.py` | Pass |
| Whitespace | `git diff --check` | Pass |
| Evaluation metrics | `python evaluation/evaluate_metrics.py evaluation/fixtures/sample_predictions.jsonl` | 1 sample; CER/WER 0; Entity P/R/F1 và macro F1 = 1.0 trên fixture mẫu |
| P7 holdout replay | `python scripts/benchmark_evaluation.py --split test --repeats 3 --strategies ocr_kie vlm hybrid` | OCR+KIE 7 mẫu: field accuracy **82.86%**, Entity F1 **79.21%**, exact match **14.29%**; VLM/Hybrid `unavailable` đúng provenance |
| Dashboard (smoke khởi động) | Streamlit 1.67.0, health + initial snapshot + filter smoke | `ready`, không exception; 5 KPI, strategy/category controls, dataframes/charts render |
| API offline smoke | extract sidecar → POST invoice → stats → duplicate → review → CSV/XLSX → delete | Pass; extract 200, create 201, review 200, delete 204 |
| GPU environment | `python scripts/check_gpu_env.py` trong `.venv` workspace | NVIDIA driver thấy RTX 5060 Ti 16GB; **Paddle import failed** trong venv này, nên không kết luận GPU OCR tại đây |
| Browser DOM/pixel E2E | Playwright/Chromium/Node | Chưa chạy trong workspace vì không có Node/Chromium/Playwright |

## Benchmark đã có trong repository

P7 artifacts trước P8 ghi nhận trên máy phát triển RTX 5060 Laptop 8GB:

- OCR warm khoảng 250–300 ms/ảnh, tổng cold khoảng 0.65–1.9 s theo [PROGRESS.md](../PROGRESS.md); đây là số liệu lịch sử đã ghi, không phải phép đo lại trong workspace này.
- Hybrid local VLM warm khoảng 18.8 s/ảnh, peak Qwen 4-bit khoảng 2805 MB; OCR và VLM chạy tuần tự.
- P7 token replay holdout 7 mẫu: OCR+KIE field accuracy 82.86%, Entity F1 79.21%. VLM/Hybrid chưa có image paths để chạy live công bằng.

## Automated test cases

| Mã TC | Tên kịch bản | Dữ liệu đầu vào | Các bước thực hiện | Kết quả mong đợi | Trạng thái thực tế |
|---|---|---|---|---|---|
| AT-01 | Preprocess preview | PNG synthetic | Gọi `POST /api/preprocess/preview` | 200, 3 data URL, metadata kích thước > 0 | PASS |
| AT-02 | Sidecar extraction | PNG + OCR text tiếng Việt | Gọi `/api/extract` với sidecar | Đọc invoice ID/total, boxes nằm trong bounds, status review | PASS |
| AT-03 | Strict OCR unavailable | PNG, mock pipeline raise `OCRUnavailableError` | Gọi `/api/extract` | 503, thông báo real mode, không giữ file tạm | PASS |
| AT-04 | OCR status không warm-up | Paddle bật nhưng module thiếu | Gọi `/api/ocr/status` | 200, `device=unavailable`, warning rõ ràng, không 500 | PASS (P8 regression) |
| AT-05 | Review audit | Invoice draft | POST → PUT sửa seller → review VERIFIED | Original prediction giữ nguyên, history có correction/review | PASS |
| AT-06 | Validation block | Tổng sai | PUT sai total → review VERIFIED | 422 nếu không override | PASS |
| AT-07 | Validation override | Invoice còn critical | Review với override + reason | VERIFIED và audit reason | PASS |
| AT-08 | Duplicate SHA/metadata | Hai payload cùng hash | POST lần hai | 409; override thiếu reason bị 422 | PASS |
| AT-09 | Duplicate endpoint | Invoice đã lưu | GET `/duplicates` | JSON danh sách candidate | PASS |
| AT-10 | Export | Invoice có items/validation | GET CSV và XLSX | 200, đúng content type, file có dữ liệu | PASS |
| AT-11 | Hybrid provenance | Sidecar + provider mock | Extract `mode=hybrid` | Strategy hybrid, sources/reasons/conflicts có schema | PASS |
| AT-12 | OCR alias | Sidecar | Extract `mode=ocr_kie` | Chạy heuristic 2-stage | PASS |
| AT-13 | KIE regression fixtures | 11 OCR token dumps thật | `pytest test_kie_extractor.py` và benchmark replay | Không regression các layout VN/EN/MYR đã khóa | PASS |
| AT-14 | Standalone metrics | `sample_predictions.jsonl` | Chạy `evaluate_metrics.py` | CER/WER/entity metrics đúng fixture | PASS |
| AT-15 | Dashboard initial render | `benchmark_test.json` | Khởi động Streamlit headless, POST `{}` | `ready`, KPI/charts/tables, không exception | PASS |
| AT-16 | Dashboard filter | Chọn strategy/category | Tương tác widget qua API Streamlit | Dashboard cập nhật không exception | Chưa hoàn tất: API Streamlit từ chối payload widget state trong phiên thử |

## Manual Web/Demo test cases

Các case dưới đây là checklist để người kiểm thử chạy lại trên trình duyệt thật; trạng thái “Chưa chạy” là trung thực vì workspace không có Chromium/Playwright.

| Mã TC | Tên kịch bản | Dữ liệu đầu vào | Các bước thực hiện | Kết quả mong đợi | Trạng thái thực tế |
|---|---|---|---|---|---|
| UI-01 | Mở workspace | API đang chạy | Mở `/` | Header, API online, dashboard và review panel hiển thị | Chưa chạy browser |
| UI-02 | Upload file hợp lệ | JPG/PNG/WEBP ≤12 MB | Chọn ảnh hoặc kéo thả | Preview ảnh xuất hiện, không mở file picker lần hai | Chưa chạy browser |
| UI-03 | Từ chối file sai loại | `.pdf` hoặc file >12 MB | Chọn file | Toast lỗi tiếng Việt, không gửi API | Chưa chạy browser |
| UI-04 | Preview preprocessing | Ảnh hóa đơn thật | Nhấn Xem xử lý ảnh, đổi 3 variant | Original/enhanced/binary đổi đúng, metrics cập nhật | Chưa chạy browser |
| UI-05 | Extract sidecar | Ảnh + `.txt` cùng stem | Nhập OCR demo, nhấn Rút trích | Form được điền, status NEEDS_REVIEW, validation hiển thị | Chưa chạy browser |
| UI-06 | Extract real GPU | Ảnh thật, Paddle GPU sẵn sàng | Chọn OCR+KIE, nhấn extract | Chip GPU, timings OCR/tổng, không dùng sidecar | Chưa chạy browser; GPU thiếu trong workspace |
| UI-07 | Bbox alignment | Response có boxes + aligned image | Resize cửa sổ, đổi variant | Bbox trùng token, không drift/overflow | Chưa chạy pixel E2E |
| UI-08 | Zoom/pan | Ảnh có boxes | Wheel/+ đến 400%, kéo, reset | Canvas và hit-test cùng tọa độ; reset về 100% | Chưa chạy pixel E2E |
| UI-09 | Field highlighting | Response có field_details | Click token, click field card, focus input | Form field và bbox liên kết highlight hai chiều | Chưa chạy browser |
| UI-10 | Sửa line item | Invoice có 2 items | Sửa qty/price/amount, thêm/xóa dòng | Math check cập nhật ngay, payload giữ line items | Chưa chạy browser |
| UI-11 | Lưu correction | Invoice extracted | Sửa seller → Lưu chỉnh sửa → refresh/open history | ID hiển thị, original prediction không đổi, history có correction | Chưa chạy browser; API tương ứng PASS |
| UI-12 | Chặn verify | Invoice total sai | Nhấn Xác minh | Toast/API lỗi validation, không chuyển VERIFIED | Chưa chạy browser; API PASS |
| UI-13 | Override verify | Invoice total sai nhưng có giấy gốc | Bật override, nhập reason, Xác minh | VERIFIED, warning/audit reason hiển thị | Chưa chạy browser; API PASS |
| UI-14 | Reject | Invoice bất hợp lệ | Nhấn Từ chối, nhập note | REJECTED và history có note | Chưa chạy browser; API smoke PASS |
| UI-15 | Duplicate override | Upload/tạo lại cùng invoice | Lưu lần hai, nhập duplicate reason | Error candidate trước; lưu được sau override | Chưa chạy browser; API PASS |
| UI-16 | Reopen persistence | Invoice đã lưu | Click history row sau refresh | Ảnh/form/status/history tải lại; thiếu aligned thì không vẽ bbox sai | Chưa chạy browser |
| UI-17 | Responsive 820px | Chrome device emulation | Resize 820/560px | Grid xếp dọc, toolbar wrap, không horizontal page overflow | Chưa chạy browser |
| UI-18 | Dark theme/accessibility | Browser light/dark/reduced motion | Toggle theme, keyboard tab, screen reader tree | Contrast usable, focus visible, labels/ARIA có nghĩa | Chưa chạy browser |
| UI-19 | Dashboard export | Có invoice lưu | Click CSV/XLSX | File tải đúng và mở được | API content smoke PASS; browser chưa chạy |
| UI-20 | Hybrid provenance | VLM worker đã preload | Chọn Hybrid, extract ảnh khó | Fallback reason, evidence, source/conflict hiển thị; VLM fail degrade an toàn | Chưa chạy live trong workspace |

## Cách chạy lại

```powershell
.\.venv\Scripts\Activate.ps1
$env:IDP_USE_PADDLE = "false"
python -m pytest -q
python -m compileall -q backend evaluation scripts dashboard.py
python scripts\benchmark_evaluation.py --split test --repeats 3 --strategies ocr_kie vlm hybrid
```
