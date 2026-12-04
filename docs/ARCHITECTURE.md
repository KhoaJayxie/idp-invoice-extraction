# Kiến trúc hệ thống

## Phạm vi

Vietnamese Invoice IDP V2 là hệ thống demo IDP cho hóa đơn tiếng Việt và một số layout tiếng Anh/Malaysia. Luồng chính là:

```text
Web UI → FastAPI → Preprocess → OCR → Spatial KIE → Validation
                                      └→ Hybrid quality gate → Local VLM worker (tùy chọn)
       ← ExtractionResponse ← lưu SQLite/MySQL/PostgreSQL tùy cấu hình
```

## Các lớp

### Frontend

- `frontend/index.html`: cấu trúc workspace review.
- `frontend/app.js`: upload/drag-drop, gọi API, form hiệu chỉnh, field provenance, review action, dashboard KPI và export links.
- `frontend/styles.css`: responsive layout, light/dark theme, image stage, canvas overlay, zoom 100–400% và pan.
- Bbox dùng tọa độ pixel của ảnh aligned/processed. `ResizeObserver` và `imageContentRect()` được dùng để giữ overlay khớp khi letterbox, resize hoặc zoom.

### API và persistence

- `backend/app/main.py`: khởi tạo FastAPI, static files và database.
- `backend/app/api/routes.py`: preprocess preview, extract, OCR status, CRUD invoice, duplicate detection, validation/review và CSV/XLSX export.
- `backend/app/models/invoice.py`: ORM `Invoice` và `InvoiceItem`.
- `backend/app/database.py`: tạo bảng và additive migration SQLite khi startup. Production nên thay bằng Alembic/versioned migrations.

### IDP engine

1. `preprocessor.py`: EXIF, resize, document contour/perspective, deskew, illumination, denoise, CLAHE, sharpen, binarize và image-quality metrics.
2. `ocr_detector.py`: PaddleOCR lazy import; chọn `auto|gpu|cpu`; strict real mode không dùng sidecar; offline mode dùng `.txt` cạnh ảnh.
3. `kie_extractor.py`: nhóm token theo hình học, tách segment/cột, gán label-value, parse summary và line items; trả field details + box IDs.
4. `postprocessor.py`: chuẩn hóa Unicode, tiền/ngày giờ, math validation, confidence và severity.
5. `hybrid.py`: quality gate, local VLM fallback và KIE-first reconciliation.
6. `vlm_worker.py`/`local_vlm.py`: worker subprocess ở venv riêng để tránh xung đột DLL CUDA Paddle/torch trên Windows.

## Strategy

| Mode | Luồng | Khi dùng |
|---|---|---|
| `heuristic` / `ocr_kie` | Preprocess → OCR/sidecar → Spatial KIE → validation | Mặc định, benchmark replay và demo offline |
| `hybrid` | OCR/KIE → quality gate → VLM local nếu cần → reconcile → revalidate | Ảnh xấu hoặc KIE thiếu trường |
| `vlm` | Preprocess → structured VLM JSON → validation | Khi đã cấu hình provider VLM |

## Tính đúng và an toàn dữ liệu

- Real mode (`IDP_USE_PADDLE=true`, `IDP_OCR_STRICT=true`) trả lỗi rõ ràng nếu OCR chưa sẵn sàng; không âm thầm đọc sidecar.
- VLM output phải parse được schema `InvoiceData`; JSON lỗi bị từ chối, không đoán.
- Hybrid không ghi đè KIE mạnh chỉ vì VLM bất đồng; xung đột chưa giải quyết chuyển `NEEDS_REVIEW`.
- File upload giới hạn kích thước, tên file được làm sạch và endpoint upload chỉ phục vụ file bên trong upload directory.
- Export chống spreadsheet formula injection bằng cách prefix `'` cho chuỗi bắt đầu bằng `=`, `+`, `-`, `@`.
- Chưa có authentication/authorization; chỉ dùng nội bộ/demo, không public trực tiếp.

## Giới hạn kiến trúc

- SQLite additive migration phù hợp demo một máy, chưa giải quyết migration versioning và race condition duplicate ở nhiều worker.
- Tiền trong ORM đang là `Float`; production nên dùng `Decimal/Numeric`.
- `correction_history` đang là JSON append-only trong invoice; volume lớn nên tách bảng audit và gắn reviewer identity.
- Bbox chỉ có cho token KIE. Trường do VLM điền có provenance/evidence nhưng chưa có tọa độ ảnh tương ứng.
