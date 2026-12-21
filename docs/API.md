# API reference

Base URL mặc định: `http://127.0.0.1:8000`.

Hệ thống có **16 endpoint** (15 route dưới `/api` + `GET /health`): system (2), extraction/preprocessing (2 + 1 phục vụ ảnh upload), invoice CRUD & review (8), dashboard/export (2).

## System

### `GET /health`

Trả trạng thái app và cờ `pipeline_mode`, `paddle_enabled`, `vietocr_enabled`.

### `GET /api/ocr/status`

Trả cấu hình OCR/VLM mà không warm-up model:

- `engine.backend`: `sidecar` hoặc `paddleocr`.
- `engine.device`: `n/a`, `pending`, `unavailable`, `cpu` hoặc `gpu`.
- `warning`: dependency/model warning nếu có.
- `vlm_available`, `vlm_unavailable_reason`: readiness probe rẻ, không load model.

## Extraction và preprocessing

### `POST /api/preprocess/preview`

Multipart:

- `file`: JPG/PNG/WEBP/BMP/TIFF.
- `options`: JSON tùy chọn `auto_perspective`, `deskew`, `illumination_correction`, `denoise`, `clahe`, `sharpen`, `binarize`, `max_dimension`.

Trả ba data URL (`original`, `enhanced`, `binary`) và metadata chất lượng ảnh.

### `POST /api/extract`

Multipart:

- `file`: ảnh hóa đơn.
- `mode`: `heuristic`, `ocr_kie`, `hybrid` hoặc `vlm`.
- `ocr_text`: chỉ dành cho offline sidecar demo.
- `preprocess_options`: JSON như preview.

Response gồm `invoice`, `status`, `confidence`, `boxes`, `field_details`, `validation_issues`, `math`, `preprocess`, `timings`, `engine`, provenance Hybrid và duplicate candidates.

Lỗi thường gặp:

- `413`: file/text vượt giới hạn.
- `415`: extension không được hỗ trợ.
- `422`: ảnh không decode được hoặc option không hợp lệ.
- `503`: real OCR/VLM chưa sẵn sàng.

### `GET /api/uploads/{filename}`

Phục vụ ảnh đã upload cho UI. Chỉ file nằm trong upload directory mới được trả (chặn path traversal); tên file được làm sạch trước khi ghi.

## Invoice CRUD và review

### `GET /api/invoices?skip=0&limit=100&search=...`

Liệt kê invoice, lọc theo seller hoặc invoice ID.

### `POST /api/invoices`

Tạo invoice từ `InvoiceData` + metadata extraction. Duplicate trả `409`; dùng `duplicate_override=true` kèm `duplicate_override_reason` nếu đã đối chiếu thủ công. Invoice có lỗi critical không được tạo ở trạng thái `VERIFIED/VALIDATED` nếu thiếu validation override có lý do.

### `GET /api/invoices/{id}` / `PUT /api/invoices/{id}` / `DELETE /api/invoices/{id}`

Đọc, hiệu chỉnh/revalidate, hoặc xóa invoice. PUT lưu snapshot correction history và giữ `original_prediction`.

### `POST /api/invoices/{id}/review`

Body:

```json
{
  "status": "VERIFIED",
  "note": "Đã đối chiếu bản gốc",
  "validation_override": false,
  "validation_override_reason": null
}
```

`status` cho review là `NEEDS_REVIEW`, `VERIFIED`, `REJECTED`. `VALIDATED` chỉ là giá trị tương thích dữ liệu cũ.

Hệ thống có **19 mã lỗi validation** ổn định (`ValidationIssue.code`) trong `validate_invoice`, phân theo severity `info/warning/error/critical`: `missing_required`, `future_date`, `invalid_tax_id`, `negative_quantity`, `negative_unit_price`, `negative_amount`, `line_math_mismatch`, `incomplete_line`, `subtotal_mismatch`, `missing_subtotal`, `discount_rate_mismatch`, `tax_inclusive_mismatch`, `negative_tax`, `negative_discount`, `discount_exceeds_subtotal`, `total_mismatch`, `missing_total`, `low_confidence`, `missing_items`.

### `POST /api/invoices/{id}/validate`

Chạy lại validation hiện tại; hỗ trợ validation override có reason.

### `GET /api/invoices/{id}/duplicates`

Dò các invoice trùng theo SHA-256 hoặc heuristic metadata seller/mã/ngày/tổng.

### `GET /api/invoices/{id}/review-history`

Trả correction/review history append-only.

## Dashboard và export

### `GET /api/stats?days=all|today|month|N`

Trả KPI, tổng chi tiêu, thuế, số invoice cần review/đã duyệt, nhóm theo seller/tháng.

### `GET /api/export?format=csv|xlsx`

Tải invoice đã lưu. CSV UTF-8 BOM; XLSX freeze header và có các trường validation, hash, thuế suất, rounding.

## Chạy API

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Swagger/OpenAPI: `http://127.0.0.1:8000/docs`.
