# TÀI LIỆU MÔ TẢ HỆ THỐNG — PHỤC VỤ VIẾT BÁO CÁO ĐỒ ÁN

**Tên hệ thống:** Vietnamese Invoice IDP — Hệ thống rút trích thông tin hóa đơn tiếng Việt từ ảnh bằng OCR và Vision-Language Model.

> Tài liệu này tổng hợp toàn bộ thông tin kỹ thuật của dự án, sắp xếp theo đúng form báo cáo 5 chương (kèm % dung lượng gợi ý) để bạn triển khai trực tiếp. Mỗi mục ghi rõ nội dung cần viết + dữ liệu có thật của hệ thống.

---

## BẢN ĐỒ NỘI DUNG THEO FORM BÁO CÁO

| Chương | Tỷ lệ | Dữ liệu trong file này | Diagram cần vẽ |
|---|---|---|---|
| C1: Giới thiệu | 10–15% | Mục A | — |
| C2: Cơ sở lý thuyết | 15–20% | Mục B | Sơ đồ pipeline IDP chung, kiến trúc 2-stage OCR→KIE, cấu trúc Qwen2.5-VL (giản lược) |
| C3: Phân tích & Thiết kế | 35–40% | Mục C | Use Case, ERD, 4 Sequence Diagram, sơ đồ kiến trúc component, sơ đồ UI layout |
| C4: Hiện thực & Đánh giá | 20–25% | Mục D | Ảnh chụp giao diện, bảng Test Cases, bảng benchmark |
| C5: Kết luận | 5–10% | Mục E | — |

---

# A. CHƯƠNG 1 — GIỚI THIỆU (10–15%)

## A.1. Đặt vấn đề (gợi ý cách viết)

Nêu bối cảnh: kế toán/doanh nghiệp nhỏ nhận hóa đơn dưới dạng **ảnh chụp/screenshot** (Zalo, email, giấy chụp bằng điện thoại). Nhập tay tốn thời gian, dễ sai (nhầm số tiền, mã thuế, trùng hóa đơn).

Dữ kiện làm nổi bật vấn đề (nêu trong báo cáo):
- Hóa đơn giấy/ảnh thường **nghiêng, thiếu sáng, có bóng đổ** → OCR thường xuyên sai nếu không xử lý ảnh trước.
- Định dạng hóa đơn Việt Nam đặc thù: tiền dùng dấu chấm ngăn cách nghìn ("93.500"), ngày dạng "Ngày 16 tháng 6 năm 2025", mã số thuế 10–13 chữ số → các parser quốc tế xử lý sai.
- Cần kiểm tra tính nhất quán: `Sum(line items) + thuế − chiết khấu = tổng cộng` — việc này con người nhập tay hầu như không kiểm tra nổi.

## A.2. Mục tiêu đề tài

Mục tiêu tổng quát: xây dựng hệ thống IDP rút trích dữ liệu có cấu trúc (structured data) từ ảnh hóa đơn tiếng Việt, có kiểm định tự động và con người giám sát (human-in-the-loop).

Mục tiêu cụ thể (viết thành bullet, mỗi ý là một mục tiêu đã đạt được trong hệ thống):
1. Xây dựng pipeline xử lý ảnh: chuẩn hóa, phát hiện tờ giấy, hiệu chỉnh nghiêng/perspective, tăng tương phản.
2. Tích hợp OCR tiếng Việt chạy GPU cục bộ (PaddleOCR) — không phụ thuộc dịch vụ cloud.
3. Xây dựng mô-đun KIE (Key Information Extraction) gán nhãn vùng chữ thành các trường hóa đơn (người bán, MST, tổng tiền, line items...).
4. Xây dựng 3 chiến lược rút trích: OCR+KIE, VLM-only, Hybrid (kết hợp + reconciliation) — so sánh hiệu năng bằng benchmark.
5. Chuẩn hóa dữ liệu Việt Nam (tiền tệ, ngày tháng) và kiểm tra logic tự động bằng 19 quy tắc validation.
6. Xây dựng giao diện review human-in-the-loop: hiển thị bounding box, cho sửa dữ liệu, lưu lịch sử hiệu chỉnh.
7. Đánh giá định lượng bằng CER, WER, Field Accuracy, Entity F1 trên tập hóa đơn thật.

## A.3. Phạm vi nghiên cứu

**Trong phạm vi (in-scope):**
- Ảnh hóa đơn JPG/PNG/WEBP/BMP/TIFF, ≤ 12 MB, ≤ 3000px cạnh dài (giới hạn cấu hình `IDP_MAX_UPLOAD_BYTES`, `IDP_MAX_IMAGE_DIMENSION`).
- Hóa đơn tiếng Việt chính (kèm thử nghiệm một số layout tiếng Anh/Malaysia từ bộ SROIE).
- Rút trích: thông tin header (người bán/người mua/MST/địa chỉ), tổng tiền thuế chiết khấu, và line items (tên hàng, số lượng, đơn giá, thành tiền).
- Chạy hoàn toàn cục bộ (offline) trên GPU NVIDIA cá nhân; không gửi dữ liệu ra ngoài.
- Đánh giá trên tập held-out gồm 11 hóa đơn thật chia 6 nhóm.

**Ngoài phạm vi (out-of-scope) — ghi rõ để tránh bị hỏi vặn:**
- Chưa có xác thực người dùng (authentication/authorization) — hệ thống dùng nội bộ/demo.
- Chưa hỗ trợ e-invoice XML/PDF điện tử có chữ ký số.
- Chưa chạy phân tán/multi-worker (SQLite, chạy 1 máy).
- Mô hình chưa fine-tune riêng cho hóa đơn VN (dùng model pretrained sẵn, có notebook hướng dẫn fine-tune để phát triển sau).

## A.4. Đối tượng sử dụng

- Kế toán/van phòng: nhập liệu hóa đơn, review và xác minh kết quả.
- Người phát triển: cấu hình engine, chạy benchmark, xem dashboard chất lượng.

---

# B. CHƯƠNG 2 — CƠ SỞ LÝ THUYẾT (15–20%)

Viết theo cấu trúc: khái niệm chung → từng công nghệ → thuật toán riêng của đề tài → thước đo đánh giá.

## B.1. Khái niệm IDP (Intelligent Document Processing)

- Định nghĩa IDP: chuỗi xử lý tài liệu phi cấu trúc → dữ liệu có cấu trúc.
- Pipeline chuẩn: **Preprocess → OCR → KIE → Postprocess/Validation** (vẽ sơ đồ khối, trùng với kiến trúc hệ thống ở C3).
- Giải thích 2 giai đoạn của OCR truyền thống: **Text Detection** (tìm bounding box vùng chữ, ví dụ thuật toán DB/DBNet mà PaddleOCR dùng) và **Text Recognition** (đọc chữ trong từng box, mô hình CRNN/SVTR).

## B.2. Công nghệ sử dụng (mỗi công nghệ 1 tiểu mục ngắn)

| Thành phần | Công nghệ | Phiên bản | Vai trò |
|---|---|---|---|
| Ngôn ngữ | Python | 3.12 | Backend + engine + script |
| Web framework | FastAPI | (xem .venv) | REST API, tự sinh Swagger/OpenAPI |
| ORM | SQLAlchemy 2.x (Mapped, mapped_column) | — | Định nghĩa bảng, truy vấn |
| Database | SQLite (mặc định), thay được MySQL/PostgreSQL qua `IDP_DATABASE_URL` | — | Lưu hóa đơn |
| OCR | PaddleOCR + PaddlePaddle-GPU | 3.7.0 / 3.4.0 (CUDA 12.9) | Detect + nhận dạng chữ vi/en, model PP-OCRv6 medium |
| VLM | Qwen2.5-VL-3B-Instruct, quantize 4-bit | transformers 4.57.6, bitsandbytes 0.50.2, torch 2.8.0+cu128 | Đọc hiểu ảnh trực tiếp, xuất JSON cấu trúc |
| Frontend | HTML/CSS/JavaScript thuần (không framework) | — | UI review, canvas overlay bbox |
| Dashboard | Streamlit | 1.67.0 | Dashboard benchmark |
| Kiểm thử | pytest (backend), Playwright (UI E2E) | — | 76 + 30 test case tự động |

## B.3. Thuật toán / kỹ thuật áp dụng

1. **Xử lý ảnh tiền xử lý** (dùng cho mục 2.3.1):
   - Đọc EXIF xoay đúng chiều; chuẩn hóa màu/alpha; giới hạn kích thước.
   - **Phát hiện tờ giấy bằng contour tứ giác** → **phép biến đổi phối cảnh (perspective transform)** về ảnh thẳng đứng.
   - **Deskew**: ước lượng và xoay bỏ góc nghiêng.
   - **Khử bóng/ánh sáng không đều** (illumination correction), **denoise**, **CLAHE** (Contrast Limited Adaptive Histogram Equalization — cân bằng histogram cục bộ tăng tương phản), **unsharp mask** (làm nét), **adaptive/Otsu threshold** (nhị phân hóa).
   - Đo **chỉ số chất lượng ảnh** đầu ra (được trả về từ API preview).
2. **Spatial KIE — trích xuất thông tin theo hình học** (dùng cho mục 2.3.2): sau OCR có danh sách token (text + tọa độ box + confidence). Thuật toán: nhóm token theo hình học (cùng dòng/khối), tách segment và cột, gán cặp **label–value** (ví dụ "Tổng cộng:" → số bên phải), phân tích vùng summary và bảng line items. Kết quả: các trường dữ liệu + box ID để hiển thị.
3. **Vision-Language Model** (dùng cho mục 2.3.3): Qwen2.5-VL nhận ảnh + prompt, xuất **JSON có schema ràng buộc** (Pydantic `InvoiceData`). JSON sai/hỏng bị từ chối, không đoán mò. **Quantization 4-bit** (bitsandbytes) giúp model 3B chạy trong ~2,8 GB VRAM.
4. **Hybrid + Quality Gate + Reconciliation** (dùng cho mục 2.3.4):
   - Chạy OCR+KIE trước; chỉ gọi VLM khi **thiếu trường quan trọng** (`seller`, `total_cost`, `timestamp`), **confidence < 0.75** hoặc **validation lỗi** (cấu hình `IDP_HYBRID_CRITICAL_FIELDS`, `IDP_HYBRID_MIN_KIE_CONFIDENCE`).
   - Nguyên tắc **KIE-first**: giá trị KIE tin cậy được giữ nguyên; VLM chỉ điền trường thiếu, kèm bằng chứng (evidence); xung đột không rõ ràng → chuyển `NEEDS_REVIEW`.
   - Quy tắc "khối tiền tự mâu thuẫn": nếu khối tiền KIE không cân (`|subtotal + tax − discount + rounding − total| > 1%`) thì chấp nhận tổng của VLM và đánh dấu conflict unresolved → vẫn cần người review.
5. **Design pattern: Strategy Pattern** — chuyển giữa 3 pipeline bằng biến môi trường/query `mode` mà không đổi code gọi API.
6. **Kiến trúc 2 tiến trình**: Paddle (cuDNN 9.9) và torch (cuDNN 9.10) **không chung process được trên Windows** → VLM chạy worker subprocess ở venv riêng `.venv-vlm`, hai bên giao tiếp **JSON qua stdin/stdout**, model giữ resident giữa các lần gọi.

## B.4. Thước đo đánh giá (bắt buộc có trong Chương 2 để dùng ở Chương 4)

| Chỉ số | Ý nghĩa |
|---|---|
| **CER** (Character Error Rate) | Tỷ lệ ký tự sai giữa OCR và ground truth |
| **WER** (Word Error Rate) | Tỷ lệ từ sai |
| **Field Accuracy** | Số trường rút trích đúng / tổng số trường cần trích |
| **Exact Match** | Tỷ lệ hóa đơn mà TẤT CẢ các trường đều đúng |
| **Entity Precision / Recall / F1** | Độ chính xác/độ phủ trên các thực thể (dạng JSONL) |
| **Latency (median)** | Thời gian xử lý trung vị mỗi ảnh |
| **VRAM đỉnh** | Bộ nhớ GPU tối đa sử dụng |
| **VLM trigger rate** | Tỷ lệ ảnh phải gọi VLM fallback (chỉ với Hybrid) |

---

# C. CHƯƠNG 3 — PHÂN TÍCH & THIẾT KẾ (35–40%) ⭐ chương trọng tâm

## C.1. Yêu cầu hệ thống (viết trước khi vẽ Use Case)

**Yêu cầu chức năng (FR)** — mỗi FR nên map về 1 use case:
- FR1: Upload ảnh hóa đơn (kéo-thả hoặc chọn file); xem preview ảnh gốc/tăng cường/nhị phân.
- FR2: Rút trích dữ liệu tự động theo 4 chế độ: `heuristic` (demo offline), `ocr_kie`, `hybrid`, `vlm`.
- FR3: Hiển thị kết quả kèm bounding box trên ảnh; cho phép zoom 100–400% và pan.
- FR4: Hiển thị nguồn (provenance) từng trường: do KIE hay VLM trả về, lý do fallback, xung đột.
- FR5: Cho phép con người sửa dữ liệu (header + line items); lưu snapshot kết quả AI gốc và lịch sử hiệu chỉnh.
- FR6: Đánh trạng thái review: `NEEDS_REVIEW` / `VERIFIED` / `REJECTED` (có ghi chú, có cơ chế override kèm lý do).
- FR7: Tự động kiểm tra hợp lệ bằng 19 quy tắc validation (mục C.7).
- FR8: Dò trùng lặp hóa đơn theo SHA-256 file và heuristic (người bán + mã + ngày + tổng tiền).
- FR9: Thống kê KPI chi tiêu theo thời gian/người bán/tháng.
- FR10: Xuất dữ liệu CSV (UTF-8 BOM) và XLSX.

**Yêu cầu phi chức năng (NFR):**
- Hiệu năng: OCR+KIE xử lý 1 ảnh ~0,9 giây (median 879 ms trên GPU); tối đa 12 MB/ảnh.
- Độ chính xác: VLM-only đạt field accuracy 80,6% (mục D.5).
- Bảo mật dữ liệu: chạy cục bộ, không gửi ảnh ra ngoài; chống path traversal ở endpoint ảnh; chống spreadsheet formula injection khi export.
- Khả dụng: tự fallback GPU→CPU khi GPU lỗi; engine lỗi trả lỗi rõ ràng, không bịa kết quả (strict mode).
- Dễ mở rộng: đổi database bằng 1 biến cấu hình; đổi pipeline bằng Strategy Pattern.

## C.2. Use Case Diagram (vẽ + bảng mô tả)

**Actor chính:** Người dùng (Kế toán). **Actor phụ:** (không có hệ thống ngoài — VLM/OCR là thành phần nội bộ).

Danh sách use case:
| Mã | Use case | FR liên quan | Mức độ ưu tiên |
|---|---|---|---|
| UC1 | Upload ảnh hóa đơn | FR1 | Cao |
| UC2 | Xem preview tiền xử lý ảnh | FR1 | Trung bình |
| UC3 | Rút trích dữ liệu (chọn chế độ) | FR2 | Cao |
| UC4 | Xem kết quả kèm bbox, provenance | FR3, FR4 | Cao |
| UC5 | Hiệu chỉnh dữ liệu hóa đơn | FR5 | Cao |
| UC6 | Xác minh / từ chối (review) | FR6 | Cao |
| UC7 | Xem cảnh báo validation | FR7 | Cao |
| UC8 | Dò hóa đơn trùng lặp | FR8 | Trung bình |
| UC9 | Xem thống kê KPI | FR9 | Trung bình |
| UC10 | Xuất CSV/XLSX | FR10 | Trung bình |

Mẫu bảng mô tả 1 use case (bạn nên mô tả đủ UC3, UC5, UC6; các UC khác mô tả ngắn):

> **UC3 — Rút trích dữ liệu hóa đơn**
> - Tác giả: Người dùng. | Tiền điều kiện: đã upload ảnh hợp lệ.
> - Luồng chính: 1) Người dùng chọn chế độ `heuristic/ocr_kie/hybrid/vlm`; 2) Hệ thống tiền xử lý ảnh; 3) OCR + KIE (hoặc VLM, hoặc Hybrid tùy chế độ); 4) Chuẩn hóa + validation; 5) Trả kết quả kèm boxes, field_details, issues, timings; 6) Nếu Hybrid cần VLM → gọi worker cục bộ → reconcile → revalidate.
> - Luồng thay thế: 4a. Engine OCR chưa sẵn sàng (real mode) → trả lỗi 503 rõ ràng; 5a. Có hóa đơn trùng → trả danh sách candidates kèm kết quả.
> - Hậu điều kiện: kết quả hiển thị trên UI, chưa lưu DB cho đến khi người dùng lưu (hoặc API create riêng).

## C.3. Kiến trúc hệ thống (sơ đồ component + luồng dữ liệu)

Sơ đồ tổng thể (vẽ lại bằng draw.io/Visio):

```text
┌───────────────────────────── Frontend (HTML/CSS/JS) ─────────────────────────────┐
│  Upload & drag-drop │ Split-screen review (canvas bbox, zoom/pan) │ Form sửa     │
│  Field provenance   │ Review actions (VERIFIED/REJECTED)          │ KPI, Export  │
└──────────────────────────────────────┬───────────────────────────────────────────┘
                                       │ REST API (JSON)
┌──────────────────────────────────────▼───────────────────────────────────────────┐
│                     Backend FastAPI (backend/app/api/routes.py — 15 route)       │
│  preprocess/preview │ extract │ invoices CRUD │ review/validate │ stats │ export  │
├───────────────────────────────────────────────────────────────────────────────────┤
│  SQLAlchemy ORM  ──►  SQLite (mặc định) / MySQL / PostgreSQL qua IDP_DATABASE_URL │
├───────────────────────────────────────────────────────────────────────────────────┤
│                       IDP ENGINE (backend/app/idp_engine/)                        │
│                                                                                   │
│  Strategy Pattern — chọn 1 trong 3 pipeline:                                     │
│  ┌ heuristic / ocr_kie ─┐  ┌──── hybrid ────┐  ┌────── vlm ──────┐               │
│  │ Preprocess → OCR →   │  │ OCR/KIE →      │  │ Preprocess →    │               │
│  │ Spatial KIE → Post   │→ │ quality gate → │  │ VLM structured  │               │
│  │ → Validation         │  │ VLM (nếu cần)→ │  │ JSON → Validation│              │
│  └──────────────────────┘  │ reconcile      │  └─────────────────┘               │
│                            └────────────────┘                                     │
│  Các mô-đun: preprocessor │ ocr_detector │ kie_extractor │ postprocessor │        │
│              hybrid │ vlm_extractor │ vlm_worker + local_vlm (subprocess)         │
└──────────────────────────────────┬────────────────────────────────────────────────┘
                                   │ JSON qua stdin/stdout (venv riêng .venv-vlm)
                    ┌──────────────▼───────────────────┐
                    │ VLM worker: Qwen2.5-VL-3B 4-bit  │  (torch + transformers +
                    │ giữ resident giữa các lần gọi    │   bitsandbytes)
                    └──────────────────────────────────┘
```

Vẽ thêm 1 hình "phân lớp": Frontend → API → Service (IDP engine) → Persistence (SQLAlchemy/SQLite) + tiến trình phụ VLM worker.

## C.4. Sequence Diagram (vẽ 4 luồng dưới đây — mỗi luồng 1 hình)

**SD1 — Rút trích OCR+KIE (`POST /api/extract`, mode=ocr_kie):**
1. UI → API: upload file + mode
2. API → Preprocessor: EXIF/perspective/deskew/CLAHE... → ảnh aligned + processed + binary + quality metrics
3. API → OcrDetector: PaddleOCR GPU detect + recognize → tokens[{text, box, conf}]
4. API → KieExtractor: nhóm hình học, gán label–value → InvoiceData + field_details + box IDs
5. API → Postprocessor: chuẩn hóa tiền/ngày VN, math validation, confidence → validation_issues
6. API → UI: invoice + status + confidence + boxes + issues + timings
7. UI: vẽ bbox lên canvas, điền form

**SD2 — Hybrid (mode=hybrid):** như SD1 đến bước 5, rồi:
6. API → HybridQualityGate: kiểm tra trường thiếu trong {seller, total_cost, timestamp}, conf < 0.75, hoặc có validation lỗi?
7. (nếu cần) API → VlmWorker (subprocess, JSON stdin/stdout): gửi ảnh + prompt → JSON InvoiceData
8. API → Reconcile: KIE-first — giữ giá trị KIE mạnh; điền trường thiếu từ VLM; xung đột → NEEDS_REVIEW; quy tắc khối tiền tự mâu thuẫn → nhận tổng VLM
9. API → Postprocessor: revalidate → trả kết quả kèm provenance (nguồn từng trường)

**SD3 — Lưu và review hóa đơn (human-in-the-loop):**
1. UI → API `POST /api/invoices`: tạo bản ghi (duplicate → 409, override phải kèm reason)
2. DB: INSERT invoices + invoice_items (cascade), snapshot `original_prediction`, `raw_json`
3. UI → API `PUT /api/invoices/{id}`: sửa trường → lưu `correction_history` (append-only)
4. UI → API `POST /api/invoices/{id}/review`: đặt VERIFIED/REJECTED + ghi chú; `reviewed_at` được ghi

**SD4 — Xuất / thống kê:**
1. UI → API `GET /api/stats?days=month` → KPI, tổng chi, thuế, số cần review, nhóm theo seller/tháng
2. UI → API `GET /api/export?format=xlsx` → file XLSX (freeze header, chống formula injection)

## C.5. Thiết kế Database (ERD + bảng mô tả)

**ERD gồm 2 thực thể, quan hệ 1–N:**

```text
┌──────────────────────────── invoices ────────────────────────────┐
│ PK  id: INTEGER                                                  │
│     invoice_id: STRING(128) [index]      -- số hóa đơn           │
│     invoice_series / invoice_form        -- ký hiệu / mẫu số     │
│     seller: STRING(255) [index]          -- người bán            │
│     buyer: STRING(255) [index]                                   │
│     address / buyer_address: TEXT                                │
│     tax_id / buyer_tax_id: STRING(64) [index] -- MST             │
│     currency: STRING(8)                                          │
│     timestamp: DATETIME [index]          -- ngày phát hành       │
│     subtotal, tax, discount, total_cost: FLOAT                   │
│     discount_rate, tax_rate: FLOAT | tax_included: BOOL          │
│     rounding: FLOAT                                              │
│     field_presence: JSON        -- trường nào có thật/không      │
│     file_hash: STRING(64) [index]       -- SHA-256 dò trùng      │
│     status: STRING(32) [index]  -- NEEDS_REVIEW/VERIFIED/REJECTED│
│     confidence: FLOAT                                            │
│     strategy: STRING(64)        -- mode đã dùng                 │
│     source_image / aligned_image_url / processed_image_url /     │
│       binary_image_url / original_filename: STRING               │
│     raw_json: JSON             -- output AI + overlay + provenance│
│     preprocessing_json: JSON                                     │
│     original_prediction: JSON  -- snapshot bản nháp AI (bất biến)│
│     correction_history: JSON   -- append-only lịch sử sửa        │
│     validation_issues: JSON                                      │
│     validation_override: BOOL + _reason: TEXT                    │
│     duplicate_override: BOOL + _reason: TEXT                     │
│     reviewed_at, created_at, updated_at: DATETIME                │
└───────────────┬───────────────────────────────────────────────────┘
                │ 1
                │ invoice_pk (FK, ON DELETE CASCADE)
                │ N
┌───────────────▼────────────── invoice_items ─────────────────────┐
│ PK  id: INTEGER                                                  │
│ FK  invoice_pk: INTEGER → invoices.id                            │
│     line_no: INTEGER                    -- thứ tự dòng           │
│     name: STRING(255)                   -- tên hàng hóa          │
│     quantity: FLOAT                     -- số lượng              │
│     unit_price: FLOAT                   -- đơn giá               │
│     amount: FLOAT                       -- thành tiền            │
│     confidence: FLOAT                                            │
│     bbox: JSON                          -- tọa độ box            │
│     field_presence: JSON                                         │
└───────────────────────────────────────────────────────────────────┘
```

Điểm thiết kế đáng viết (thể hiện tư duy):
- Quan hệ `invoices 1 — N invoice_items`, xóa cascade.
- **AI output bất biến**: `original_prediction` giữ nguyên bản nháp AI; mọi sửa của người dùng vào dữ liệu chính + ghi dòng mới vào `correction_history` → phục vụ đo sai lệch người/AI và truy vết.
- `file_hash` (SHA-256) + heuristic metadata để **dò trùng lặp**.
- `status` + cơ chế **override có lý do** (validation/duplicate) — bắt buộc người dùng nêu lý do khi bỏ qua cảnh báo.
- Ưu điểm đơn giản: SQLite 1 file; hạn chế cần nêu ở C.5 cuối: tiền đang lưu `Float` (production nên `Decimal`), migration additive thủ công (production nên dùng Alembic).

## C.6. Thiết kế API (16 endpoint)

| Nhóm | Method & Endpoint | Chức năng |
|---|---|---|
| Hệ thống | `GET /health` | Trạng thái app, pipeline_mode, cờ engine |
| Hệ thống | `GET /api/ocr/status` | Backend OCR (sidecar/paddleocr), device (gpu/cpu), sẵn sàng VLM |
| Tiền xử lý | `POST /api/preprocess/preview` | Trả 3 ảnh: original/enhanced/binary + chất lượng ảnh |
| Rút trích | `POST /api/extract` | Upload + rút trích theo `mode` |
| Ảnh | `GET /api/uploads/{filename}` | Phục vụ ảnh upload (chặn path traversal) |
| CRUD | `GET /api/invoices` | Danh sách (skip/limit/search) |
| CRUD | `POST /api/invoices` | Tạo từ kết quả trích (409 nếu trùng) |
| CRUD | `GET/PUT/DELETE /api/invoices/{id}` | Xem / sửa + revalidate / xóa |
| Review | `POST /api/invoices/{id}/review` | VERIFIED / REJECTED / NEEDS_REVIEW |
| Review | `POST /api/invoices/{id}/validate` | Chạy lại validation, hỗ trợ override |
| Review | `GET /api/invoices/{id}/duplicates` | Dò trùng SHA-256 + heuristic |
| Review | `GET /api/invoices/{id}/review-history` | Lịch sử hiệu chỉnh append-only |
| Dashboard | `GET /api/stats?days=...` | KPI, chi tiêu, nhóm theo seller/tháng |
| Export | `GET /api/export?format=csv\|xlsx` | Tải dữ liệu |

Mã lỗi chuẩn: `413` (quá giới hạn), `415` (định dạng không hỗ trợ), `422` (ảnh hỏng/option sai), `409` (trùng), `503` (OCR/VLM chưa sẵn sàng ở real mode).

## C.7. Thiết kế bộ quy tắc Validation (19 mã lỗi, 4 mức severity)

Nhóm theo mức: `info / warning / error / critical`. Danh sách đầy đủ (`ValidationIssue.code`):

| Nhóm | Mã lỗi |
|---|---|
| Thiếu dữ liệu | `missing_required`, `missing_subtotal`, `missing_total`, `missing_items` |
| Sai định dạng | `future_date`, `invalid_tax_id` |
| Giá trị âm | `negative_quantity`, `negative_unit_price`, `negative_amount`, `negative_tax`, `negative_discount` |
| Toán học | `line_math_mismatch`, `subtotal_mismatch`, `discount_rate_mismatch`, `tax_inclusive_mismatch`, `discount_exceeds_subtotal`, `total_mismatch` |
| Chất lượng | `low_confidence` (ngưỡng 0.85 — `IDP_REVIEW_CONFIDENCE_THRESHOLD`), `incomplete_line` |

Công thức kiểm tra tổng: `subtotal + tax − discount + rounding = total_cost`; mỗi dòng: `quantity × unit_price = amount`.

## C.8. Thiết kế giao diện (vẽ wireframe)

Workspace dạng **split-screen**:
- Bên trái: ảnh hóa đơn + canvas overlay vẽ bounding box (tọa độ pixel của ảnh processed), zoom 100–400%, pan; dùng `ResizeObserver` + `imageContentRect()` giữ overlay khớp khi letterbox/resize/zoom. Tab preview 3 bước tiền xử lý.
- Bên phải: form dữ liệu — header (người bán, MST, ngày, tổng...), bảng line items; badge provenance từng trường (KIE/VLM + lý do fallback + xung đột); vùng cảnh báo validation; nút review (VERIFIED/REJECTED), lưu, xóa, dò trùng, xem lịch sử.
- Thanh trên: KPI dashboard, export CSV/XLSX, chọn pipeline mode; light/dark theme, responsive.

## C.9. Cấu hình hệ thống (bảng biến môi trường — dùng cho phụ lục Chương 3 hoặc 4)

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `IDP_DATABASE_URL` | Chuỗi kết nối DB | `sqlite:///./data/idp_invoice.db` |
| `IDP_PIPELINE_MODE` | heuristic / ocr_kie / hybrid / vlm | `heuristic` |
| `IDP_VLM_PROVIDER` | mock / local / openai / gemini | `mock` |
| `IDP_VLM_LOCAL_MODEL` | Model VLM cục bộ | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `IDP_VLM_WORKER_PYTHON` | Python của venv VLM riêng | — |
| `IDP_VLM_MAX_PIXELS` / `IDP_VLM_MAX_NEW_TOKENS` / `IDP_VLM_KEEP_LOADED` | Giới hạn ảnh vào VLM / token ra / giữ model resident | 1.003.520 / 768 / true |
| `IDP_HYBRID_CRITICAL_FIELDS` | Trường bắt buộc trigger VLM | `seller,total_cost,timestamp` |
| `IDP_HYBRID_MIN_KIE_CONFIDENCE` | Ngưỡng conf để gọi VLM | 0.75 |
| `IDP_USE_PADDLE` / `IDP_OCR_STRICT` | Bật OCR thật / cấm sidecar mock | false / true |
| `IDP_PADDLE_DEVICE` | auto / gpu / cpu | auto |
| `IDP_PADDLE_LANG` / `IDP_PADDLE_OCR_VERSION` / `IDP_PADDLE_MODEL_SIZE` | vi / PP-OCRv6 / medium | |
| `IDP_PADDLE_REC_BATCH_SIZE` / `IDP_PADDLE_DET_LIMIT_SIDE_LEN` / `IDP_PADDLE_GPU_MEMORY_FRACTION` | Hiệu năng GPU | 16 / 960 / 0.5 |
| `IDP_MAX_UPLOAD_BYTES` / `IDP_MAX_IMAGE_DIMENSION` / `IDP_MAX_DECODED_PIXELS` | Giới hạn upload | 12.000.000 / 3000 / 40.000.000 |
| `IDP_REVIEW_CONFIDENCE_THRESHOLD` | Ngưỡng cảnh báo conf thấp | 0.85 |

---

# D. CHƯƠNG 4 — HIỆN THỰC & ĐÁNH GIÁ (20–25%)

## D.1. Môi trường triển khai (lập bảng)

- Hệ điều hành Windows 11; Python 3.12; GPU NVIDIA RTX 5060 Ti 16 GB (số liệu P9).
- `.venv` (API chính): PaddleOCR 3.7.0 (PP-OCRv6 medium) + PaddlePaddle-GPU 3.4.0 (CUDA 12.9).
- `.venv-vlm` (worker riêng): torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2, model Qwen2.5-VL-3B-Instruct 4-bit (~7 GB tải 1 lần).
- Chạy: `python -m uvicorn backend.app.main:app --reload --port 8000`; Swagger tại `/docs`.

## D.2. Cấu trúc thư mục source code (chụp/dán cây thư mục)

```text
backend/app/
  main.py, config.py, database.py
  api/routes.py          -- 15 route
  models/invoice.py      -- ORM Invoice, InvoiceItem
  schemas/invoice.py     -- Pydantic: InvoiceData, LineItem, Box, ValidationIssue...
  idp_engine/            -- preprocessor, ocr_detector, kie_extractor,
                            postprocessor, hybrid, vlm_extractor,
                            vlm_worker, local_vlm, pipeline
backend/tests/           -- 76 test backend
frontend/                -- index.html, app.js, styles.css
evaluation/              -- evaluate_metrics.py, benchmark_runner.py, heldout/ (11 ảnh + manifest)
scripts/                 -- check_gpu_env, benchmark_ocr, run_live_benchmark, run_ui_tests...
dashboard.py             -- Streamlit dashboard benchmark
docs/                    -- ARCHITECTURE, API, SETUP_WINDOWS, DEMO_GUIDE, P8_TEST_PLAN
```

Vai trò từng mô-đun engine (bảng 1 dòng/mô-đun):
| Mô-đun | Nhiệm vụ |
|---|---|
| `preprocessor.py` | EXIF, resize, contour/perspective, deskew, illumination, denoise, CLAHE, sharpen, binarize, quality metrics |
| `ocr_detector.py` | PaddleOCR lazy-import, chọn auto/gpu/cpu, strict real mode / sidecar offline |
| `kie_extractor.py` | Nhóm token theo hình học, tách segment/cột, gán label–value, parse summary + line items |
| `postprocessor.py` | Chuẩn hóa Unicode/tiền/ngày VN, math validation, confidence, severity |
| `hybrid.py` | Quality gate, gọi VLM fallback, KIE-first reconciliation, revalidate |
| `vlm_worker.py` / `local_vlm.py` | Subprocess venv riêng, JSON stdin/stdout, model resident |

## D.3. Ảnh chụp giao diện chính (danh sách cần chụp — mỗi ảnh 1 đoạn chú thích)

1. Màn hình upload (drag-drop) + chọn chế độ pipeline.
2. Kết quả preprocessing: ảnh original / enhanced / binary + chất lượng ảnh.
3. Màn review split-screen: bbox overlay trên ảnh + form bên phải.
4. Badge provenance nguồn trường (KIE/VLM) + xung đột NEEDS_REVIEW.
5. Cảnh báo validation hiển thị trên UI (ví dụ total_mismatch).
6. Sửa line item + lưu → lịch sử hiệu chỉnh.
7. Review action VERIFIED/REJECTED + ghi chú.
8. Dò trùng lặp (danh sách candidates, override kèm lý do).
9. Dashboard KPI + thống kê theo seller/tháng.
10. Export CSV/XLSX (file mở trong Excel).
11. Swagger `/docs` (chứng minh API tự sinh).
12. Streamlit dashboard benchmark (KPI so sánh 3 strategy).

## D.4. Test Cases kiểm thử

Nguồn có thật, đưa bảng rút gọn vào báo cáo:
- **76 test backend tự động (pytest, ~4 giây, 76/76 PASS)** — unit + API test.
- **30 test UI E2E tự động (Playwright, tự boot/tắt server + DB tạm, 30/30 PASS)**.
- Bộ bàn giao QA: `deliverables/p9_test_suite_handoff/` gồm CLI commands, manual checklist, screenshot, log.

Mẫu bảng Test Cases (chọn 8–12 dòng tiêu biểu):
| ID | Tên test | Loại | Kịch bản | Kết quả mong đợi | Kết quả |
|---|---|---|---|---|---|
| TC-B01 | Extract mode=ocr_kie ảnh hợp lệ | API | POST /api/extract | 200, có invoice + boxes + issues | PASS |
| TC-B02 | Extract ảnh hỏng | API | POST ảnh không decode được | 422 | PASS |
| TC-B03 | Real OCR chưa sẵn sàng | API | IDP_OCR_STRICT=true, Paddle off | 503, không fallback sidecar | PASS |
| TC-B04 | Tổng tiền không khớp | Unit | subtotal+tax ≠ total | issue `total_mismatch` severity error | PASS |
| TC-B05 | Ngày tương lai | Unit | timestamp > hôm nay | issue `future_date` | PASS |
| TC-B06 | MST sai định dạng | Unit | tax_id không hợp lệ | issue `invalid_tax_id` | PASS |
| TC-B07 | Tạo invoice trùng | API | POST trùng SHA-256 | 409; override=true + reason → tạo được | PASS |
| TC-B08 | Export XLSX chống formula injection | API | giá trị bắt đầu `=` | được prefix `'` an toàn | PASS |
| TC-B09 | Path traversal ở /api/uploads | Bảo mật | `..%2f..%2f` | từ chối, chỉ phục vụ file trong upload dir | PASS |
| TC-B10 | Sửa invoice lưu correction history | API | PUT thay total_cost | snapshot gốc giữ nguyên + history thêm dòng | PASS |
| TC-U01 | Upload drag-drop hiển thị bbox | E2E | Playwright | overlay khớp ảnh ở zoom 100–400% | PASS |
| TC-U02 | Sửa trường + lưu + review | E2E | Playwright | form cập nhật, status VERIFIED | PASS |

(Toàn bộ danh sách 76 test backend: chạy `pytest -v`; UI: `python scripts\run_ui_tests.py` — có thể đính kèm phụ lục.)

## D.5. Kết quả đánh giá định lượng (số liệu thật — P9, ngày 07/12/2026)

Live benchmark trên **11 hóa đơn held-out (6 nhóm)**, GPU thật, **không dùng mock/replay**:

| Chiến lược | Field-acc | Exact match | CER | WER | Latency (median) | VRAM đỉnh | VLM trigger |
|---|---|---|---|---|---|---|---|
| OCR + Spatial KIE | 64,4% (29/45) | 9,1% (1/11) | 0,142 | 0,163 | **879 ms** | — | n/a |
| VLM-only (n=9) | **80,6%** (29/36) | **44,4%** (4/9) | n/a | n/a | 51.966 ms | 2.805 MB | 100% |
| Hybrid (sau tinh chỉnh) | 71,1% (32/45) | 18,2% (2/11) | 0,142 | 0,163 | 50.428 ms | 2.805 MB | 81,8% (9/11) |

Nhận xét đưa vào báo cáo:
- VLM-only đọc tổng tiền đúng 100% nhưng **chậm ~59 lần** so với OCR+KIE.
- Hybrid sau khi bổ sung quy tắc "khối tiền tự mâu thuẫn thì cho VLM lấn": field-acc 64,4% → **71,1%**, exact 9,1% → 18,2%, đúng tổng tiền (`total-cost`) 63,6% → **90,9%** trên cùng 11 mẫu — nhưng vẫn chưa vượt VLM-only tổng thể.
- Benchmark P7 (replay token OCR thật, 11 fixture): field accuracy **89,09%**, Entity F1 **88,27%**; holdout 7 mẫu: 82,86% / 79,21% (ngày 27/11/2026).
- Kiểm thử tổng thể: **76/76 backend test PASS, 30/30 UI E2E PASS**.
- Lưu ý trung thực nên ghi: benchmark P7 là replay từ OCR token dump; P9 mới là live công bằng 3 chiến lược.

## D.6. Các bước chạy demo (kèm trong Chương 4 nếu cần)

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000   # backend + UI
# bật OCR GPU: set IDP_USE_PADDLE=true (+ IDP_OCR_STRICT=true)
# bật Hybrid:  set IDP_PIPELINE_MODE=hybrid, IDP_VLM_PROVIDER=local, IDP_VLM_WORKER_PYTHON=...
streamlit run dashboard.py                                                    # dashboard benchmark
pytest -q                                                                     # 76 test
python scripts\run_ui_tests.py                                                # 30 test E2E
```

Kịch bản demo chi tiết từng bước: xem `docs/DEMO_GUIDE.md` và `RUN_DEMO.md`.

---

# E. CHƯƠNG 5 — KẾT LUẬN (5–10%)

## E.1. Ưu điểm

1. Pipeline hoàn chỉnh end-to-end: tiền xử lý ảnh chuyên sâu → OCR GPU → KIE hình học → chuẩn hóa + 19 quy tắc validation → human-in-the-loop → lưu trữ + xuất dữ liệu.
2. Chạy **hoàn toàn cục bộ** trên GPU cá nhân — không phụ thuộc cloud/API key, phù hợp dữ liệu nội bộ.
3. 3 chiến lược rút trích so sánh được bằng benchmark định lượng (CER/WER/Field-acc/Entity F1/latency); Hybrid nâng tỷ lệ đúng tổng tiền lên 90,9%.
4. Thiết kế an toàn dữ liệu: AI output bất biến + correction history append-only; override phải kèm lý do; dò trùng SHA-256; chống path traversal và formula injection.
5. Chất lượng phần mềm có kiểm chứng: 76 test backend + 30 test UI tự động, tài liệu kiến trúc/API/setup/demo/test plan đầy đủ.

## E.2. Nhược điểm / giới hạn (nêu thẳng, trung thực)

1. **Chưa có authentication/authorization** — chỉ dùng nội bộ/demo.
2. Field accuracy của OCR+KIE chỉ 64,4% trên ảnh thật khó; phải dựa VLM (chậm ~59×: ~52 giây/ảnh) khi cần độ chính xác cao.
3. Tiền lưu kiểu `Float` — production cần `Decimal/Numeric`; migration SQLite additive thủ công, chưa versioned (cần Alembic).
4. `correction_history` lưu JSON trong bảng invoice — volume lớn cần tách bảng audit + gắn reviewer identity.
5. Trường do VLM điền có bằng chứng nhưng **chưa có tọa độ bbox** trên ảnh; CER/WER chỉ đo được khi ảnh có sẵn transcription (bộ SROIE).
6. SQLite đơn máy, chưa xử lý race condition duplicate ở nhiều worker.

## E.3. Hướng nâng cấp tiếp theo (đề xuất)

1. **Fine-tune model** cho hóa đơn Việt (có sẵn `notebooks/train_finetune_guide.ipynb`): fine-tune nhận dạng OCR hoặc KIE để giảm phụ thuộc VLM.
2. Áp dụng mô hình layout hiểu cấu trúc tài liệu (ví dụ dòng LayoutLM/LayoutXLM) cho KIE thay vì quy tắc hình học.
3. Nâng cấp hạ tầng: Alembic migration, Decimal tiền, tách bảng audit, chuyển PostgreSQL + xác thực JWT/OAuth khi triển khai thực tế.
4. Thêm bbox cho các trường VLM điền (yêu cầu VLM trả tọa độ hoặc matching ngược về token OCR).
5. Bổ sung e-invoice XML/PDF, hỗ trợ hàng loạt (batch upload), và báo cáo chất lượng theo thời gian từ correction history.

---

# PHỤ LỤC — TÀI LIỆU NỘI BỘ TRONG DỰ ÁN (tra cứu khi viết)

| File | Nội dung |
|---|---|
| `README.md` | Tổng quan dự án, kết quả P7/P8/P9 |
| `docs/ARCHITECTURE.md` | Kiến trúc, giới hạn thiết kế (nguồn mục C.3, E.2) |
| `docs/API.md` | Đầy đủ 16 endpoint + mã lỗi (nguồn C.6) |
| `docs/SETUP_WINDOWS.md` | Cài đặt Windows 11, venv OCR và venv VLM |
| `docs/DEMO_GUIDE.md` | Kịch bản demo từng bước |
| `docs/P8_TEST_PLAN.md` | Test plan + bảng test case tiếng Việt |
| `P9_FINAL_EVALUATION_REPORT.md` | Báo cáo đánh giá cuối (nguồn D.5) |
| `deliverables/p9_test_suite_handoff/` | Bộ QA: test, log, screenshot, checklist |
| `backend/app/models/invoice.py` | Định nghĩa 2 bảng (nguồn C.5) |
| `backend/app/schemas/invoice.py` | Schema InvoiceData, ValidationIssue |
| `.env.example` | Toàn bộ biến cấu hình (nguồn C.9) |
| `evaluation/evaluate_metrics.py` | Định nghĩa CER/WER/Entity P/R/F1 |
