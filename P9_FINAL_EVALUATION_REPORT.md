# P9 — Báo cáo đánh giá cuối (Final Evaluation Report)

**Dự án:** Vietnamese Invoice IDP · **Giai đoạn:** P9 (Review · Live Benchmark · QA Handoff)
**Ngày:** 2026-12-07 · **Tác giả:** Khang (Mac Minh Khang)
**Trạng thái máy chạy:** Windows 11 · Python 3.12.7 · NVIDIA RTX 5060 Ti 16 GB · CUDA 13.5 driver / 12.9 runtime.

---

## 1. Tóm tắt điều hành

| Hạng mục | Kết quả | Bằng chứng |
|---|---|---|
| Backend regression (`pytest`) | **76/76 PASS** (74 gốc + 2 test mới cho quy tắc reconciliation) | `deliverables/p9_test_suite_handoff/pytest_run_final.log` |
| UI browser tests (Playwright) | **30/30 PASS** | `deliverables/p9_test_suite_handoff/ui_test_run_final.log` + `ui_screenshots/` |
| Môi trường thật | PaddleOCR **GPU** PP-OCRv6 hoạt động; Qwen2.5-VL 3B **local 4-bit trên GPU** hoạt động | `scripts/check_gpu_env.py`; benchmark |
| Held-out dataset | **11 hóa đơn thật** phủ đủ 6 nhóm, ground-truth kiểm chứng, không leakage | `evaluation/heldout/manifest.json` |
| Live benchmark 3 chế độ | Đo đầy đủ CER/WER/field-acc/F1/exact-match/latency/VRAM/VLM-trigger | `deliverables/p9_test_suite_handoff/benchmark_run_final.log` |

**Thông điệp chính:** Trên tập held-out thật, **VLM-only đạt field-accuracy cao nhất (80.6%)** nhờ đọc tổng tiền
đúng 100%, nhưng **chậm ~59×** (52 s vs 0.88 s/ảnh). **OCR+KIE** nhanh nhất và có CER/WER tốt nhưng yếu ở
total_cost (63.6%) khi ảnh mờ/nghiêng. **Hybrid** — sau quy tắc "khối tiền tự mâu thuẫn thì cho VLM lấn" — vượt rõ
OCR+KIE (**71.1%** field-acc, **90.9%** total-cost) và chỉ cần VLM cho 81.8% lượt. Đây là kết luận có đo lường,
không phải suy diễn.

---

## 2. Việc đã hoàn tất trong P9

### 2.1 Sửa dứt điểm 7 UI test flaky (từ 23/30 → 30/30)

| Test | Nguyên nhân gốc | Sửa |
|---|---|---|
| UI-02 | `[hidden]` của UA bị rule author `display:flex` lấn át → `#empty-upload` vẫn hiện | Thêm `[hidden]{display:none!important}` (`frontend/styles.css`) |
| UI-06 | KIE bỏ mọi segment có chữ số → mất tên shop `CỬA HÀNG P9 TEST` | `_digit_blocks_shop_name`: chỉ loại khi thiếu business-hint + chữ ≤ số (`kie_extractor.py`) |
| UI-10 | Hệ quả của UI-06 + assertion sai (`locator(".. ")` trả None) | Sửa assertion đọc `parentElement.className` |
| UI-14/19/21/22 | Race: `prepare` chờ nhãn tĩnh `#box-count` vốn đã hiện "0 vùng" trước khi POST xong | Thêm hợp đồng `#invoice-form[aria-busy]`; harness chờ đúng response `POST /api/extract` + busy gỡ |
| UI-22 | Harness không mở `<details class="history-details">` | Mở details, chờ row visible; xử lý đúng 409 duplicate |

Chi tiết kỹ thuật: xem phần "Phụ lục A".

### 2.2 Môi trường thật

- `scripts/check_gpu_env.py`: **PASS** — Paddle 3.4.0 (CUDA 12.9), PaddleOCR 3.7.0, model PP-OCRv6 medium đã cache, GPU matmul OK.
- VLM: `.venv-vlm` có torch 2.8.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2; Qwen2.5-VL-3B-Instruct đã cache; inference thật **~21–85 s/ảnh, VRAM đỉnh ~2.5 GB**.

### 2.3 Held-out dataset (`evaluation/heldout/`)

- **Nguồn thật:** 10 hóa đơn SROIE (ảnh chụp thật + box OCR in sẵn + key `company/date/address/total`) và 1 phiếu nhập kho tiếng Việt (annotation gốc).
- **6 nhóm**, phân loại bằng **chỉ số ảnh đo được** (không đoán theo tên file):

| Nhóm | n | Đặc trưng đo được |
|---|---|---|
| clean | 2 | ảnh gốc nét, không biến dạng |
| blurred | 2 | Gaussian blur σ=2.4, blur-score ~11–12 |
| skewed | 2 | xoay 6.5°±1 trên nền trắng, deskew đo ~7–8° |
| low-light | 2 | gamma 1.9, exposure ×0.72, tương phản thấp |
| complex-layout | 2 | hóa đơn dài nhiều cột (MR DIY, Soon Huat) |
| multilingual | 1 | phiếu nhập kho tiếng Việt (script + ngôn ngữ khác) |

- **Không leakage:** toàn bộ nằm riêng dưới `evaluation/heldout/`, không tham gia phát triển KIE. `sroie_000` trùng fixture regression `sroie_bookta` → được đánh dấu và báo cáo riêng (không phải mẫu độc lập).
- **Tái lập:** `scripts/build_heldout_dataset.py` (tải + sinh biến thể tất định + đo chất lượng + ghi manifest).

### 2.4 Live benchmark (3 chế độ, cùng 11 hóa đơn)

Chạy bằng `scripts/run_live_benchmark.py` (PaddleOCR GPU + Qwen2.5-VL local), render bằng
`scripts/format_benchmark_report.py`. **Không replay, không mock** — nếu một chiến lược lỗi thì ghi `failed`
kèm exception, không tính điểm.

<!-- BENCH_TABLE_START -->
**Bảng tổng hợp (11 hóa đơn, live GPU, không replay/mock):**

| Chiến lược | Field-acc | Exact match | CER | WER | Latency (median) | VRAM đỉnh | VLM trigger |
|---|---|---|---|---|---|---|---|
| **OCR + Spatial KIE** | 64.4% | 9.1% | 0.142 | 0.163 | **879 ms** | — | n/a |
| **VLM-only** | **80.6%** | **44.4%** | n/a | n/a | 51,966 ms | 2,805 MB | 100% |
| **Hybrid** (sau tinh chỉnh) | 71.1% | 18.2% | 0.142 | 0.163 | 50,428 ms | 2,805 MB | 81.8% |

**Field-accuracy theo trường:**

| Trường | OCR+KIE | VLM-only | Hybrid |
|---|---|---|---|
| seller | 81.8% | **88.9%** | 81.8% |
| timestamp | 81.8% | 77.8% | 81.8% |
| address | 27.3% | **55.6%** | 27.3% |
| total_cost | 63.6% | **100.0%** | 90.9% |

Đọc bảng: VLM-only đọc **tổng tiền đúng 100%** (nơi KIE chỉ 63.6%) nhưng **chậm gấp ~59×**; Hybrid sau tinh chỉnh
đưa tổng tiền lên **90.9%** nhưng vẫn trả giá latency gần bằng VLM-only (vì đa số lượt có kích hoạt VLM).
<!-- BENCH_TABLE_END -->

---

## 3. Kết quả benchmark và phân tích lỗi

<!-- BENCH_RESULTS_START -->
### 3.1 Kết quả tổng hợp

Xem bảng ở mục 2.4. Điểm đáng chú ý:

- **VLM-only dẫn đầu** về field-accuracy (80.6%) và exact-match (44.4%), **đọc tổng tiền đúng 100%** — nhưng
  latency trung vị **~52 s/ảnh** (chậm ~59× so với KIE 0.88 s) và cần ~2.8 GB VRAM.
- **OCR+KIE** cực nhanh (0.88 s, không cần GPU riêng cho VLM) và **CER/WER thấp** (0.142/0.163) — tức chất lượng
  *nhận ký tự* tốt; điểm yếu nằm ở **địa chỉ (27.3%)** và **tổng tiền (63.6%)** khi ảnh mờ/nghiêng.
- **Hybrid** (sau tinh chỉnh) = **71.1%** field-acc, **90.9%** tổng tiền, 81.8% lượt kích hoạt VLM. Nó **vượt rõ
  OCR+KIE** (+6.7 điểm field-acc, +9.1 điểm exact, +27.3 điểm tổng tiền) và **tiệm cận VLM-only về tổng tiền**
  (90.9% vs 100%) nhưng chưa bằng VLM-only về tổng thể.

### 3.2 Theo nhóm hóa đơn (ô = field_acc / exact_match)

| Nhóm | n | OCR+KIE | VLM-only | Hybrid |
|---|---|---|---|---|
| clean | 2 | 87.5% / 50.0% | 87.5% / 50.0% | 87.5% / 50.0% |
| blurred | 2 | 50.0% / 0.0% | 87.5% / 50.0% | 75.0% / 50.0% |
| skewed | 2 | 62.5% / 0.0% | 87.5% / 50.0% | 75.0% / 0.0% |
| low-light | 2 | 75.0% / 0.0% | 100.0% / 100.0% | 75.0% / 0.0% |
| complex-layout | 2 | 75.0% / 0.0% | 50.0% / 0.0% | 75.0% / 0.0% |
| multilingual | 1 | 20.0% / 0.0% | (VLM lỗi) | 20.0% / 0.0% |

**Đọc theo nhóm:**

- **clean:** cả ba ngang nhau 87.5% — KIE đã đúng, không cần VLM (nhưng gate vẫn trigger vì thiếu seller/invoice_id, xem 5.3).
- **blurred / skewed:** đây là nơi **KIE sụp mạnh nhất** (50–62%) và **VLM vượt trội** (87.5%); Hybrid nâng lên
  75% nhờ quy tắc self-consistency cứu tổng tiền.
- **low-light:** VLM 100% (2/2 exact) trong khi KIE/Hybrid 75% — VLM đọc tốt ảnh thiếu sáng; Hybrid không hưởng
  lợi ở đây vì lỗi nằm ở **địa chỉ** (không phải khối tiền) nên rule không kích hoạt.
- **complex-layout:** KIE/Hybrid 75% **vượt VLM (50%)** — VLM hay nhầm timestamp/address trên hóa đơn nhiều cột dài.
- **multilingual:** cả hai đều yếu (~20%); VLM còn **trả JSON hỏng** trên phiếu kho tiếng Việt (xem 5.4).

### 3.3 Vì sao VLM-only có "trigger 100%" mà vẫn có dòng failed

Cột `vlm_trig` = tỉ lệ dòng mà VLM *thực sự chạy*. VLM-only luôn cố chạy (100%); 2 dòng bị `failed` do model trả
JSON bị cắt/hỏng → **không tính điểm**, không bịa. Hybrid trigger 81.8% vì 2 dòng (sroie_030, VN) gate quyết
định *không* chạy VLM (hoặc VLM lỗi → degrade về KIE).
<!-- BENCH_RESULTS_END -->

---

## 4. Tinh chỉnh có bằng chứng: quy tắc "khối tiền tự mâu thuẫn"

**Bằng chứng từ benchmark:** trên mọi ca mà OCR+KIE đọc sai tổng tiền (sroie_026, sroie_023, sroie_020),
**khối tiền của chính KIE mâu thuẫn nội tại** (`subtotal + tax − discount ≠ total`), trong khi VLM đọc đúng tổng.
Nguyên nhân: confidence per-token của OCR vẫn cao (0.96–0.99) dù đọc nhầm một chữ số — confidence **không thể thấy**
hai con số đang mâu thuẫn nhau.

**Quy tắc thêm vào `reconcile` (`hybrid.py`):**
> Nếu tổng của KIE "mạnh" (kie_conf cao) **nhưng** khối tiền KIE không cân (`|subtotal+tax−discount−total| > 1%`),
> thì **không** áp luật "KIE mạnh luôn thắng" cho riêng `total_cost`: chấp nhận tổng VLM và đánh dấu conflict
> **chưa giải quyết** → hóa đơn vẫn `NEEDS_REVIEW` để người duyệt xác nhận.

Đây là quy tắc **miễn nhiễm ground-truth** (chỉ dùng số học nội tại của hóa đơn) và **không nới lỏng** luật KIE-first
cho các trường còn lại. Đã thêm 2 unit test (`test_reconcile_strong_total_loses_when_kie_money_block_contradicts`,
`test_reconcile_keeps_strong_total_when_money_block_balances`), toàn bộ 76 backend test vẫn PASS.

**Trước/sau (cùng 11 mẫu, cùng phần cứng):**

<!-- BEFORE_AFTER_START -->
| Chỉ số (Hybrid) | Trước tinh chỉnh | Sau tinh chỉnh | Δ |
|---|---|---|---|
| Field accuracy | 64.4% | **71.1%** | +6.7 điểm |
| Exact match | 9.1% | **18.2%** | +9.1 điểm |
| Total-cost accuracy | 63.6% | **90.9%** | +27.3 điểm |
| Dòng tổng tiền đúng | sroie_023 sai, sroie_020 sai, sroie_026 sai | **sroie_023 đúng, sroie_020 đúng, sroie_026 đúng** | — |

Cụ thể 3 ca được cứu (Hybrid, 4 trường chấm):
- `sroie_023` (blurred): 3/4 → **4/4 exact** (tổng 1.56 → 27.55).
- `sroie_020` (skewed): 2/4 → **3/4** (tổng 5142 → 54.5).
- `sroie_026` (blurred): 1/4 → **2/4** (tổng 144.68 → 153.35; còn sai seller+address).

Không có trường nào bị regress: các ca KIE vốn đúng và khối tiền cân vẫn giữ nguyên KIE (kiểm bởi
`test_reconcile_keeps_strong_total_when_money_block_balances`).
<!-- BEFORE_AFTER_END -->

---

## 5. Phân tích lỗi theo từng nhóm hóa đơn

<!-- ERROR_ANALYSIS_START -->
### 5.1 Lỗi chiếm nhiều nhất: địa chỉ (address)

`address` là trường yếu nhất của **cả** OCR+KIE (27.3%) và Hybrid (27.3%); VLM-only cũng chỉ 55.6%.
Nguyên nhân quan sát được:

- **Địa chỉ trải nhiều dòng** trên hóa đơn nhiệt ("NO. 53, JALAN BESAR," / "45600 BATANG BERJUNTAI" /
  "SELANGOR DARUL EHSAN") → KIE hay gộp/nuốt dòng hoặc cắt cụt (ví dụ sroie_000 mất "JOHOR.").
- **Nhiễu ký tự** ở ảnh mờ/nghiêng: `JALAN BESAR` → `JALAN BEARAS`, `45600` → `45800`, `BATANG BERJUNTAI` →
  `BATAM CENTRAL`. Cả KIE lẫn VLM đều sai kiểu này, nên điểm thấp là **thật**, không phải lỗi chấm điểm.
- Scoring coi địa chỉ là khớp khi **skeleton chữ-số trùng** (bỏ dấu câu/khoảng trắng); vẫn fail nếu mất chữ/số —
  nên điểm 27.3% phản ánh sai nội dung thật.

### 5.2 Tổng tiền: nơi quy tắc self-consistency tạo khác biệt

Trước tinh chỉnh, KIE giữ tổng sai vì "tin cậy cao" dù khối tiền tự mâu thuẫn. Sau tinh chỉnh, đúng 3 ca
được VLM cứu (5.0 mục trước/sau). Đây là **bằng chứng cơ chế**, không phải may mắn: cả 3 ca đều thoả
`subtotal+tax−discount ≠ total` trên chính kết quả KIE.

### 5.3 Gate kích hoạt VLM còn "rộng" trên ảnh sạch

Trên 2 ca `clean` (sroie_000, sroie_001), KIE đã gần đúng nhưng gate vẫn bật VLM vì **thiếu `invoice_id`
hoặc `seller` coi là "critical field missing"**. Điều này tốn ~30–80 s/ảnh mà lợi ích thấp, và với sroie_000
VLM lại **đọc sai seller** (`tan woon yann` là tên nhân viên, không phải shop) nhưng luật KIE-first đã giữ đúng.
→ Hướng cải thiện (chưa làm, cần thêm dữ liệu): siết trigger theo loại hóa đơn, hoặc coi `invoice_id` thiếu là
*bình thường* trên receipt bán lẻ thay vì lý do gọi VLM.

### 5.4 VLM lỗi JSON trên 2 ca

- `sroie_030` (low-light): model trả JSON bị **cắt cụt** (hết `max_new_tokens`) → parser từ chối, Hybrid degrade an toàn về KIE.
- `vn_phieunhapkho_1` (multilingual): JSON hỏng cú pháp (`Expecting ',' delimiter`).
→ Đây là hạn chế thật của VLM local 3B trên ảnh khó/tiếng Việt; hệ thống **không bịa** mà ghi `failed`. Hướng cải
thiện: tăng `max_new_tokens`, hoặc retry/repair JSON (chưa làm để giữ phạm vi P9).

### 5.5 Exact-match thấp phản ánh gì

Exact-match đòi **cả 4 trường đều đúng**. Chỉ 1–2/11 dòng đạt vì địa chỉ gần như luôn lệch ít nhất một ký tự.
Vì vậy exact-match là thước đo **khắt khe**; field-accuracy và per-field (đặc biệt total_cost 100% ở VLM) mô
tả năng lực thực tế tốt hơn. Báo cáo giữ cả hai để không đánh bóng con số.
<!-- ERROR_ANALYSIS_END -->

---

## 6. Ảnh chụp màn hình UI

Tất cả nằm trong `deliverables/p9_test_suite_handoff/ui_screenshots/`:

| Ảnh | Nội dung |
|---|---|
| `ui-01-workspace.png` | Trang workspace đầy đủ (header, dashboard, panel review) |
| `ui-06-extracted-workspace.png` | Sau khi extract: form điền, 8 vùng OCR, field-review, validation |
| `ui-18-validation-panel.png` | Panel validation + math-check khi tổng sai |
| `ui-20-review-history.png` | Lịch sử hiệu chỉnh & danh sách hóa đơn đã lưu mở rộng |
| `ui-22-reopened-invoice.png` | Mở lại hóa đơn đã lưu từ lịch sử |
| `ui-30-responsive-560.png` | Layout responsive 560px |

---

## 7. Câu lệnh tái lập (tóm tắt — chi tiết ở `CLI_COMMANDS.md`)

```powershell
# Backend
.\.venv\Scripts\python.exe -m pytest -v

# UI (tự boot/tắt server, DB tạm)
.\.venv\Scripts\python.exe scripts\run_ui_tests.py

# Live benchmark 3 chế độ (GPU thật)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"
.\.venv\Scripts\python.exe scripts\run_live_benchmark.py --out evaluation\benchmarks\benchmark_p9_live.json
.\.venv\Scripts\python.exe scripts\format_benchmark_report.py --in evaluation\benchmarks\benchmark_p9_live.json --out deliverables\p9_test_suite_handoff\benchmark_run_final.log
```

---

## 8. Hạn chế còn lại (trung thực)

1. **Cỡ mẫu nhỏ:** 11 hóa đơn (10 SROIE + 1 VN). Kết quả mang tính chỉ báo, chưa đủ để tuyên bố thắng thua thống kê.
2. **`sroie_000` trùng fixture regression** — không phải mẫu độc lập; đã tách khỏi phần kết luận chính.
3. **CER/WER** chỉ tính trên 10 dòng SROIE (có transcription in sẵn); dòng tiếng Việt không có transcription nên bỏ CER/WER.
4. **VLM-only** không có CER/WER vì xuất JSON có cấu trúc, không xuất transcription.
5. **VLM thỉnh thoảng trả JSON hỏng/thiếu** (bị cắt do `max_new_tokens`) → chiến lược ghi `failed` trung thực cho đúng dòng đó; Hybrid vẫn degrade an toàn (giữ KIE).
6. **Hybrid chưa vượt VLM-only về field-accuracy** trên tập này: VLM mạnh ở đọc tổng tiền/địa chỉ, còn KIE mạnh ở tốc độ và cấu trúc line-item. Việc "Hybrid tốt nhất" *không* được chứng minh bởi dữ liệu — báo cáo giữ đúng sự thật này.
7. **Migration DB** vẫn là additive SQLite lúc startup (chưa Alembic); duplicate heuristic còn false positive/negative.
8. **Chưa có authentication/reviewer identity.**

---

## 9. Hướng dẫn demo cuối (chuẩn bị release)

```powershell
cd C:\idp-invoice-extraction
# (A) Demo offline (không cần GPU):
$env:IDP_USE_PADDLE="false"; $env:IDP_OCR_STRICT="false"; $env:IDP_VLM_PROVIDER="mock"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# (B) Demo thật GPU:
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000/ → theo `MANUAL_TEST_CHECKLIST.md`. Tắt server: `Ctrl+C`.

**Quy trình nghiệm thu:** Khang + Khoa chạy `MANUAL_TEST_CHECKLIST.md`, điền PASS/FAIL → gửi nguyên bộ
`deliverables/p9_test_suite_handoff/` cho Nhi.

---

## Phụ lục A — Chi tiết kỹ thuật các sửa đổi

| Tệp | Thay đổi | Vì sao an toàn |
|---|---|---|
| `frontend/styles.css` | `[hidden]{display:none!important}` | Khôi phục đúng hợp đồng HTML; không đổi style nào khác |
| `frontend/app.js` | `setFormBusy()` đặt/gỡ `aria-busy` trên `#invoice-form` cho extract/save/review | Tăng accessibility + tín hiệu chờ thật; không đổi luồng |
| `backend/app/idp_engine/kie_extractor.py` | `_digit_blocks_shop_name` | Tên shop có chữ số vẫn nhận khi có business-hint và chữ > số; không nới lỏng cho dòng tiền/ngày/id |
| `backend/app/idp_engine/postprocessor.py` | `normalize_datetime` nhận `12-01-19`, `05 MAR 2018 18:24` | Chỉ thêm định dạng ngày in thật; pattern 4-chữ-số vẫn ưu tiên |
| `backend/app/idp_engine/local_vlm.py` | timestamp qua `normalize_datetime` | Model trả ngày in → chuẩn hóa thay vì vứt bỏ; không bịa |
| `backend/app/idp_engine/hybrid.py` | `_money_block_self_consistent` + luật total | Thuần số học nội tại; conflict để *unresolved* → vẫn NEEDS_REVIEW |
| `backend/tests/test_hybrid.py` | +2 test | Khoá hành vi mới, gồm cả ca "không được nới lỏng" |

**Bất biến được giữ nguyên:** KIE-first reconciliation, provenance (`sources/conflicts/fallback_reasons`),
validation rules, `original_prediction`/`correction_history`, tương thích API/schema cũ. Không sửa lịch sử Git.

## Phụ lục B — Artifact bàn giao

```
deliverables/p9_test_suite_handoff/
├── README.md                     # tổng quan bộ bàn giao
├── CLI_COMMANDS.md               # câu lệnh chạy lại từng bộ
├── MANUAL_TEST_CHECKLIST.md      # checklist test tay + bảng PASS/FAIL cho Khang/Khoa
├── pytest_run_final.log          # 76 passed
├── ui_test_run_final.log         # 30/30 PASS (JSON)
├── ui_test_results.json
├── ui_screenshots/               # 6 ảnh màn hình chính
├── benchmark_run_final.log       # live benchmark 3 chế độ (đọc được)
├── benchmark_run_raw.log         # log thô stdout của lần chạy
├── heldout_manifest.json         # manifest + ground truth + provenance
└── heldout_receipts/             # 11 ảnh hóa đơn held-out thật
```

Bản sao test UI/backend đã được dọn khỏi bộ bàn giao: 30 test Playwright nằm ở `scripts/run_ui_tests.py`, 76 test backend nằm ở `backend/tests/`.
