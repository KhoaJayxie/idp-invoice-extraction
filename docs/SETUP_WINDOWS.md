# Thiết lập Windows 11

## 1. Venv API/OCR

Yêu cầu: Windows 11, Python 3.12 khuyến nghị.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Kiểm tra offline:

```powershell
$env:IDP_USE_PADDLE = "false"
python -m pytest -q
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Kết quả kỳ vọng (P9, 07/12/2026): `pytest` → **76 passed** (~4 s). Bộ test tự pin OCR offline và DB tạm nên không phụ thuộc `.env` hay GPU của máy.

Copy `.env.example` thành `.env` khi cần cấu hình lâu dài. Không commit `.env`.

## 2. OCR GPU trên RTX 5060 8GB

Cài đúng thứ tự để tránh hai package cùng cung cấp `cv2`:

```powershell
pip uninstall -y opencv-python-headless
pip install -r requirements-gpu.txt
python scripts\check_gpu_env.py
```

Cấu hình tối thiểu:

```dotenv
IDP_USE_PADDLE=true
IDP_OCR_STRICT=true
IDP_PADDLE_DEVICE=auto
IDP_PADDLE_LANG=vi
IDP_PADDLE_OCR_VERSION=PP-OCRv6
IDP_PADDLE_MODEL_SIZE=medium
IDP_PADDLE_GPU_MEMORY_FRACTION=0.5
```

Lần đầu PaddleOCR có thể tải/cache model và warm-up kernel. `GET /api/ocr/status` chỉ báo `pending`; model được load ở extract đầu tiên. Nếu thiếu package, status trả `unavailable` thay vì 500.

Đo OCR trên ảnh thật:

```powershell
python scripts\benchmark_ocr.py data\uploads\*.webp --repeats 5
```

## 3. Venv VLM local (tùy chọn)

Paddle/cuDNN và torch/cuDNN không nên chạy cùng process trên Windows. Tạo venv worker riêng:

```powershell
py -3.12 -m venv .venv-vlm
.\.venv-vlm\Scripts\Activate.ps1
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-vlm.txt
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct
deactivate
```

Cấu hình trong `.env`:

```dotenv
IDP_VLM_PROVIDER=local
IDP_VLM_WORKER_PYTHON=C:\duong\dan\idp-invoice-extraction\.venv-vlm\Scripts\python.exe
IDP_VLM_KEEP_LOADED=true
IDP_VLM_MAX_PIXELS=1003520
IDP_VLM_MAX_NEW_TOKENS=768
```

`GET /api/ocr/status` kiểm tra dependency worker và model cache nhưng không load model. Hybrid gọi VLM tuần tự sau OCR; đặt `IDP_VLM_KEEP_LOADED=false` nếu cần nhả VRAM sau mỗi request.

## 4. Dashboard benchmark

Dashboard là dependency tùy chọn và nên cài trong môi trường có Streamlit:

```powershell
pip install -r requirements-dashboard.txt
python scripts\benchmark_evaluation.py --split test --repeats 3 --strategies ocr_kie vlm hybrid
streamlit run dashboard.py
```

P7 benchmark dùng OCR token dumps đã capture. VLM/Hybrid sẽ là `unavailable` nếu manifest chưa có ảnh gốc và backend live; không được coi đó là điểm số VLM.

## 4b. Chạy kiểm thử UI & live benchmark (P9)

```powershell
# UI browser E2E: 30 Playwright test, tự boot/tắt server (cổng 8767), DB tạm
python scripts\run_ui_tests.py

# Live benchmark 3 chế độ trên 11 hóa đơn held-out (GPU thật, ~20–30 phút)
$env:IDP_USE_PADDLE="true"; $env:IDP_OCR_STRICT="true"; $env:IDP_VLM_PROVIDER="local"
$env:IDP_VLM_WORKER_PYTHON="C:\idp-invoice-extraction\.venv-vlm\Scripts\python.exe"
python scripts\run_live_benchmark.py --out evaluation\benchmarks\benchmark_p9_live.json
python scripts\format_benchmark_report.py --in evaluation\benchmarks\benchmark_p9_live.json --out deliverables\p9_test_suite_handoff\benchmark_run_final.log
```

Kết quả P9 (07/12/2026): UI **30/30 PASS**, backend **76/76 PASS**; xem [P9_FINAL_EVALUATION_REPORT.md](../P9_FINAL_EVALUATION_REPORT.md) cho bảng benchmark và phân tích lỗi.

## 5. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `PaddlePaddle: import failed` | Kích hoạt đúng `.venv`; cài `requirements-gpu.txt` nếu cần real OCR |
| `cv2` thiếu hoặc import lỗi | Gỡ `opencv-python-headless`, cài lại `opencv-contrib-python` phù hợp |
| GPU không khởi tạo | Chạy `nvidia-smi`, kiểm tra driver và CUDA wheel; `auto` sẽ fallback CPU |
| VLM không sẵn sàng | Kiểm tra path `IDP_VLM_WORKER_PYTHON`, torch/transformers và HF cache |
| Port bị chiếm | Đổi `--port`, không sửa config production để bật agent API |
| Test dùng GPU ngoài ý muốn | Chạy `$env:IDP_USE_PADDLE="false"` trước pytest; fixture cũng pin OCR offline |
