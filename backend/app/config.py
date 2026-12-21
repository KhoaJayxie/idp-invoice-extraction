from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    app_name: str = "Trích xuất hóa đơn Việt"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'idp_invoice.db').as_posix()}"
    pipeline_mode: Literal["heuristic", "ocr_kie", "vlm", "hybrid"] = "heuristic"
    vlm_provider: str = "mock"
    vlm_model: str = "gpt-4o-mini"
    vlm_local_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    # Trên Windows paddle (cuDNN 9.9) và torch (cuDNN 9.10) không chung process
    # được, nên worker VLM chạy venv riêng (vd .venv-vlm); rỗng = sys.executable.
    vlm_worker_python: str = ""
    vlm_max_pixels: int = 1_003_520
    vlm_max_new_tokens: int = 768
    vlm_keep_loaded: bool = True
    hybrid_critical_fields: str = "seller,total_cost,timestamp"
    hybrid_min_kie_confidence: float = 0.75
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    use_paddle: bool = False
    use_vietocr: bool = False
    ocr_strict: bool = True
    paddle_lang: str = "vi"
    paddle_ocr_version: str = "PP-OCRv6"
    paddle_model_size: str = "medium"
    paddle_device: str = "auto"
    paddle_rec_batch_size: int = 16
    paddle_det_limit_side_len: int = 960
    paddle_gpu_memory_fraction: float = 0.5
    model_dir: Path = PROJECT_ROOT / "models"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    frontend_dir: Path = PROJECT_ROOT / "frontend"
    max_upload_bytes: int = 12_000_000
    max_image_dimension: int = 3_000
    max_decoded_pixels: int = 40_000_000
    review_confidence_threshold: float = 0.85
    cors_origins: str = "*"
    allowed_extensions: str = ".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff"

    model_config = SettingsConfigDict(
        env_file=(".env", str(PROJECT_ROOT / ".env")),
        env_prefix="IDP_",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def allowed_extension_set(self) -> set[str]:
        return {
            extension.strip().lower() if extension.strip().startswith(".") else f".{extension.strip().lower()}"
            for extension in self.allowed_extensions.split(",")
            if extension.strip()
        }

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        for directory in (self.model_dir, self.upload_dir, self.processed_dir):
            directory.mkdir(parents=True, exist_ok=True)

def _resolve_directory(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path

def _resolve_sqlite_url(url: str) -> str:
    if not url.startswith("sqlite:///"):
        return url
    raw_path = url[len("sqlite:///") :]
    if raw_path.startswith("/") or (len(raw_path) >= 2 and raw_path[1] == ":"):
        return url
    path = (PROJECT_ROOT / raw_path).resolve()
    return f"sqlite:///{path.as_posix()}"

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.model_dir = _resolve_directory(settings.model_dir)
    settings.upload_dir = _resolve_directory(settings.upload_dir)
    settings.processed_dir = _resolve_directory(settings.processed_dir)
    settings.database_url = _resolve_sqlite_url(settings.database_url)
    settings.ensure_directories()
    return settings
