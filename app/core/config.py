 
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    groq_model: str = "openai/gpt-oss-120b"
    app_name: str = "FinSight API"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True

    processed_dir: Path = Path("data/processed")
    max_pdf_pages: int = 300
    document_timeout_seconds: int = 120


    # Document ingestion settings
    upload_dir: Path = Path("data/uploads")
    max_upload_size_bytes: int = 20 * 1024 * 1024

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
