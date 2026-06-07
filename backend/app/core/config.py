from pydantic_settings import BaseSettings
from pydantic import field_validator
from functools import lru_cache
from typing import List


class Settings(BaseSettings):
    """
    All configuration read from environment variables / .env file.
    """

    # ── App ───────────────────────────────────────────────────────────────
    app_env: str = "development"
    secret_key: str = "change-me-in-production"

    # ── Database ──────────────────────────────────────────────────────────
    database_url: str = "postgresql://admin:secret@postgres:5432/sentimentdb"

    # ── Redis / Celery ────────────────────────────────────────────────────
    redis_url: str = "redis://redis:6379/0"

    # ── Model ─────────────────────────────────────────────────────────────
    model_dir: str = "C:/data/models"   # Windows path — change to /data/models on Linux/Docker
    base_model: str = "bert-base-multilingual-cased"
    max_seq_len: int = 128

    # ── Labels ────────────────────────────────────────────────────────────
    # Defined directly as Python lists here — NOT read from .env
    # This avoids Pydantic v2 issues with parsing list values from .env files
    # ORDER MATTERS: index 0 = class 0 in model output tensor
    sentiment_labels: List[str] = ["negative", "neutral", "positive"]
    intent_labels: List[str]    = ["complaint", "query", "praise", "feedback"]

    @field_validator("sentiment_labels", "intent_labels", mode="before")
    @classmethod
    def parse_labels(cls, v):
        """
        Handles the case where Pydantic reads the list from .env as a string.
        e.g. "['negative', 'neutral', 'positive']" -> ["negative", "neutral", "positive"]
        If v is already a list, it passes through unchanged.
        """
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            # Strip brackets and split by comma
            v = v.strip().strip("[]")
            return [item.strip().strip("'\"") for item in v.split(",")]
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        # Fix the "model_" namespace warning you saw
        "protected_namespaces": ("settings_",),
    }


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
