from pydantic_settings import BaseSettings
from pydantic import field_validator
from functools import lru_cache
from typing import List, Optional


class Settings(BaseSettings):

    app_env: str = "development"
    secret_key: str = "itissecretwillchangelater"

    database_url: str = "postgresql://postgres:skj%405@localhost:5433/sentimentdb"
    redis_url: str = "redis://localhost:6379/0"
    use_celery: bool = True

    model_dir: str = "data/models"
    model_url: Optional[str] = None
    tokenizer_url: Optional[str] = None
    prefer_onnx: bool = False
    base_model: str = "bert-base-multilingual-cased"
    max_seq_len: int = 128

    cors_origins: str = "*"

    sentiment_labels: List[str] = ["negative", "neutral", "positive"]
    intent_labels: List[str] = ["complaint", "query", "praise", "feedback"]

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_db_url(cls, v):
        if isinstance(v, str) and v.startswith("postgres://"):
            return v.replace("postgres://", "postgresql://", 1)
        return v

    @field_validator("sentiment_labels", "intent_labels", mode="before")
    @classmethod
    def parse_labels(cls, v):
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            v = v.strip().strip("[]")
            return [item.strip().strip("'\"") for item in v.split(",")]
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "protected_namespaces": ("settings_",),
    }


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
