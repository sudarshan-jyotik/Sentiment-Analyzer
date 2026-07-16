from pydantic_settings import BaseSettings
from pydantic import field_validator
from functools import lru_cache
from typing import List


class Settings(BaseSettings):

    app_env:    str = "development"
    secret_key: str = "itissecretwillchangelater"

    
    database_url: str = "postgresql://postgres:skj%405@localhost:5433/sentimentdb"
    redis_url:    str = "redis://localhost:6379/0"

    
    model_dir:   str = "data/models"
    base_model:  str = "bert-base-multilingual-cased"
    max_seq_len: int = 128

    sentiment_labels: List[str] = ["negative", "neutral", "positive"]
    intent_labels:    List[str] = ["complaint", "query", "praise", "feedback"]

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
