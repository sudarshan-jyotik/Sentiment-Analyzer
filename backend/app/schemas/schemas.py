from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    pending = "pending"
    started = "started"
    success = "success"
    failure = "failure"


# ── Request models ────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze. Any language supported by mBERT.",
    )
    language: Optional[str] = Field(
        None,
        description="ISO 639-1 language code (optional, model auto-detects if None).",
    )

    @field_validator("text")
    @classmethod
    def strip_text(cls, v):
        return v.strip()


class BatchAnalyzeRequest(BaseModel):
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Up to 500 texts for async batch analysis.",
    )
    language: Optional[str] = None
    callback_url: Optional[str] = Field(
        None,
        description="Optional webhook URL called when batch completes.",
    )


# ── Score breakdown models ────────────────────────────────────────────────

class ScoreBreakdown(BaseModel):
    """Softmax probabilities for each sentiment class. All 3 sum to 1.0"""
    negative: float
    neutral:  float
    positive: float


class IntentBreakdown(BaseModel):
    """Softmax probabilities for each intent class. All 4 sum to 1.0"""
    complaint: float
    query:     float
    praise:    float
    feedback:  float      # renamed from 'other' to match training labels


# ── Core result model ─────────────────────────────────────────────────────

class AnalysisResult(BaseModel):
    """Single text analysis result — used in both sync and batch responses."""
    text:                   str
    sentiment:              str           # "positive" | "neutral" | "negative"
    sentiment_confidence:   float         # probability of top sentiment class
    sentiment_scores:       ScoreBreakdown
    intent:                 str           # "complaint" | "query" | "praise" | "feedback"
    intent_confidence:      float         # probability of top intent class
    intent_scores:          IntentBreakdown
    language:               Optional[str] = None   # detected ISO 639-1 code


# ── Response models ───────────────────────────────────────────────────────

class AnalyzeResponse(BaseModel):
    """Response for POST /analyze (single text)."""
    result:             AnalysisResult
    processing_time_ms: float


class BatchAnalyzeResponse(BaseModel):
    """Response for completed sync batch (not used in async flow)."""
    results:            List[AnalysisResult]
    total:              int
    processing_time_ms: float


# ── Async batch job models ────────────────────────────────────────────────

class BatchJobResponse(BaseModel):
    """Returned immediately (202) when batch is submitted."""
    job_id:  str
    status:  str
    message: str


class BatchJobStatusResponse(BaseModel):
    """Returned when polling GET /batch/{job_id}."""
    job_id:   str
    status:   str
    progress: int
    results:  Optional[List[AnalysisResult]] = None
    error:    Optional[str] = None


# ── Analytics ─────────────────────────────────────────────────────────────

class AnalyticsResponse(BaseModel):
    """Aggregated stats for the Streamlit dashboard — GET /analytics."""
    total_analyzed:         int
    sentiment_distribution: Dict[str, int]   # {"positive": 120, "neutral": 45, ...}
    intent_distribution:    Dict[str, int]   # {"praise": 80, "complaint": 40, ...}
    top_languages:          List[Dict[str, Any]]  # [{"language": "en", "count": 95}, ...]
    avg_confidence:         float
    period_days:            int
