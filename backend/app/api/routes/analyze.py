import time
from fastapi import APIRouter, Request, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime

from app.schemas.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AnalysisResult,
    ScoreBreakdown,
    IntentBreakdown,
)
from app.db.session import get_db
from app.db.models import AnalysisLog

router = APIRouter()


def build_analysis_result(raw: dict) -> AnalysisResult:
    """
    Convert the raw dict from analyzer.analyze() into AnalysisResult.
    Maps analyzer output keys to schema field names.
    """
    return AnalysisResult(
        text=raw["text"],
        sentiment=raw["sentiment"],
        sentiment_confidence=raw["sentiment_confidence"],
        sentiment_scores=ScoreBreakdown(
            negative=raw["sentiment_scores"]["negative"],
            neutral=raw["sentiment_scores"]["neutral"],
            positive=raw["sentiment_scores"]["positive"],
        ),
        intent=raw["intent"],
        intent_confidence=raw["intent_confidence"],
        intent_scores=IntentBreakdown(
            complaint=raw["intent_scores"]["complaint"],
            query=raw["intent_scores"]["query"],
            praise=raw["intent_scores"]["praise"],
            # analyzer returns "feedback", your schema field is also "feedback"
            feedback=raw["intent_scores"].get("feedback", raw["intent_scores"].get("other", 0.0)),
        ),
        language=raw.get("language_detected"),
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze sentiment and intent of a single text",
)
async def analyze_text(
    request: Request,
    payload: AnalyzeRequest,
    db: Session = Depends(get_db),
):
    """
    Analyze sentiment and intent of a single text synchronously.

    - **text**: Any text, any language (1–5000 chars). Whitespace is stripped.
    - **language**: Optional ISO 639-1 code. Leave None for auto-detection.

    Returns immediately — typically under 300ms CPU, under 50ms GPU.
    For multiple texts use POST /batch.
    """
    # ── Guard ─────────────────────────────────────────────────────────────
    analyzer = request.app.state.analyzer
    if analyzer.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check server startup logs.",
        )

    # ── Inference ─────────────────────────────────────────────────────────
    lang = payload.language if payload.language else "auto"
    raw  = analyzer.analyze(text=payload.text, language=lang)

    # ── Persist to DB ─────────────────────────────────────────────────────
    try:
        log = AnalysisLog(
            text=raw["text"],
            language_detected=raw["language_detected"],
            sentiment=raw["sentiment"],
            sentiment_confidence=raw["sentiment_confidence"],
            intent=raw["intent"],
            intent_confidence=raw["intent_confidence"],
            sentiment_scores=raw["sentiment_scores"],
            intent_scores=raw["intent_scores"],
            processing_ms=raw["processing_ms"],
            created_at=datetime.utcnow(),
        )
        db.add(log)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"WARNING: DB write failed: {e}")

    # ── Build response ────────────────────────────────────────────────────
    return AnalyzeResponse(
        result=build_analysis_result(raw),
        processing_time_ms=raw["processing_ms"],
    )
