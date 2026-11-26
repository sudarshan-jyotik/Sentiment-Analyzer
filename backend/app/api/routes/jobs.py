from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta

from app.schemas.schemas import (
    BatchJobStatusResponse,
    AnalysisResult,
    ScoreBreakdown,
    IntentBreakdown,
    AnalyticsResponse,
)
from app.core.config import settings
from app.db.session import get_db
from app.db.models import BatchJob, AnalysisLog

router = APIRouter()


def raw_to_analysis_result(raw: dict) -> AnalysisResult:
    """Convert analyzer output dict to AnalysisResult schema."""
    scores = raw.get("sentiment_scores", {})
    intents = raw.get("intent_scores", {})
    return AnalysisResult(
        text=raw.get("text", ""),
        sentiment=raw.get("sentiment", "neutral"),
        sentiment_confidence=raw.get("sentiment_confidence", 0.0),
        sentiment_scores=ScoreBreakdown(
            negative=scores.get("negative", 0.0),
            neutral=scores.get("neutral", 0.0),
            positive=scores.get("positive", 0.0),
        ),
        intent=raw.get("intent", "feedback"),
        intent_confidence=raw.get("intent_confidence", 0.0),
        intent_scores=IntentBreakdown(
            complaint=intents.get("complaint", 0.0),
            query=intents.get("query", 0.0),
            praise=intents.get("praise", 0.0),
            feedback=intents.get("feedback", intents.get("other", 0.0)),
        ),
        language=raw.get("language_detected"),
    )


@router.get(
    "/batch/{job_id}",
    response_model=BatchJobStatusResponse,
    summary="Get status and results of a batch job",
)
async def get_job_result(
    job_id: str,
    db: Session = Depends(get_db),
):
    """
    Poll the status and results of an async batch job.

    
    """
    job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
    if not job:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found.",
        )

    # Return DB-stored results directly when completed in-process (non-Celery)
    results = None
    if job.status == "success" and job.results is not None:
        results = [raw_to_analysis_result(r) for r in job.results]
    elif settings.use_celery:
        try:
            from celery.result import AsyncResult
            from app.core.celery_app import celery_app

            task_result  = AsyncResult(job_id, app=celery_app)
            celery_state = task_result.state.lower()

            if celery_state == "started" and job.status == "pending":
                job.status     = "started"
                job.started_at = datetime.utcnow()
                db.commit()

            elif celery_state == "success" and job.status != "success":
                job.status       = "success"
                job.completed_at = datetime.utcnow()
                db.commit()

            elif celery_state == "failure" and job.status != "failure":
                job.status       = "failure"
                job.error        = str(task_result.result)
                job.completed_at = datetime.utcnow()
                db.commit()

            # Parse results when done
            if job.status == "success":
                raw_data = task_result.result
                if isinstance(raw_data, dict) and "results" in raw_data:
                    results = [raw_to_analysis_result(r) for r in raw_data["results"]]

        except Exception as e:
            print(f"WARNING: Could not reach Celery/Redis: {e}")

    # Calculate progress percentage
    if job.status == "success":
        progress = 100
    elif job.status == "started":
        progress = 50   # unknown exact progress — show 50%
    else:
        progress = 0

    return BatchJobStatusResponse(
        job_id=job_id,
        status=job.status,
        progress=progress,
        results=results,
        error=job.error,
    )


@router.get(
    "/analytics",
    response_model=AnalyticsResponse,
    summary="Aggregated analytics for the dashboard",
)
async def get_analytics(
    days: int = 7,
    db: Session = Depends(get_db),
):
    """
    Returns aggregated stats from analysis_logs table.
    Used by the Streamlit dashboard to populate charts.

    
    """
    since = datetime.utcnow() - timedelta(days=days)

    total = (
        db.query(func.count(AnalysisLog.id))
        .filter(AnalysisLog.created_at >= since)
        .scalar() or 0
    )

    sentiment_rows = (
        db.query(AnalysisLog.sentiment, func.count(AnalysisLog.id))
        .filter(AnalysisLog.created_at >= since)
        .group_by(AnalysisLog.sentiment)
        .all()
    )
    sentiment_dist = {row[0]: row[1] for row in sentiment_rows}

    intent_rows = (
        db.query(AnalysisLog.intent, func.count(AnalysisLog.id))
        .filter(AnalysisLog.created_at >= since)
        .group_by(AnalysisLog.intent)
        .all()
    )
    intent_dist = {row[0]: row[1] for row in intent_rows}

    lang_rows = (
        db.query(AnalysisLog.language_detected, func.count(AnalysisLog.id))
        .filter(AnalysisLog.created_at >= since)
        .group_by(AnalysisLog.language_detected)
        .order_by(func.count(AnalysisLog.id).desc())
        .limit(10)
        .all()
    )
    top_languages = [
        {"language": row[0] or "unknown", "count": row[1]}
        for row in lang_rows
    ]

    avg_conf = (
        db.query(func.avg(AnalysisLog.sentiment_confidence))
        .filter(AnalysisLog.created_at >= since)
        .scalar()
    )

    return AnalyticsResponse(
        total_analyzed=total,
        sentiment_distribution=sentiment_dist,
        intent_distribution=intent_dist,
        top_languages=top_languages,
        avg_confidence=round(float(avg_conf or 0), 4),
        period_days=days,
    )
