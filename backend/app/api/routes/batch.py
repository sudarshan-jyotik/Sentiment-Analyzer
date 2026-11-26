import uuid
import httpx
from datetime import datetime
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import BatchJob
from app.db.session import SessionLocal, get_db
from app.schemas.schemas import BatchAnalyzeRequest, BatchJobResponse

router = APIRouter()


def run_batch_in_background(job_id: str, texts: list[str], callback_url: str | None, analyzer) -> None:
    """In-process fallback when Celery/Redis is disabled or unreachable."""
    db = SessionLocal()
    try:
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if not job:
            return
        job.status = "started"
        job.started_at = datetime.utcnow()
        db.commit()

        results = analyzer.analyze_batch(texts)

        job.status = "success"
        job.results = results
        job.completed_at = datetime.utcnow()
        db.commit()

        if callback_url:
            try:
                httpx.post(
                    callback_url,
                    json={
                        "job_id": job_id,
                        "status": "success",
                        "total": len(texts),
                        "results": results,
                    },
                    timeout=10,
                )
            except Exception as exc:
                print(f"Webhook callback failed: {exc}")
    except Exception as exc:
        db.rollback()
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if job:
            job.status = "failure"
            job.error = str(exc)
            job.completed_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


@router.post(
    "/batch",
    response_model=BatchJobResponse,
    status_code=202,
    summary="Submit texts for async batch analysis",
)
async def submit_batch(
    request: Request,
    payload: BatchAnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    if len(payload.texts) > 500:
        raise HTTPException(
            status_code=422,
            detail="Maximum 500 texts per batch.",
        )

    job_id = None
    used_celery = False

    if settings.use_celery:
        try:
            from app.ml.tasks.batch_task import analyze_batch_task
            task = analyze_batch_task.delay(
                texts=payload.texts,
                callback_url=payload.callback_url,
            )
            job_id = task.id
            used_celery = True
        except Exception as exc:
            print(f"WARNING: Celery unavailable ({exc}); falling back to BackgroundTasks")

    if not used_celery:
        analyzer = getattr(request.app.state, "analyzer", None)
        if analyzer is None or analyzer.model is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Check server startup logs.",
            )
        job_id = str(uuid.uuid4())

    job = BatchJob(
        id=job_id,
        status="pending",
        total_texts=len(payload.texts),
        callback_url=payload.callback_url,
        submitted_at=datetime.utcnow(),
    )
    db.add(job)
    db.commit()

    if not used_celery:
        background_tasks.add_task(
            run_batch_in_background,
            job_id,
            payload.texts,
            payload.callback_url,
            request.app.state.analyzer,
        )

    return BatchJobResponse(
        job_id=job_id,
        status="pending",
        message=f"Batch of {len(payload.texts)} texts queued. Poll GET /api/v1/batch/{job_id} for results.",
    )
