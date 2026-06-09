from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime

from app.schemas.schemas import BatchAnalyzeRequest, BatchJobResponse
from app.db.session import get_db
from app.db.models import BatchJob

router = APIRouter()


@router.post(
    "/batch",
    response_model=BatchJobResponse,
    status_code=202,
    summary="Submit texts for async batch analysis",
)
async def submit_batch(
    payload: BatchAnalyzeRequest,
    db: Session = Depends(get_db),
):
    """
    Submit a list of texts for async sentiment + intent analysis.

    Returns **202 Accepted** immediately with a job_id.
    Analysis runs in a background Celery worker.

    Poll **GET /batch/{job_id}** to check status and get results.

    - **texts**: 1–500 texts
    - **language**: Optional ISO code, applied to all texts
    - **callback_url**: Optional webhook POSTed to when job completes
    """
    if len(payload.texts) > 500:
        raise HTTPException(
            status_code=422,
            detail="Maximum 500 texts per batch.",
        )

    # Import here to avoid circular imports at module load time
    from app.ml.tasks.batch_task import analyze_batch_task

    task = analyze_batch_task.delay(
        texts=payload.texts,
        callback_url=payload.callback_url,
    )

    # Save job record so we can track it in DB
    job = BatchJob(
        id=task.id,
        status="pending",
        total_texts=len(payload.texts),
        callback_url=payload.callback_url,
        submitted_at=datetime.utcnow(),
    )
    db.add(job)
    db.commit()

    return BatchJobResponse(
        job_id=task.id,
        status="pending",
        message=f"Batch of {len(payload.texts)} texts queued. Poll GET /batch/{task.id} for results.",
    )
