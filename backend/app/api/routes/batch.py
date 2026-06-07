from fastapi import APIRouter , Depends , HTTPException
from sqlalchemy.orm import Session
from datetime import datetime

from app.schemas.schemas import BatchAnalyzeRequest,BatchJobResponse,BatchJobStatusResponse
from app.db.session import get_db
from app.db.models import BatchJob

router =APIRouter()

@router.post(
    "/batch",
    response_model=BatchJobResponse,
    status_code=202,
    summary="Submit texts for async batch analysis",
)
async def submit_batch(
    payload: BatchAnalyzeRequest,
    db:Session =Depends(get_db)
):
    
    if len(payload.texts) > 500:
        raise HTTPException(
            status_code=422,
            detail="Maximum 500 texts per batch . Split into multiple requests .",

        )
    if len(payload.texts) == 0:
        raise HTTPException(
            status_code=422,
            detail="texts list cannot be empty."
        )
    
    from app.ml.tasks.batch_task import analyze_batch_task

    task = analyze_batch_task.delay(
        texts = payload.texts,
        callback_url = payload.callback_url,
    )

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
        status=BatchJobStatusResponse.pending,
        total_texts=len(payload.texts),
    )