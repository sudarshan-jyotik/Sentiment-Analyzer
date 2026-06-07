from fastapi import APIRouter , Request , Depends , HTTPException
from sqlalchemy.orm import Session
from datetime import datetime

from app.schemas.schemas import AnalyzeResponse,AnalyzeRequest
from app.db.session import get_db
from app.db.models import AnalysisLog

router = APIRouter()

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze sentiment and intent of a single text",
)
async def analyze_text(
    request:Request,
    payload:AnalyzeRequest,
    db:Session = Depends(get_db)
):
    
    analyzer = request.app.state.analyzer
    if analyzer.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check server stratup logs.",
        )
    
    result = analyzer.analyze(
        text = payload.text,
        language=payload.language,
    )

    try:
        log = AnalysisLog(
            text=result["text"],
            language_detected=result["language_detected"],
            sentiment=result["sentiment"],
            sentiment_confidence=result["sentiment_confidence"],
            intent=result["intent"],
            intent_confidence=result["intent_confidence"],
            sentiment_scores=result["sentiment_scores"],
            intent_scores=result["intent_scores"],
            processing_ms=result["processing_ms"],
            created_at=datetime.utcnow(),

        )
        db.add(log)
        db.commit()
    except Exception as e:

        db.rollback()
        print(f"Warning : failed to write Analysis to DB: {e}")

    return AnalyzeResponse(**result)