from pydantic import BaseModel , Field , validator
from typing import Optional

class AnalyzeRequest(BaseModel):
    text: str = Field(...,min_length=1 , max_length=5000 , description="Text to analyze")
    language: Optional[str] = Field(None , description="ISO 639-1 language code (optional, model auto-detects)")

    @validator("text")
    def strip_text(cls,v):
        return v.strip()
    
class BatchAnalyzeRequest(BaseModel):
    texts: list[str] = Field(...,min_items = 1 , max_items= 64 , description="Up to 64 texts ")
    language: Optional[str] = None

class ScoreBreakdown(BaseModel):
    negative:float
    neutral:float
    positive : float

class IntentBreakdown(BaseModel):
    complaint:float
    query:float
    praise:float
    other:float

class AnalysisResult(BaseModel):
    text: str
    sentiment : str
    sentiment_confidence : float
    sentiment_scores: ScoreBreakdown
    intent : str
    intent_confidence: float
    intent_scores : IntentBreakdown
    language : Optional[str] = None

class AnalyzeResponse(BaseModel):
    result: AnalysisResult
    processing_time_ms : float

class BatchAnalyzeResponse(BaseModel):
    results:list[AnalysisResult]
    total : int 
    processing_time_ms : float

class BatchJobResponse(BaseModel):
    job_id:str
    status:str
    message: str

class BatchJobStatusResponse(BaseModel):
    job_id:str
    status:str
    progress : int
    results : Optional[list[AnalysisResult]]  = None
    error: Optional[str] = None
    




