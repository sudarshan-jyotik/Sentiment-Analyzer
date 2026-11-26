from sqlalchemy import Column, String, Float, DateTime, JSON, Integer, Text
from sqlalchemy.orm import declarative_base
from datetime import datetime
import uuid

Base = declarative_base()


class AnalysisLog(Base):
    __tablename__ = "analysis_logs"

    id = Column(
        String,
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    text                 = Column(Text, nullable=False)
    language_detected    = Column(String(10))
    sentiment            = Column(String(20), nullable=False)
    sentiment_confidence = Column(Float)
    intent               = Column(String(20), nullable=False)
    intent_confidence    = Column(Float)
    
    sentiment_scores     = Column(JSON)
    intent_scores        = Column(JSON)
    processing_ms        = Column(Float)
    created_at           = Column(DateTime, default=datetime.utcnow)


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    id           = Column(String, primary_key=True)
    status       = Column(String(20), default="pending", nullable=False)
    
    total_texts  = Column(Integer)
    callback_url = Column(String(500))
    results      = Column(JSON, nullable=True)
    submitted_at = Column(DateTime, default=datetime.utcnow)
    started_at   = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error        = Column(Text, nullable=True)
