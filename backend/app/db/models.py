from sqlalchemy import Column, String, Float, DateTime, JSON, Integer, Text
from sqlalchemy.ext.declarative import declarative_base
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
    # FIX 1: typo "sentient_scores" → "sentiment_scores"
    # This caused analyze.py to crash when writing sentiment_scores to DB
    sentiment_scores     = Column(JSON)
    intent_scores        = Column(JSON)
    processing_ms        = Column(Float)
    created_at           = Column(DateTime, default=datetime.utcnow)


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    id           = Column(String, primary_key=True)
    status       = Column(String(20), default="pending", nullable=False)
    # FIX 2a: "INTEGER" → "Integer" (correct SQLAlchemy import name)
    # FIX 2b: removed stray comma after Column(Integer) that was turning
    #         total_texts into a Python tuple — this caused the SAWarning
    #         "Ignoring declarative-like tuple value" you saw in the terminal
    total_texts  = Column(Integer)
    callback_url = Column(String(500))
    submitted_at = Column(DateTime, default=datetime.utcnow)
    started_at   = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error        = Column(Text, nullable=True)
