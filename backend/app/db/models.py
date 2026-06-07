from sqlalchemy import Column , String , Float ,DateTime , JSON , INTEGER , Text
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime
import uuid

Base = declarative_base()

class AnalysisLog(Base):
    
    __tablename__ = "analysis_logs"

    id = Column(
        String,
        primary_key=True,
        default=lambda:str(uuid.uuid4()),
        comment="Auto-generated UUID"
    )
    text = Column(Text , nullable=False , comment="Original input text")
    language_detected = Column(String(10) , comment="ISO 639-1 code from landetect")
    sentiment = Column(String(20) , nullable=False , comment="positive | neutral | negative")
    sentiment_confidence = Column(Float , comment="Softmax probability of top sentiment class  ")
    intent = Column(String(20) , nullable=False , comment="complaint | query | praise | feedback")
    intent_confidence= Column(Float , comment="Softmax probability of top intent class ")
    sentient_scores = Column(JSON , comment='{"positive":0.93 , "neutral":0.05 , "negative":0.02}')
    intent_scores = Column(JSON , comment='{"Praise":0.88 , "feedback":0.07 , ...}')
    processing_ms = Column(Float , comment="End-to-end inference time in milliseconds")
    created_at = Column(DateTime,default=datetime.utcnow,comment="UTc timestamp of analysis")


class BatchJob(Base):

    __tablename__ = "batch_jobs"

    id = Column(
        String,
        primary_key=True,
        comment="Celery task id - used to poll AsyncResult",
    )
    status= Column(
        String(20),
        default="pending",
        nullable=False,
        comment="pending | started | success | failure",

    )
    total_texts = Column(INTEGER , comment="number of texts submitted in this batch"),
    callback_url = Column(String(500),comment="Optional webhook URL for comopletion notification ")
    submitted_at = Column(DateTime,default=datetime.utcnow)
    started_at = Column(DateTime,nullable=True , comment="Set when celery worker picks up the task")
    completed_at = Column(DateTime, nullable=True, comment="Set when task reaches success or failure")
    error = Column(Text , nullable=True , comment="Exception message if status == Failure ")
