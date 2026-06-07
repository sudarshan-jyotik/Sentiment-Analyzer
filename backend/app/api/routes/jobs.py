from fastapi import APIRouter ,Depends ,HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime , timedelta

from app.schemas.schemas import (
    BatchAnalyzeResponse,
    BatchJobStatusResponse,
    AnalyzeResponse,A
)