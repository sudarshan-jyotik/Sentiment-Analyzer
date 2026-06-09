from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analyze, batch, jobs, health
from app.core.config import settings
from app.db.session import engine
from app.db import models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once on startup before any requests are served.
    Runs cleanup on shutdown.

    We do two things here:
      1. Create all DB tables if they don't exist yet
         (safe to call every startup — skips existing tables)
      2. Load the ML model into app.state so every route
         can access it via request.app.state.analyzer
         without reloading weights on each request
    """
    # ── Startup ───────────────────────────────────────────────────────────
    print("Starting up...")

    # Create DB tables (AnalysisLog, BatchJob)
    models.Base.metadata.create_all(bind=engine)
    print("✅ Database tables ready")

    # Load ML model into app state
    from app.ml.pipeline.analyzer import SentimentAnalyzer
    app.state.analyzer = SentimentAnalyzer()
    app.state.analyzer.load()
    print("✅ ML model loaded")

    yield   # <-- app is now running and serving requests

    # ── Shutdown ──────────────────────────────────────────────────────────
    print("Shutting down...")


# ── App instance ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Multilingual Sentiment & Intent API",
    description=(
        "Fine-tuned mBERT for dual-task sentiment + intent classification "
        "across 100+ languages. Supports single text (sync) and batch (async via Celery)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",       # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc at http://localhost:8000/redoc
)

# ── CORS ──────────────────────────────────────────────────────────────────
# Allows the Streamlit dashboard (port 8501) and any frontend to call the API.
# In production, replace "*" with your actual frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────
app.include_router(health.router,  prefix="/api/v1", tags=["health"])
app.include_router(analyze.router, prefix="/api/v1", tags=["analyze"])
app.include_router(batch.router,   prefix="/api/v1", tags=["batch"])
app.include_router(jobs.router,    prefix="/api/v1", tags=["jobs"])
