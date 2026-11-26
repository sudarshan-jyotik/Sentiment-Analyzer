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

    
    """
    # ── Startup ───────────────────────────────────────────────────────────
    print("Starting up...")

    # Create DB tables (AnalysisLog, BatchJob)
    models.Base.metadata.create_all(bind=engine)
    print("✅ Database tables ready")

    
    from app.ml.pipeline.analyzer import SentimentAnalyzer
    app.state.analyzer = SentimentAnalyzer()
    app.state.analyzer.load()
    print("✅ ML model loaded")

    yield   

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
    docs_url="/docs",       
    redoc_url="/redoc",     
)

# ── CORS ──────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────
@app.get("/", tags=["root"])
async def root():
    return {
        "service": "Multilingual Sentiment & Intent API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


app.include_router(health.router,  prefix="/api/v1", tags=["health"])
app.include_router(analyze.router, prefix="/api/v1", tags=["analyze"])
app.include_router(batch.router,   prefix="/api/v1", tags=["batch"])
app.include_router(jobs.router,    prefix="/api/v1", tags=["jobs"])
