# Multilingual Sentiment & Intent Analyzer

A full-stack, ML-powered application for real-time sentiment and intent analysis on text, built on a fine-tuned dual-head mBERT model (`bert-base-multilingual-cased`) that classifies **sentiment** (`negative` / `neutral` / `positive`) and **intent** (`complaint` / `query` / `praise` / `feedback`) simultaneously.

> Built on mBERT's multilingual base (pretrained across 100+ languages); fine-tuned and evaluated on **6+ languages** for this project, with an INT8-quantized ONNX runtime option for lightweight cloud hosting.

## Live Demo

- **Web App (Vercel)**: https://sentiment-analyzer-web.vercel.app/
- **Backend API (Render)**: https://sentiment-analyzer-1-7vai.onrender.com
- **Swagger API Docs**: https://sentiment-analyzer-1-7vai.onrender.com/docs

> Note: The backend runs on Render's free tier and spins down after 15 minutes of inactivity, so the first request after idle may take ~30–60s to wake up.

## Problem Statement

Customer feedback, product reviews, and support messages arrive across multiple languages and often express both emotional tone (**sentiment**) and actionable purpose (**intent**) at the same time. This project solves both tasks in a single forward pass with one shared multilingual encoder, while supporting both async scalable queues (Celery + Redis) and lightweight serverless/free-tier cloud deployment (INT8 ONNX + FastAPI).

## Results

| Metric | Value |
|---|---|
| Sentiment Weighted F1 | **0.7811** (Accuracy: **0.7775**) |
| Intent Weighted F1 | **0.7470** (Accuracy: **0.7444**) |
| Test set | 1,483 samples |
| Improvement over TF-IDF baseline | **+26%** |
| Batch throughput | Up to 500 texts/job |

See [RESULTS.md](RESULTS.md) for the full evaluation breakdown.

## Features

- **Dual-task classification** — sentiment and intent extracted in a single forward pass
- **Multilingual** — fine-tuned and evaluated across 6+ languages (powered by mBERT across 100+ languages)
- **Dual inference runtime** — PyTorch for local/GPU training & inference, plus quantized INT8 ONNX (`model_int8.onnx`, ~179 MB) via `onnxruntime` + `tokenizers` for low-RAM cloud hosting
- **RESTful API** — FastAPI backend (`/` health info, `/api/v1/health`, `/api/v1/analyze`, `/api/v1/batch`, `/api/v1/batch/{job_id}`, `/api/v1/analytics`)
- **Asynchronous batch processing** — Celery + Redis worker queue (with automatic FastAPI `BackgroundTasks` fallback when `USE_CELERY=false`), up to 500 texts per job
- **Interactive UIs** — Static web UI (`web/`) deployed on Vercel, plus a Streamlit + Plotly dashboard (`frontend/`) for local/Docker use
- **Persistent logging** — analyses and batch jobs logged to PostgreSQL (or SQLite when configured)
- **Tested** — 11-test `pytest` suite covering API endpoints, validation, analytics, and batch fallback

## Architecture

```
Web UI (Vercel) / Streamlit Dashboard (Local)
        │
        ▼
  FastAPI Backend (Render / Local Uvicorn)
        ├── Single text ──► Dual-head mBERT (INT8 ONNX or PyTorch)
        └── Batch (≤500) ─► Celery + Redis (or BackgroundTasks fallback)
        │
        ▼
  PostgreSQL / SQLite  ◄── analysis logs + batch job results
```

## Technology Stack

| Layer | Tech |
|---|---|
| Backend | FastAPI, Uvicorn |
| ML & Inference | HuggingFace Transformers, mBERT, PyTorch, ONNX Runtime (INT8), `tokenizers` |
| Async processing | Celery, Redis, Flower (monitoring), FastAPI `BackgroundTasks` |
| Web Frontend (Vercel) | HTML, CSS, Vanilla JS (`web/`) |
| Local Dashboard | Streamlit, Plotly (`frontend/`) |
| Database | PostgreSQL (Docker/prod), SQLite (free-tier/test fallback) |
| Hosting | Vercel (frontend), Render (backend), GitHub Releases (ONNX weights) |
| Containerization & Testing | Docker, Docker Compose, pytest |

## Quick Start

### Prerequisites
- Docker and Docker Compose (for full local stack)

### Installation & Execution

```bash
git clone https://github.com/sudarshan-jyotik/Sentiment-Analyzer.git
cd Sentiment-Analyzer

# Create .env from .env.example before running docker-compose
cp .env.example .env

docker-compose up --build
```

This starts:

| Service | URL | Purpose |
|---|---|---|
| `backend` | http://localhost:8000 | FastAPI server |
| `dashboard` | http://localhost:8501 | Streamlit UI |
| `postgres` | — | Database (host port `5433` → container `5432`) |
| `redis` | — | Broker + result backend |
| `celery_worker` | — | Background task processing |
| `celery_beat` | — | Scheduled tasks |
| `flower` | http://localhost:5555 | Celery monitoring |

### API Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Example request
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I loved the delivery speed!"}'
```

## Testing

```bash
cd backend
pytest tests/ -v
```
11 tests covering health check, root endpoint, single analysis, request validation, batch submission/limits, analytics summary, and in-process batch fallback.

## Directory Structure

```
Sentiment-Analyzer/
├── backend/                # FastAPI app, ML pipeline (PyTorch & INT8 ONNX), Celery tasks, DB models
│   ├── model_assets/       # Bundled tokenizer.json for lightweight ONNX serving
│   ├── requirements.txt    # Full backend + ML dependencies
│   ├── requirements-render.txt  # Lightweight Render runtime dependencies (no PyTorch)
│   └── tests/              # pytest suite (11 tests)
├── frontend/               # Streamlit dashboard and visualizations (local / Docker)
├── web/                    # Static web UI deployed on Vercel
├── data/                   # Volume-mapped data & model storage (gitignored)
├── notebooks/              # Jupyter notebooks for fine-tuning & experimentation
├── scripts/                # Training, evaluation, ONNX export (export_onnx.py), & checks
├── docker-compose.yml
├── render.yaml             # Render Free Tier blueprint
├── RESULTS.md
└── README.md
```

## Cloud Deployment (Free Tier)

- **Backend (Render Free Tier)**: Configured via [render.yaml](render.yaml) using `backend/requirements-render.txt`, `PREFER_ONNX=true`, `USE_CELERY=false`, `DATABASE_URL=sqlite:////tmp/sentiment.db`, and `MODEL_URL` pointing to `model_int8.onnx` in GitHub Release `v1.0.0`.
- **Frontend (Vercel Free Tier)**: Root directory set to `web/`, pointing to `https://sentiment-analyzer-1-7vai.onrender.com` by default (configurable in the UI via `⚙ API URL`).

## Future Improvements

- Expand fine-tuning coverage beyond the current 6+ languages
- Confidence-based human-in-the-loop review for low-confidence predictions
- Streaming results for long-running batch jobs instead of polling

## License

MIT
