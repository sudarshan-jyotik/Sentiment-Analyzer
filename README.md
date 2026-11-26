# Multilingual Sentiment & Intent Analyzer

A full-stack, ML-powered application for real-time sentiment and intent analysis on text, built on a fine-tuned dual-head mBERT model (`bert-base-multilingual-cased`) that classifies **sentiment** (positive / neutral / negative) and **intent** (e.g. complaint, query, praise, feedback) simultaneously.

> Built on mBERT's multilingual base (pretrained across 100+ languages); fine-tuned and evaluated on **6+ languages** for this project.

## Results

| Metric | Value |
|---|---|
| Sentiment F1 | **0.78** |
| Intent F1 | **0.75** |
| Test set | 1,483 samples |
| Improvement over TF-IDF baseline | **+26%** |
| Batch throughput | Up to 500 texts/job |

## Features

- **Dual-task classification** — sentiment and intent extracted in a single forward pass
- **Multilingual** — fine-tuned and evaluated across 6+ languages
- **RESTful API** — FastAPI backend, async and horizontally scalable
- **Asynchronous batch processing** — Celery + Redis, up to 500 texts per job, with retry logic and structured error handling
- **Interactive dashboard** — Streamlit + Plotly UI for live testing and historical result visualization
- **Persistent logging** — every analysis and batch job logged to PostgreSQL
- **Fully containerized** — one-command startup via Docker Compose
- **Tested** — pytest suite covering the API layer

## Architecture

```
Text input (single or batch)
        │
        ▼
   FastAPI backend  ──enqueues──►  Celery worker(s)  ◄──broker/backend──  Redis
        │                                │
        │                                ▼
        │                     Dual-head mBERT model
        │                     ├── Sentiment head
        │                     └── Intent head
        │                                │
        ▼                                ▼
  PostgreSQL  ◄────────── results + request logs
        │
        ▼
  Streamlit + Plotly dashboard (live testing, history, charts)
```

## Technology Stack

| Layer | Tech |
|---|---|
| Backend | FastAPI, Uvicorn |
| ML | HuggingFace Transformers, mBERT, PyTorch |
| Async processing | Celery, Redis, Flower (monitoring) |
| Dashboard | Streamlit, Plotly |
| Database | PostgreSQL |
| Containerization | Docker, Docker Compose |
| Testing | pytest |

## Getting Started

### Prerequisites
- Docker and Docker Compose

### Installation & Execution

```bash
git clone https://github.com/sudarshan-jyotik/Sentiment-Analyzer.git
cd Sentiment-Analyzer

# Review .env.example and create .env if you need to override defaults —
# docker-compose.yml ships with working fallback values out of the box
cp .env.example .env

docker-compose up --build
```

This starts:

| Service | URL | Purpose |
|---|---|---|
| `backend` | http://localhost:8000 | FastAPI server |
| `dashboard` | http://localhost:8501 | Streamlit UI |
| `postgres` | — | Database |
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
Covers health check, request validation, batch limits, and response schemas.

## Directory Structure

```
Sentiment-Analyzer/
├── backend/          # FastAPI app, ML pipeline (PyTorch & INT8 ONNX), Celery tasks, DB models
├── frontend/         # Streamlit dashboard and visualizations (local / Docker)
├── web/              # Static web UI for Vercel deployment
├── data/             # Volume-mapped data storage
├── notebooks/        # Jupyter notebooks for fine-tuning & experimentation
├── scripts/          # Utility/helper scripts (including export_onnx.py)
├── docker-compose.yml
├── render.yaml       # Render Free Tier blueprint
└── README.md
```

## Cloud Deployment (Free Tier)

- **Backend (Render Free Tier)**: Uses `render.yaml` with `backend/requirements-render.txt` and quantized INT8 ONNX (`model_int8.onnx` ~179 MB) via `onnxruntime` + `tokenizers` to fit within Render's 512 MB RAM limit, with SQLite and FastAPI `BackgroundTasks` fallbacks.
- **Frontend (Vercel Free Tier)**: Deploy the `web/` directory as a static site on Vercel and point its API URL (default `https://sentiment-analyzer-api.onrender.com` or via the `⚙ API URL` drawer) to your Render service.

## Future Improvements

- Expand fine-tuning coverage beyond the current 6+ languages
- Confidence-based human-in-the-loop review for low-confidence predictions
- Streaming results for long-running batch jobs instead of polling

## License

MIT
