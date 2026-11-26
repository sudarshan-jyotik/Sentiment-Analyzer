import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock , patch

MOCK_ANALYZE_RESULT = {
    "text" : "Great product!",
    "language_detected": "en",
    "sentiment":"positive",
    "sentiment_confidence":0.97,
    "intent":"praise",
    "intent_confidence":0.91,
    "sentiment_scores":{"negative":0.01,"neutral":0.02,"positive":0.97},
    "intent_scores":{"complaint":0.02 ,"query":0.03 ,"praise":0.91 ,"feedback":0.04},
    "processing_ms":42.0,

}

@pytest.fixture
def client():

    with patch("app.ml.pipeline.analyzer.SentimentAnalyzer.load"):
        from app.main import app
        from app.db.session import get_db
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from app.db.models import Base
        from sqlalchemy.pool import StaticPool

        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)

        def override_get_db():
            try:
                db = TestingSessionLocal()
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db

        app.state.analyzer = MagicMock()
        app.state.analyzer.model = MagicMock()
        app.state.analyzer.device = "cpu"
        app.state.analyzer.analyze.return_value = MOCK_ANALYZE_RESULT
        app.state.analyzer.analyze_batch.return_value = [MOCK_ANALYZE_RESULT]

        yield TestClient(app)
        app.dependency_overrides.clear()

def test_health_returns_ok(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_analyze_valid_request(client):

    response = client.post(
        "/api/v1/analyze",
        json={"text":"Great product!","language":"auto"},
    )
    assert response.status_code == 200
    data = response.json()

    result_data = data["result"]
    assert "sentiment" in result_data
    assert "intent" in result_data
    assert "sentiment_confidence" in result_data
    assert "intent_confidence" in result_data
    assert "sentiment_scores" in result_data 
    assert "intent_scores" in result_data
    assert "language" in result_data
    assert "processing_time_ms" in data

    assert set(result_data["sentiment_scores"].keys()) == {"positive", "neutral", "negative"}
    assert set(result_data["intent_scores"].keys()) == {"complaint", "query", "praise", "feedback"}

def test_analyze_empty_text_returns_422(client):
    """Empty string should be rejected by Pydantic min_length=1."""
    response = client.post("/api/v1/analyze", json={"text": ""})
    assert response.status_code == 422


def test_analyze_text_too_long_returns_422(client):
    """Text over 5000 chars should be rejected by Pydantic max_length=5000."""
    response = client.post("/api/v1/analyze", json={"text": "x" * 5001})
    assert response.status_code == 422


def test_analyze_missing_text_field_returns_422(client):
    """Request with no 'text' field should fail Pydantic validation."""
    response = client.post("/api/v1/analyze", json={"language": "en"})
    assert response.status_code == 422


# ── /batch validation ─────────────────────────────────────────────────────

def test_batch_submit_returns_202(client):
    """Valid batch should return 202 Accepted with a job_id."""
    with patch("app.ml.tasks.batch_task.analyze_batch_task.delay") as mock_delay:
        mock_delay.return_value = MagicMock(id="test-job-abc123")

        response = client.post(
            "/api/v1/batch",
            json={"texts": ["Good", "Bad", "Okay"]},
        )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["job_id"] == "test-job-abc123"
    assert data["status"] == "pending"


def test_batch_too_large_returns_422(client):
    """More than 500 texts should be rejected."""
    response = client.post(
        "/api/v1/batch",
        json={"texts": ["text"] * 501},
    )
    assert response.status_code == 422


def test_batch_empty_list_returns_422(client):
    """Empty texts list should be rejected by Pydantic min_length=1."""
    response = client.post("/api/v1/batch", json={"texts": []})
    assert response.status_code == 422


def test_root_returns_service_info(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["health"] == "/api/v1/health"


def test_analytics_returns_summary(client):
    client.post("/api/v1/analyze", json={"text": "Great product!", "language": "en"})
    response = client.get("/api/v1/analytics?days=7")
    assert response.status_code == 200
    data = response.json()
    assert data["total_analyzed"] >= 1
    assert "sentiment_distribution" in data
    assert "intent_distribution" in data


def test_batch_inprocess_fallback_without_celery(client):
    from app.core.config import settings
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.db.models import Base
    from app.main import app
    from app.db.session import get_db

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    prev_override = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_db
    original = settings.use_celery
    settings.use_celery = False
    try:
        with patch("app.api.routes.batch.SessionLocal", TestingSession):
            res = client.post("/api/v1/batch", json={"texts": ["Great product!"]})
            assert res.status_code == 202
            job_id = res.json()["job_id"]
            poll = client.get(f"/api/v1/batch/{job_id}")
            assert poll.status_code == 200
            assert poll.json()["status"] == "success"
            assert len(poll.json()["results"]) == 1
    finally:
        settings.use_celery = original
        if prev_override:
            app.dependency_overrides[get_db] = prev_override




