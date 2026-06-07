import httpx
from datetime import datetime
from celery import Task
from app.core.celery_app import celery_app
from app.ml.pipeline.analyzer import SentimentAnalyzer
from app.core.config import settings


class ModelTask(Task):
    """
    Custom Celery Task base that lazy-loads the ML model once per worker process.
    Avoids re-loading weights on every task call.
    """
    _analyzer = None

    @property
    def analyzer(self) -> SentimentAnalyzer:
        if self._analyzer is None:
            self._analyzer = SentimentAnalyzer()
            self._analyzer.load()
        return self._analyzer


@celery_app.task(
    bind=True,
    base=ModelTask,
    name="tasks.analyze_batch",
    max_retries=3,
    default_retry_delay=5,
)
def analyze_batch_task(self, texts: list[str], callback_url: str = None) -> dict:
    """
    Celery task that runs batch sentiment+intent analysis.
    Results are stored in the task result backend (Redis).
    Optionally POSTs results to a webhook callback_url.
    """
    try:
        self.update_state(state="STARTED", meta={"completed": 0, "total": len(texts)})

        results = self.analyzer.analyze_batch(texts)

        # Optionally fire webhook
        if callback_url:
            try:
                httpx.post(
                    callback_url,
                    json={"job_id": self.request.id, "results": results},
                    timeout=10,
                )
            except Exception:
                pass  # don't fail the task if webhook fails

        return {
            "status": "success",
            "total": len(texts),
            "completed": len(results),
            "results": results,
            "completed_at": datetime.utcnow().isoformat(),
        }

    except Exception as exc:
        raise self.retry(exc=exc)
