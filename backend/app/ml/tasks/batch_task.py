import httpx
from datetime import datetime
from celery import Task

from app.core.celery_app import celery_app


class ModelTask(Task):
    """
    Custom Celery Task base class with lazy model loading.

    How it works:
        _analyzer is a class-level attribute (shared across all task calls
        in the same worker process). It starts as None.

        The @property analyzer checks if _analyzer is None on first access,
        loads the model, then returns it. Every subsequent task call in the
        same worker reuses the already-loaded model.

    Why this matters:
        Without this, celery would call SentimentAnalyzer().load() for
        every single task — reloading 400MB of BERT weights each time.
        With this, it loads once and stays in memory for the lifetime
        of the worker process.
    """
    _analyzer = None   # class-level — shared across all instances in this process

    @property
    def analyzer(self):
        if self._analyzer is None:
            from app.ml.pipeline.analyzer import SentimentAnalyzer
            self._analyzer = SentimentAnalyzer()
            self._analyzer.load()
            print("ModelTask: model loaded into worker process")
        return self._analyzer


@celery_app.task(
    bind=True,                  # gives access to self (the task instance)
    base=ModelTask,             # use our custom base with lazy model loading
    name="tasks.analyze_batch",
    max_retries=3,              # retry up to 3 times on failure
    default_retry_delay=5,      # wait 5 seconds between retries
)
def analyze_batch_task(self, texts: list, callback_url: str = None) -> dict:
    """
    Celery task that runs batch sentiment + intent analysis.

    Args:
        texts:        List of text strings to analyze.
        callback_url: Optional webhook URL. If provided, POSTs results
                      here when done (useful for long jobs).

    Returns:
        dict with keys: status, total, completed, results, completed_at
        This dict is stored in Redis and retrieved via AsyncResult.result

    State flow:
        PENDING → STARTED (when worker picks it up) → SUCCESS | FAILURE
    """
    try:
        total = len(texts)

        # Update state to STARTED so polling shows progress
        self.update_state(
            state="STARTED",
            meta={"completed": 0, "total": total},
        )

        # Run inference using the shared model (loaded once per worker)
        results = self.analyzer.analyze_batch(texts)

        # Optional webhook callback
        if callback_url:
            try:
                httpx.post(
                    callback_url,
                    json={
                        "job_id":  self.request.id,
                        "status":  "success",
                        "total":   total,
                        "results": results,
                    },
                    timeout=10,
                )
            except Exception as e:
                # Don't fail the whole task if webhook fails
                print(f"Webhook callback failed: {e}")

        return {
            "status":       "success",
            "total":        total,
            "completed":    len(results),
            "results":      results,
            "completed_at": datetime.utcnow().isoformat(),
        }

    except Exception as exc:
        # Retry on failure (up to max_retries times)
        raise self.retry(exc=exc)
