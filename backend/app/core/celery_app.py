from celery import Celery
from app.core.config import settings


celery_app = Celery(
    "sentiment_analyzer",
    broker=settings.redis_url,      # Redis receives the task message
    backend=settings.redis_url,     # Redis stores the result
    include=["app.ml.tasks.batch_task"],  # auto-discover this task module
)

celery_app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Reliability
    task_track_started=True,      # task state goes PENDING → STARTED → SUCCESS
    task_acks_late=True,          # re-queue task if worker crashes mid-execution
    worker_prefetch_multiplier=1, # worker takes 1 task at a time (fair distribution)

    # Result expiry — job results deleted from Redis after 1 hour
    result_expires=3600,
)