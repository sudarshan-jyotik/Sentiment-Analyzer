import sys
import os
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")

# ── Test 1: Redis connection ──────────────────────────────────────────────
print("=" * 55)
print("TEST 1: Redis connection")
print("=" * 55)

try:
    import redis
    from app.core.config import settings

    r = redis.from_url(settings.redis_url)
    r.ping()
    print("  Redis connection: OK")
    print(f"  Redis URL: {settings.redis_url}")
except Exception as e:
    print(f"  Redis connection FAILED: {e}")
    print()
    print("  Fix: Start Redis before running this test.")
    print("  Windows: Use Docker:  docker run -d -p 6379:6379 redis:7-alpine")
    print("  Or download Redis for Windows from: https://github.com/tporadowski/redis/releases")
    sys.exit(1)

# ── Test 2: Dispatch a task ───────────────────────────────────────────────
print()
print("=" * 55)
print("TEST 2: Dispatch batch task")
print("=" * 55)

from app.ml.tasks.batch_task import analyze_batch_task

test_texts = [
    "This product is absolutely amazing!",
    "Terrible quality, broke after one day.",
    "How do I return this item?",
]

task = analyze_batch_task.delay(texts=test_texts)
print(f"  Task dispatched — job_id: {task.id}")

# ── Test 3: Poll status ───────────────────────────────────────────────────
print()
print("=" * 55)
print("TEST 3: Poll task status")
print("=" * 55)

from celery.result import AsyncResult
from app.core.celery_app import celery_app

max_wait  = 120   # seconds
poll_interval = 2
elapsed   = 0

while elapsed < max_wait:
    result = AsyncResult(task.id, app=celery_app)
    print(f"  [{elapsed:3d}s] Status: {result.state}")

    if result.state == "SUCCESS":
        data = result.result
        print()
        print("  Task completed successfully!")
        print(f"  Total texts:    {data['total']}")
        print(f"  Completed:      {data['completed']}")
        print(f"  Results count:  {len(data['results'])}")
        print()

        # Print each result
        for i, r in enumerate(data["results"]):
            print(
                f"  [{i}] sentiment={r['sentiment']:8s} "
                f"intent={r['intent']:10s} "
                f"lang={r['language_detected']:3s}  "
                f"text={r['text'][:40]!r}"
            )
        break

    elif result.state == "FAILURE":
        print(f"  Task FAILED: {result.result}")
        sys.exit(1)

    time.sleep(poll_interval)
    elapsed += poll_interval

else:
    print(f"  Timed out after {max_wait}s waiting for task.")
    print("  Is the Celery worker running?")
    print("  Run: cd backend && celery -A app.core.celery_app worker --loglevel=info")
    sys.exit(1)

# ── Test 4: Verify result structure ──────────────────────────────────────
print()
print("=" * 55)
print("TEST 4: Verify result structure")
print("=" * 55)

assert len(data["results"]) == 3, "Should have 3 results"
print("  Result count matches input count: OK")

first = data["results"][0]
required_keys = [
    "text", "sentiment", "sentiment_confidence",
    "sentiment_scores", "intent", "intent_confidence",
    "intent_scores", "language_detected",
]
for key in required_keys:
    assert key in first, f"Missing key in result: {key}"
print(f"  All {len(required_keys)} required keys present: OK")

assert first["sentiment"] in ["positive", "neutral", "negative"]
print("  Sentiment value is valid: OK")

assert first["intent"] in ["complaint", "query", "praise", "feedback"]
print("  Intent value is valid: OK")

assert 0.0 <= first["sentiment_confidence"] <= 1.0
print("  Confidence in [0,1]: OK")

print()
print("=" * 55)
print("ALL CELERY TESTS PASSED")
print("Day 7 complete. Move to Day 8: batch + jobs API routes.")
print("=" * 55)
