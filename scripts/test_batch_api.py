"""
Day 8 - scripts/test_batch_api.py
End-to-end test for the full async batch pipeline.

Run with API + Redis + Celery worker all running:
    Terminal 1: cd backend && uvicorn app.main:app --reload --port 8000
    Terminal 2: scripts\\start_worker.bat
    Terminal 3: python scripts/test_batch_api.py
"""
import time
import httpx
import sys

BASE_URL = "http://localhost:8000/api/v1"

TEXTS = [
    "This product is absolutely amazing, best purchase ever!",
    "Terrible quality, broke after one day. Complete waste of money.",
    "How do I return this item? What is the return policy?",
    "Works as described, decent value for money.",
    "Very disappointed, not what I expected at all.",
    "Das Produkt ist fantastisch, sehr empfehlenswert!",
    "Produit excellent, je suis tres satisfait!",
    "Producto increible, lo recomiendo totalmente.",
]

print("=" * 60)
print("Day 8 - Batch API End-to-End Test")
print("=" * 60)

# ── Step 1: Health check ──────────────────────────────────────────
print("\nStep 1: Health check")
try:
    r = httpx.get(f"{BASE_URL}/health", timeout=5)
    r.raise_for_status()
    data = r.json()
    print(f"  Status:       {data['status']}")
    print(f"  Model loaded: {data['model_loaded']}")
    print(f"  Device:       {data['device']}")
    if not data["model_loaded"]:
        print("  ERROR: Model not loaded. Start the API first.")
        sys.exit(1)
except Exception as e:
    print(f"  ERROR: {e}")
    print("  Make sure uvicorn is running on port 8000")
    sys.exit(1)

# ── Step 2: Single analyze ────────────────────────────────────────
print("\nStep 2: Single /analyze test")
r = httpx.post(f"{BASE_URL}/analyze", json={"text": "This is amazing!"}, timeout=30)
r.raise_for_status()
result = r.json()
print(f"  Sentiment: {result['result']['sentiment']} ({result['result']['sentiment_confidence']*100:.1f}%)")
print(f"  Intent:    {result['result']['intent']}")
print(f"  Time:      {result['processing_time_ms']:.1f}ms")
print("  /analyze working")

# ── Step 3: Submit batch ──────────────────────────────────────────
print(f"\nStep 3: Submit batch of {len(TEXTS)} texts")
r = httpx.post(f"{BASE_URL}/batch", json={"texts": TEXTS}, timeout=10)
r.raise_for_status()
batch_data = r.json()
job_id = batch_data["job_id"]
print(f"  Status code: {r.status_code} (202 expected)")
print(f"  Job ID:      {job_id}")
print(f"  Status:      {batch_data['status']}")

# ── Step 4: Poll until done ───────────────────────────────────────
print(f"\nStep 4: Polling GET /batch/{job_id[:8]}...")
max_wait = 120
interval = 2
elapsed  = 0
final_data = None

while elapsed < max_wait:
    r = httpx.get(f"{BASE_URL}/batch/{job_id}", timeout=10)
    r.raise_for_status()
    poll = r.json()
    print(f"  [{elapsed:3d}s] status={poll['status']} progress={poll['progress']}%")

    if poll["status"] == "success":
        final_data = poll
        break
    elif poll["status"] == "failure":
        print(f"  FAILED: {poll.get('error')}")
        print("  Is the Celery worker running? Run: scripts\\start_worker.bat")
        sys.exit(1)

    time.sleep(interval)
    elapsed += interval
else:
    print(f"\n  Timed out after {max_wait}s.")
    print("  Is the Celery worker running? Run: scripts\\start_worker.bat")
    sys.exit(1)

# ── Step 5: Verify results ────────────────────────────────────────
print(f"\nStep 5: Verify results")
results = final_data["results"]
print(f"  Expected: {len(TEXTS)} | Got: {len(results)}")
assert len(results) == len(TEXTS), "Result count mismatch!"

print(f"\n  {'Text':<45} {'Sentiment':>9} {'Intent':>10} {'Lang':>5}")
print(f"  {'-'*45} {'-'*9} {'-'*10} {'-'*5}")
for res in results:
    td = res["text"][:43] + ".." if len(res["text"]) > 43 else res["text"]
    print(f"  {td:<45} {res['sentiment']:>9} {res['intent']:>10} {res['language_detected']:>5}")

# ── Step 6: Analytics ─────────────────────────────────────────────
print(f"\nStep 6: GET /analytics")
r = httpx.get(f"{BASE_URL}/analytics?days=1", timeout=10)
r.raise_for_status()
analytics = r.json()
print(f"  Total analyzed: {analytics['total_analyzed']}")
print(f"  Sentiment:      {analytics['sentiment_distribution']}")
print(f"  Intent:         {analytics['intent_distribution']}")
print(f"  Avg confidence: {analytics['avg_confidence']}")

print()
print("=" * 60)
print("ALL DAY 8 TESTS PASSED")
print("Move to Day 9: Streamlit dashboard.")
print("=" * 60)
