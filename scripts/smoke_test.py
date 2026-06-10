import sys
import httpx

BASE = "http://localhost:8000/api/v1"
PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        print(f"  PASS  {name}")
        PASS += 1
    else:
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))
        FAIL += 1


print("=" * 55)
print("Smoke test — all endpoints")
print("=" * 55)

# ── Health ────────────────────────────────────────────────────────
print("\n[ Health ]")
try:
    r = httpx.get(f"{BASE}/health", timeout=5)
    check("GET /health returns 200",        r.status_code == 200)
    check("status == ok",                   r.json().get("status") == "ok")
    check("model_loaded == true",           r.json().get("model_loaded") is True)
    check("device present",                 "device" in r.json())
except Exception as e:
    print(f"  FAIL  Cannot reach API: {e}")
    print("  Start uvicorn first: cd backend && uvicorn app.main:app --reload --port 8000")
    sys.exit(1)

# ── Analyze ───────────────────────────────────────────────────────
print("\n[ POST /analyze ]")
try:
    r = httpx.post(f"{BASE}/analyze",
                   json={"text": "This product is absolutely amazing!"},
                   timeout=30)
    check("returns 200",                    r.status_code == 200)
    data = r.json()
    check("has result field",               "result" in data)
    check("has processing_time_ms",         "processing_time_ms" in data)
    result = data.get("result", {})
    check("sentiment is valid",             result.get("sentiment") in ["positive","neutral","negative"])
    check("intent is valid",                result.get("intent") in ["complaint","query","praise","feedback"])
    check("sentiment_confidence in [0,1]",  0 <= result.get("sentiment_confidence", -1) <= 1)
    check("language detected",              result.get("language") is not None)
    check("sentiment_scores has 3 keys",    len(result.get("sentiment_scores", {})) == 3)
    check("intent_scores has 4 keys",       len(result.get("intent_scores", {})) == 4)

    # Empty text
    r2 = httpx.post(f"{BASE}/analyze", json={"text": ""}, timeout=5)
    check("empty text returns 422",         r2.status_code == 422)

    # Too long
    r3 = httpx.post(f"{BASE}/analyze", json={"text": "x" * 5001}, timeout=5)
    check("text>5000 returns 422",          r3.status_code == 422)

    # Whitespace stripping
    r4 = httpx.post(f"{BASE}/analyze", json={"text": "  Great!  "}, timeout=30)
    check("strips whitespace (200)",        r4.status_code == 200)

    # Multilingual
    r5 = httpx.post(f"{BASE}/analyze", json={"text": "Das Produkt ist fantastisch!"}, timeout=30)
    check("German text returns 200",        r5.status_code == 200)

except Exception as e:
    print(f"  ERROR: {e}")

# ── Analytics ─────────────────────────────────────────────────────
print("\n[ GET /analytics ]")
try:
    r = httpx.get(f"{BASE}/analytics?days=7", timeout=10)
    check("returns 200",                    r.status_code == 200)
    data = r.json()
    check("has total_analyzed",             "total_analyzed" in data)
    check("has sentiment_distribution",     "sentiment_distribution" in data)
    check("has intent_distribution",        "intent_distribution" in data)
    check("has top_languages",              "top_languages" in data)
    check("has avg_confidence",             "avg_confidence" in data)
    check("period_days == 7",               data.get("period_days") == 7)
except Exception as e:
    print(f"  ERROR: {e}")

# ── Batch (basic — no worker needed) ─────────────────────────────
print("\n[ POST /batch — submit only ]")
try:
    r = httpx.post(f"{BASE}/batch",
                   json={"texts": ["Good", "Bad", "Neutral"]},
                   timeout=10)
    check("returns 202",                    r.status_code == 202)
    data = r.json()
    check("has job_id",                     "job_id" in data)
    check("status == pending",              data.get("status") == "pending")
    check("has message",                    "message" in data)
    job_id = data.get("job_id", "")

    # Too large
    r2 = httpx.post(f"{BASE}/batch", json={"texts": ["x"] * 501}, timeout=5)
    check("501 texts returns 422",          r2.status_code == 422)

    # Empty list
    r3 = httpx.post(f"{BASE}/batch", json={"texts": []}, timeout=5)
    check("empty list returns 422",         r3.status_code == 422)

    # Poll status
    if job_id:
        r4 = httpx.get(f"{BASE}/batch/{job_id}", timeout=10)
        check("GET /batch/{id} returns 200",r4.status_code == 200)
        check("has status field",           "status" in r4.json())

    # Non-existent job
    r5 = httpx.get(f"{BASE}/batch/non-existent-id-12345", timeout=5)
    check("unknown job_id returns 404",     r5.status_code == 404)

except Exception as e:
    print(f"  ERROR: {e}")

# ── Summary ───────────────────────────────────────────────────────
print()
print("=" * 55)
print(f"Results: {PASS} passed, {FAIL} failed")
if FAIL == 0:
    print("ALL SMOKE TESTS PASSED")
    print("Ready for Day 11 deployment.")
else:
    print(f"{FAIL} test(s) failed — fix before deploying.")
print("=" * 55)
