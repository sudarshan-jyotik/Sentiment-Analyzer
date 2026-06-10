import os 
import sys 

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
PASS = 0 
FAIL = 0
WARN = 0

def ok(msg):
    global PASS; PASS += 1 ; print(f" PASS {msg}")

def fail(msg):
    global FAIL; FAIL += 1 ;print(f" FAIL {msg}")

def warn(msg):
    global WARN; WARN += 1 ; print(f" WARN {msg}")

print("=" * 60)
print("Pre-deployment checklist")
print("=" * 60)

print("\n[ Required files ]")
required = [
    "README.md",
    "RESULTS.md",
    ".gitignore",
    ".env.example",
    "docker-compose.yml",
    "backend/requirements.txt",
    "backend/Dockerfile",
    "backend/app/main.py",
    "backend/app/core/config.py",
    "backend/app/core/celery_app.py",
    "backend/app/schemas/schemas.py",
    "backend/app/db/models.py",
    "backend/app/db/session.py",
    "backend/app/ml/models/bert_multitask.py",
    "backend/app/ml/pipeline/analyzer.py",
    "backend/app/ml/tasks/batch_task.py",
    "backend/app/api/routes/analyze.py",
    "backend/app/api/routes/batch.py",
    "backend/app/api/routes/jobs.py",
    "backend/app/api/routes/health.py",
    "backend/tests/test_api.py",
    "frontend/app/dashboard.py",
    "frontend/requirements.txt",
]
for f in required:
    path = os.apth.join(PROJECT_ROOT , f)
    if os.path.exists(path):
        ok(f)
    else:
        fail(f"MISSING: {f}")
    
print("\n[Model files]")
model_dir = os.path.join(PROJECT_ROOT,"data","models")

if os.path.exists(os.path.join(model_dir , "best_model.pt")):
    size_mb = os.path.getsize(os.path.join(model_dir,"best_model.pt")) /1e6
    ok(f"best_model.pt exists ({size_mb:.of} MB)")
else:
    fail("best_model.pt missing - run train_model_v3.py filrst")

tok_path = os.path.join(model_dir,"tokenizer")
if os.path.exists(tok_path) and len(os.listdir(tok_path)) > 0:
    ok("tokenizer / folder has files  ")
else:
    fail("tokenizer / folder empty - run train_model_v3.py first")

if os.path.exists(os.path.join(model_dir,"eval_report.json")):
    import json
    with open(os.path.join(model_dir,"eval_report.json")) as f:
        report = json.load(f)
    s_f1 = report.get("sentiment_f1",0)
    i_f1 = report.get("intent_f1",0)
    if s_f1 >= 0.75 and i_f1 >= 0.70:
        ok(f"eval_report.json: sentiment_f1={s_f1}, intent_f1={i_f1}")
    else:
        warn(f"Low F1 scores : sentiment_f1 = {s_f1},intent_f1 ={i_f1}")
else:
    warn("eval_report.json missing - run evaluate.py first ")

print("\n[Environment config ]")
env_example = os.path.join(PROJECT_ROOT,".env.example")
env_actual = os.path.join(PROJECT_ROOT,".env")

if os.path.exists(env_example):
    ok(">env.example exists ")
else:
    fail(".env.example missing")

if os.path.exists(env_actual):
    with open(env_actual) as f:
        content = f.read()
    if "change-me" in content or "your-secret" in content:
        warn(".env has placeholder secret_key — update before production")
    else:
        ok(".env exists (not committed — good)")

print("\n[ Git hygiene ]")
gitignore = os.path.join(PROJECT_ROOT, ".gitignore")
if os.path.exists(gitignore):
    with open(gitignore) as f:
        content = f.read()
    checks = [(".env", "env"), ("best_model.pt", "model weights"),
              ("__pycache__", "pycache"), ("myvenv", "venv")]
    for pattern, label in checks:
        if pattern in content:
            ok(f".gitignore covers {label}")
        else:
            warn(f".gitignore missing pattern for {label}")

print("\n[ README quality ]")
readme = os.path.join(PROJECT_ROOT, "README.md")
if os.path.exists(readme):
    with open(readme) as f:
        content = f.read()
    sections = ["Problem Statement", "Results", "Quick Start", "Architecture", "Stack"]
    for s in sections:
        if s in content:
            ok(f"README has '{s}' section")
        else:
            warn(f"README missing '{s}' section")

print()
print("=" * 60)
print(f"PASS: {PASS}  WARN: {WARN}  FAIL: {FAIL}")
if FAIL == 0 and WARN == 0:
    print("All checks passed. Ready to push to GitHub.")
elif FAIL == 0:
    print(f"{WARN} warning(s) — fix if possible, then push.")
else:
    print(f"{FAIL} failure(s) — fix before pushing to GitHub.")
print("=" * 60)
