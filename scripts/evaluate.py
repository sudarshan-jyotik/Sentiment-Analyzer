import os
import sys
import json

# ── Path setup ────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import train_test_split

from app.ml.pipeline.analyzer import SentimentAnalyzer

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "processed", "train.csv")
MODEL_DIR    = os.environ["MODEL_DIR"]
CM_PATH      = os.path.join(MODEL_DIR, "confusion_matrices.png")
REPORT_PATH  = os.path.join(MODEL_DIR, "eval_report.json")

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
INTENT_LABELS    = ["complaint", "query", "praise", "feedback"]


def load_test_data():
    """
    Recreate the same 80/20 split used in training.
    random_state=42 ensures we get the exact same val set.
    """
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: {DATA_PATH} not found. Run prepare_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    df = df[df["sentiment"].isin(SENTIMENT_LABELS)]
    df = df[df["intent"].isin(INTENT_LABELS)]
    df = df.dropna(subset=["text"]).reset_index(drop=True)

    _, x_test, _, s_test, _, i_test = train_test_split(
        df["text"].tolist(),
        df["sentiment"].tolist(),
        df["intent"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"].tolist(),
    )
    print(f"Test set size: {len(x_test)} samples")
    return x_test, s_test, i_test


def run_evaluation():
    print("=" * 60)
    print("Evaluating fine-tuned MultiTaskSentimentModel")
    print("=" * 60)

    # ── Load model ────────────────────────────────────────────────────────
    print("\nLoading model...")
    analyzer = SentimentAnalyzer()
    analyzer.load()

    model_path = os.path.join(os.environ["MODEL_DIR"], "best_model.pt")
    if not os.path.exists(model_path):
        print(f"\nERROR: No trained model at {model_path}")
        print("Run scripts/train_model.py first.")
        sys.exit(1)

    # ── Load test data ────────────────────────────────────────────────────
    print("\nLoading test data...")
    x_test, s_true, i_true = load_test_data()

    # ── Run inference ─────────────────────────────────────────────────────
    print(f"\nRunning inference on {len(x_test)} samples...")
    print("(this may take a few minutes on CPU)")

    results    = analyzer.analyze_batch(x_test, batch_size=32)
    s_preds    = [r["sentiment"] for r in results]
    i_preds    = [r["intent"]    for r in results]
    s_conf_avg = sum(r["sentiment_confidence"] for r in results) / len(results)
    i_conf_avg = sum(r["intent_confidence"]    for r in results) / len(results)

    # ── Metrics ───────────────────────────────────────────────────────────
    s_f1  = f1_score(s_true, s_preds, average="weighted", zero_division=0)
    i_f1  = f1_score(i_true, i_preds, average="weighted", zero_division=0)
    s_acc = accuracy_score(s_true, s_preds)
    i_acc = accuracy_score(i_true, i_preds)

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Sentiment  F1 (weighted): {s_f1:.4f}")
    print(f"Sentiment  Accuracy:      {s_acc:.4f}")
    print(f"Sentiment  Avg confidence:{s_conf_avg:.4f}")
    print()
    print(f"Intent     F1 (weighted): {i_f1:.4f}")
    print(f"Intent     Accuracy:      {i_acc:.4f}")
    print(f"Intent     Avg confidence:{i_conf_avg:.4f}")
    print()

    print("Sentiment classification report:")
    print(classification_report(
        s_true, s_preds,
        labels=SENTIMENT_LABELS,
        zero_division=0,
    ))

    print("Intent classification report:")
    print(classification_report(
        i_true, i_preds,
        labels=INTENT_LABELS,
        zero_division=0,
    ))

    # ── Confusion matrices ────────────────────────────────────────────────
    print("Saving confusion matrices...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fine-tuned mBERT — Confusion Matrices", fontsize=14, fontweight="bold")

    for ax, true_labels, pred_labels, class_names, title in [
        (axes[0], s_true, s_preds, SENTIMENT_LABELS, f"Sentiment (F1={s_f1:.3f})"),
        (axes[1], i_true, i_preds, INTENT_LABELS,    f"Intent    (F1={i_f1:.3f})"),
    ]:
        cm = confusion_matrix(true_labels, pred_labels, labels=class_names)

        # Normalize to percentages for easier reading
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        sns.heatmap(
            cm_pct,
            annot=True,
            fmt=".1f",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cmap="Blues",
            vmin=0,
            vmax=100,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrices saved to: {CM_PATH}")

    # ── Save eval report ──────────────────────────────────────────────────
    report = {
        "test_size":            len(x_test),
        "sentiment_f1":         round(s_f1, 4),
        "sentiment_accuracy":   round(s_acc, 4),
        "sentiment_avg_conf":   round(s_conf_avg, 4),
        "intent_f1":            round(i_f1, 4),
        "intent_accuracy":      round(i_acc, 4),
        "intent_avg_conf":      round(i_conf_avg, 4),
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Eval report saved to:       {REPORT_PATH}")

    # ── Interpretation ────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    for task, f1 in [("Sentiment", s_f1), ("Intent", i_f1)]:
        if f1 >= 0.85:
            verdict = "Excellent — ready for production demo"
        elif f1 >= 0.75:
            verdict = "Good — acceptable for resume project"
        elif f1 >= 0.60:
            verdict = "Fair — try more epochs or more training data"
        else:
            verdict = "Low — check class imbalance or run prepare_data.py again"
        print(f"  {task} F1={f1:.3f}: {verdict}")

    print()
    print("Write these numbers in RESULTS.md.")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()
