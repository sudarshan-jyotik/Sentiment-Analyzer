import os
import sys
import json
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")
os.makedirs(os.environ["MODEL_DIR"], exist_ok=True)

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from collections import Counter

from app.ml.models.bert_multitask import MultiTaskSentimentModel

parser = argparse.ArgumentParser()
parser.add_argument("--epochs",        type=int,   default=8)
parser.add_argument("--batch_size",    type=int,   default=32)
parser.add_argument("--lr_bert",       type=float, default=2e-5)  # lower for BERT layers
parser.add_argument("--lr_head",       type=float, default=5e-5)  # higher for new head layers
parser.add_argument("--max_len",       type=int,   default=128)
parser.add_argument("--patience",      type=int,   default=3)     # early stopping
parser.add_argument("--label_smooth",  type=float, default=0.1)   # handles noisy heuristic labels
args = parser.parse_args()

DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "processed", "train.csv")
MODEL_DIR    = os.environ["MODEL_DIR"]
MODEL_PATH   = os.path.join(MODEL_DIR, "best_model.pt")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

SENTIMENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}
INTENT_MAP    = {"complaint": 0, "query": 1, "praise": 2, "feedback": 3}


# ── Dataset ───────────────────────────────────────────────────────────────

class SentimentDataset(Dataset):
    def __init__(self, texts, sentiments, intents, tokenizer, max_len):
        self.texts      = texts
        self.sentiments = sentiments
        self.intents    = intents
        self.tokenizer  = tokenizer
        self.max_len    = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":       enc["input_ids"].squeeze(0),
            "attention_mask":  enc["attention_mask"].squeeze(0),
            "sentiment_label": torch.tensor(self.sentiments[idx], dtype=torch.long),
            "intent_label":    torch.tensor(self.intents[idx],    dtype=torch.long),
        }


def compute_class_weights(labels: list, num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights.
    Rare classes get higher weight so model pays more attention to them.
    This directly fixes the neutral/feedback class weakness.
    """
    counts = Counter(labels)
    total  = len(labels)
    weights = []
    for i in range(num_classes):
        count = counts.get(i, 1)
        weights.append(total / (num_classes * count))
    w = torch.FloatTensor(weights)
    print(f"  Class weights: {[round(x,3) for x in w.tolist()]}")
    return w


def make_weighted_sampler(labels: list) -> WeightedRandomSampler:
    """
    Oversample minority classes during training.
    Neutral and feedback get sampled more often.
    """
    counts  = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: {DATA_PATH} not found. Run prepare_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    df = df[df["sentiment"].isin(SENTIMENT_MAP)]
    df = df[df["intent"].isin(INTENT_MAP)]
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().str.len() > 5].reset_index(drop=True)

    print(f"Loaded {len(df)} samples")
    print("Sentiment:", df["sentiment"].value_counts().to_dict())
    print("Intent:   ", df["intent"].value_counts().to_dict())
    return df


def train():
    print("=" * 65)
    print("Training v2 — with class weights + label smoothing + early stop")
    print("=" * 65)
    print(f"Device:        {DEVICE}")
    print(f"Epochs:        {args.epochs} (patience={args.patience})")
    print(f"Batch size:    {args.batch_size}")
    print(f"LR BERT:       {args.lr_bert}")
    print(f"LR heads:      {args.lr_head}")
    print(f"Label smooth:  {args.label_smooth}")
    print()

    df = load_data()

    texts      = df["text"].tolist()
    sentiments = [SENTIMENT_MAP[s] for s in df["sentiment"]]
    intents    = [INTENT_MAP[i]    for i in df["intent"]]

    x_tr, x_val, s_tr, s_val, i_tr, i_val = train_test_split(
        texts, sentiments, intents,
        test_size=0.2, random_state=42, stratify=sentiments,
    )

    print(f"Train: {len(x_tr)} | Val: {len(x_val)}")

    # ── Class weights ─────────────────────────────────────────────────────
    print("\nComputing class weights:")
    print("  Sentiment:")
    s_weights = compute_class_weights(s_tr, len(SENTIMENT_MAP)).to(DEVICE)
    print("  Intent:")
    i_weights = compute_class_weights(i_tr, len(INTENT_MAP)).to(DEVICE)

    # ── Tokenizer ─────────────────────────────────────────────────────────
    print("\nLoading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")

    train_ds = SentimentDataset(x_tr, s_tr, i_tr, tokenizer, args.max_len)
    val_ds   = SentimentDataset(x_val, s_val, i_val, tokenizer, args.max_len)

    # Weighted sampler — oversample minority classes
    sampler = make_weighted_sampler(s_tr)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,        # replaces shuffle=True
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    print("Loading model...")
    model = MultiTaskSentimentModel(
        model_name="bert-base-multilingual-cased",
        num_sentiment_classes=len(SENTIMENT_MAP),
        num_intent_classes=len(INTENT_MAP),
    ).to(DEVICE)

    # ── Discriminative learning rates ─────────────────────────────────────
    # BERT layers: low LR (don't destroy pre-trained knowledge)
    # Classification heads: high LR (they're new, need to learn fast)
    bert_params = list(model.bert.parameters())
    head_params = (
        list(model.sentiment_head.parameters()) +
        list(model.intent_head.parameters()) +
        list(model.dropout.parameters())
    )
    optimizer = torch.optim.AdamW([
        {"params": bert_params, "lr": args.lr_bert,  "weight_decay": 0.01},
        {"params": head_params, "lr": args.lr_head,  "weight_decay": 0.001},
    ])

    total_steps  = len(train_loader) * args.epochs
    warmup_steps = total_steps // 10
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # Label smoothing — prevents overconfidence on noisy heuristic labels
    # smoothing=0.1 means model targets 0.9 for correct class, 0.033 for others
    s_criterion = nn.CrossEntropyLoss(weight=s_weights, label_smoothing=args.label_smooth)
    i_criterion = nn.CrossEntropyLoss(weight=i_weights, label_smoothing=args.label_smooth)

    # ── Training loop with early stopping ────────────────────────────────
    best_avg_f1     = 0.0
    patience_count  = 0
    metrics_history = []

    print(f"\nStarting training...")
    print("-" * 65)

    for epoch in range(args.epochs):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        total_loss  = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            s_labels  = batch["sentiment_label"].to(DEVICE)
            i_labels  = batch["intent_label"].to(DEVICE)

            optimizer.zero_grad()
            s_logits, i_logits = model(input_ids, attn_mask)

            s_loss = s_criterion(s_logits, s_labels)
            i_loss = i_criterion(i_logits, i_labels)
            loss   = s_loss + i_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss  += loss.item()
            num_batches += 1

            if (batch_idx + 1) % 50 == 0:
                avg = total_loss / num_batches
                print(f"  Epoch {epoch+1} | batch {batch_idx+1}/{len(train_loader)} | loss {avg:.4f}")

        avg_loss = total_loss / num_batches

        # ── Validate ────────────────────────────────────────────────────
        model.eval()
        s_preds, s_true = [], []
        i_preds, i_true = [], []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attn_mask = batch["attention_mask"].to(DEVICE)
                s_logits, i_logits = model(input_ids, attn_mask)
                s_preds.extend(s_logits.argmax(1).cpu().numpy())
                s_true.extend(batch["sentiment_label"].numpy())
                i_preds.extend(i_logits.argmax(1).cpu().numpy())
                i_true.extend(batch["intent_label"].numpy())

        s_f1   = f1_score(s_true, s_preds, average="weighted", zero_division=0)
        i_f1   = f1_score(i_true, i_preds, average="weighted", zero_division=0)
        avg_f1 = (s_f1 + i_f1) / 2

        improved = avg_f1 > best_avg_f1
        marker   = " <- saved best" if improved else ""

        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"loss {avg_loss:.4f} | "
            f"s_f1 {s_f1:.4f} | "
            f"i_f1 {i_f1:.4f} | "
            f"avg {avg_f1:.4f}{marker}"
        )

        if improved:
            best_avg_f1    = avg_f1
            patience_count = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_count += 1
            print(f"  No improvement ({patience_count}/{args.patience})")
            if patience_count >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        metrics_history.append({
            "epoch":        epoch + 1,
            "train_loss":   round(avg_loss, 4),
            "sentiment_f1": round(s_f1, 4),
            "intent_f1":    round(i_f1, 4),
            "avg_f1":       round(avg_f1, 4),
        })

    # ── Save tokenizer + metrics ──────────────────────────────────────────
    tok_path = os.path.join(MODEL_DIR, "tokenizer")
    os.makedirs(tok_path, exist_ok=True)
    tokenizer.save_pretrained(tok_path)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_history, f, indent=2)

    print()
    print("=" * 65)
    print(f"Best avg F1: {best_avg_f1:.4f}")
    print(f"Model:       {MODEL_PATH}")
    print()
    print("Sentiment report (final epoch val set):")
    print(classification_report(
        s_true, s_preds,
        target_names=list(SENTIMENT_MAP.keys()),
        zero_division=0,
    ))
    print("Intent report (final epoch val set):")
    print(classification_report(
        i_true, i_preds,
        target_names=list(INTENT_MAP.keys()),
        zero_division=0,
    ))
    print("Run scripts/evaluate.py to regenerate confusion matrices.")
    print("=" * 65)


if __name__ == "__main__":
    train()
