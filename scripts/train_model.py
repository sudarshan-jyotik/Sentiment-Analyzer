import os
import sys
import json
import argparse

# ── Path setup — must happen before any app imports ───────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

# Point model_dir to local data/models folder (works on Windows + Linux)
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")
os.makedirs(os.environ["MODEL_DIR"], exist_ok=True)

# ── Imports ───────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split

from app.ml.models.bert_multitask import MultiTaskSentimentModel

# ── Args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Fine-tune mBERT for sentiment + intent")
parser.add_argument("--epochs",     type=int,   default=5,    help="Number of training epochs")
parser.add_argument("--batch_size", type=int,   default=16,   help="Batch size (reduce to 8 if OOM)")
parser.add_argument("--lr",         type=float, default=2e-5, help="Learning rate")
parser.add_argument("--max_len",    type=int,   default=128,  help="Max token sequence length")
args = parser.parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(PROJECT_ROOT, "data", "processed", "train.csv")
MODEL_DIR  = os.environ["MODEL_DIR"]
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pt")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Label mappings ────────────────────────────────────────────────────────
# ORDER MATTERS — index must match model output neuron index
SENTIMENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}
INTENT_MAP    = {"complaint": 0, "query": 1, "praise": 2, "feedback": 3}

# Reverse maps for reporting
IDX_TO_SENTIMENT = {v: k for k, v in SENTIMENT_MAP.items()}
IDX_TO_INTENT    = {v: k for k, v in INTENT_MAP.items()}


# ── Dataset class ─────────────────────────────────────────────────────────

class SentimentDataset(Dataset):
    """
    PyTorch Dataset that tokenizes texts and returns tensors.

    Each __getitem__ returns a dict with:
        input_ids:       (max_len,)  int tensor
        attention_mask:  (max_len,)  int tensor
        sentiment_label: scalar int tensor
        intent_label:    scalar int tensor
    """

    def __init__(
        self,
        texts: list,
        sentiments: list,
        intents: list,
        tokenizer: BertTokenizer,
        max_len: int,
    ):
        self.texts      = texts
        self.sentiments = sentiments
        self.intents    = intents
        self.tokenizer  = tokenizer
        self.max_len    = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            # squeeze(0) removes the batch dimension added by return_tensors='pt'
            # shape goes from (1, max_len) → (max_len,)
            "input_ids":       encoding["input_ids"].squeeze(0),
            "attention_mask":  encoding["attention_mask"].squeeze(0),
            "sentiment_label": torch.tensor(self.sentiments[idx], dtype=torch.long),
            "intent_label":    torch.tensor(self.intents[idx],    dtype=torch.long),
        }


# ── Data loading ──────────────────────────────────────────────────────────

def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: {DATA_PATH} not found.")
        print("Run scripts/prepare_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)

    # Validate required columns
    required = {"text", "sentiment", "intent"}
    missing  = required - set(df.columns)
    if missing:
        print(f"ERROR: train.csv is missing columns: {missing}")
        sys.exit(1)

    # Drop rows with invalid labels
    df = df[df["sentiment"].isin(SENTIMENT_MAP.keys())]
    df = df[df["intent"].isin(INTENT_MAP.keys())]
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().str.len() > 5]
    df = df.reset_index(drop=True)

    print(f"Loaded {len(df)} samples from {DATA_PATH}")
    print("Sentiment distribution:")
    print(df["sentiment"].value_counts().to_string())
    print("Intent distribution:")
    print(df["intent"].value_counts().to_string())

    return df


# ── Training ──────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("Training MultiTaskSentimentModel")
    print("=" * 60)
    print(f"Device:     {DEVICE}")
    print(f"Epochs:     {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"LR:         {args.lr}")
    print(f"Max len:    {args.max_len}")
    print()

    # ── Load data ─────────────────────────────────────────────────────────
    df = load_data()

    texts      = df["text"].tolist()
    sentiments = [SENTIMENT_MAP[s] for s in df["sentiment"]]
    intents    = [INTENT_MAP[i]    for i in df["intent"]]

    # 80/20 train/val split, stratified by sentiment
    (x_train, x_val,
     s_train, s_val,
     i_train, i_val) = train_test_split(
        texts, sentiments, intents,
        test_size=0.2,
        random_state=42,
        stratify=sentiments,   # ensures class balance in both splits
    )

    print(f"\nTrain: {len(x_train)} | Val: {len(x_val)}")

    # ── Tokenizer ─────────────────────────────────────────────────────────
    print("\nLoading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")

    # ── Datasets + DataLoaders ────────────────────────────────────────────
    train_ds = SentimentDataset(x_train, s_train, i_train, tokenizer, args.max_len)
    val_ds   = SentimentDataset(x_val,   s_val,   i_val,   tokenizer, args.max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,    # 0 = no multiprocessing (safest on Windows)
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

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,   # L2 regularization
    )

    total_steps   = len(train_loader) * args.epochs
    warmup_steps  = total_steps // 10   # 10% warmup

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    criterion = nn.CrossEntropyLoss()

    # ── Training loop ─────────────────────────────────────────────────────
    best_avg_f1 = 0.0
    metrics_history = []

    print(f"\nStarting training for {args.epochs} epochs...")
    print("-" * 60)

    for epoch in range(args.epochs):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        total_loss   = 0.0
        num_batches  = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids  = batch["input_ids"].to(DEVICE)
            attn_mask  = batch["attention_mask"].to(DEVICE)
            s_labels   = batch["sentiment_label"].to(DEVICE)
            i_labels   = batch["intent_label"].to(DEVICE)

            optimizer.zero_grad()

            s_logits, i_logits = model(input_ids, attn_mask)

            # Combined loss — equal weight on both tasks
            # If one task is more important, change weights: e.g. 0.6 * s_loss + 0.4 * i_loss
            s_loss = criterion(s_logits, s_labels)
            i_loss = criterion(i_logits, i_labels)
            loss   = s_loss + i_loss

            loss.backward()

            # Gradient clipping — prevents exploding gradients with BERT
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            total_loss  += loss.item()
            num_batches += 1

            # Progress every 50 batches
            if (batch_idx + 1) % 50 == 0:
                avg = total_loss / num_batches
                print(f"  Epoch {epoch+1} | batch {batch_idx+1}/{len(train_loader)} | loss {avg:.4f}")

        avg_train_loss = total_loss / num_batches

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

        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"loss {avg_train_loss:.4f} | "
            f"sentiment_f1 {s_f1:.4f} | "
            f"intent_f1 {i_f1:.4f} | "
            f"avg_f1 {avg_f1:.4f}",
            end="",
        )

        # Save best model
        if avg_f1 > best_avg_f1:
            best_avg_f1 = avg_f1
            torch.save(model.state_dict(), MODEL_PATH)
            print("  ← saved best")
        else:
            print()

        metrics_history.append({
            "epoch":        epoch + 1,
            "train_loss":   round(avg_train_loss, 4),
            "sentiment_f1": round(s_f1, 4),
            "intent_f1":    round(i_f1, 4),
            "avg_f1":       round(avg_f1, 4),
        })

    # ── Save tokenizer + metrics ───────────────────────────────────────────
    tokenizer_path = os.path.join(MODEL_DIR, "tokenizer")
    os.makedirs(tokenizer_path, exist_ok=True)
    tokenizer.save_pretrained(tokenizer_path)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_history, f, indent=2)

    # ── Final reports ──────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print(f"Training complete. Best avg F1: {best_avg_f1:.4f}")
    print(f"Model saved to:    {MODEL_PATH}")
    print(f"Tokenizer saved:   {tokenizer_path}")
    print(f"Metrics saved:     {METRICS_PATH}")
    print()

    print("Final sentiment classification report:")
    print(classification_report(
        s_true, s_preds,
        target_names=list(SENTIMENT_MAP.keys()),
        zero_division=0,
    ))

    print("Final intent classification report:")
    print(classification_report(
        i_true, i_preds,
        target_names=list(INTENT_MAP.keys()),
        zero_division=0,
    ))

    print()
    print("Run scripts/evaluate.py to generate confusion matrices.")
    print("=" * 60)


if __name__ == "__main__":
    train()
