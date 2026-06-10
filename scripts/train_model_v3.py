import os, sys, json, argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")
os.makedirs(os.environ["MODEL_DIR"], exist_ok=True)

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from collections import Counter

from app.ml.models.bert_multitask import MultiTaskSentimentModel

parser = argparse.ArgumentParser()
parser.add_argument("--epochs",       type=int,   default=10)
parser.add_argument("--batch_size",   type=int,   default=32)
parser.add_argument("--lr_bert",      type=float, default=2e-5)
parser.add_argument("--lr_head",      type=float, default=1e-4)
parser.add_argument("--max_len",      type=int,   default=128)
parser.add_argument("--patience",     type=int,   default=4)
parser.add_argument("--label_smooth", type=float, default=0.05)
args = parser.parse_args()

DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "processed", "train.csv")
MODEL_DIR    = os.environ["MODEL_DIR"]
MODEL_PATH   = os.path.join(MODEL_DIR, "best_model.pt")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

SENTIMENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}
INTENT_MAP    = {"complaint": 0, "query": 1, "praise": 2, "feedback": 3}


class SentimentDataset(Dataset):
    def __init__(self, texts, sentiments, intents, tokenizer, max_len):
        self.texts = texts; self.sentiments = sentiments
        self.intents = intents; self.tokenizer = tokenizer; self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], max_length=self.max_len,
                             padding="max_length", truncation=True, return_tensors="pt")
        return {
            "input_ids":       enc["input_ids"].squeeze(0),
            "attention_mask":  enc["attention_mask"].squeeze(0),
            "sentiment_label": torch.tensor(self.sentiments[idx], dtype=torch.long),
            "intent_label":    torch.tensor(self.intents[idx],    dtype=torch.long),
        }


def get_class_weights(labels, num_classes, max_weight=2.0):
    """
    Compute class weights capped at max_weight.
    Prevents extreme weights from destabilizing training.
    """
    counts  = Counter(labels)
    total   = len(labels)
    weights = []
    for i in range(num_classes):
        w = total / (num_classes * counts.get(i, 1))
        weights.append(min(w, max_weight))   # cap at max_weight
    return torch.FloatTensor(weights)


def freeze_bert(model):
    for param in model.bert.parameters():
        param.requires_grad = False


def unfreeze_bert(model):
    for param in model.bert.parameters():
        param.requires_grad = True


def train():
    print("=" * 65)
    print("train_model_v3.py")
    print("=" * 65)
    print(f"Device: {DEVICE} | Epochs: {args.epochs} | Batch: {args.batch_size}")
    print(f"LR BERT: {args.lr_bert} | LR heads: {args.lr_head}")
    print()

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: {DATA_PATH} not found. Run prepare_data_v2.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    df = df[df["sentiment"].isin(SENTIMENT_MAP) & df["intent"].isin(INTENT_MAP)]
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().str.len() > 5].reset_index(drop=True)

    print(f"Dataset: {len(df)} samples")
    print(f"Sentiment: {df['sentiment'].value_counts().to_dict()}")
    print(f"Intent:    {df['intent'].value_counts().to_dict()}")

    texts = df["text"].tolist()
    s_all = [SENTIMENT_MAP[s] for s in df["sentiment"]]
    i_all = [INTENT_MAP[i]    for i in df["intent"]]

    x_tr, x_val, s_tr, s_val, i_tr, i_val = train_test_split(
        texts, s_all, i_all, test_size=0.2, random_state=42, stratify=s_all)
    print(f"Train: {len(x_tr)} | Val: {len(x_val)}")

    # Class weights (capped at 2x)
    s_w = get_class_weights(s_tr, len(SENTIMENT_MAP), max_weight=2.0).to(DEVICE)
    i_w = get_class_weights(i_tr, len(INTENT_MAP),    max_weight=2.0).to(DEVICE)
    print(f"Sentiment weights: {[round(x,3) for x in s_w.tolist()]}")
    print(f"Intent weights:    {[round(x,3) for x in i_w.tolist()]}")

    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
    train_ds  = SentimentDataset(x_tr,  s_tr,  i_tr,  tokenizer, args.max_len)
    val_ds    = SentimentDataset(x_val, s_val, i_val, tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MultiTaskSentimentModel(
        model_name="bert-base-multilingual-cased",
        num_sentiment_classes=len(SENTIMENT_MAP),
        num_intent_classes=len(INTENT_MAP),
    ).to(DEVICE)

    # Epoch 1: freeze BERT, only train heads
    freeze_bert(model)
    print("\nEpoch 1: BERT frozen — warming up classification heads only")

    optimizer = torch.optim.AdamW([
        {"params": model.bert.parameters(),          "lr": args.lr_bert, "weight_decay": 0.01},
        {"params": model.sentiment_head.parameters(), "lr": args.lr_head, "weight_decay": 0.001},
        {"params": model.intent_head.parameters(),    "lr": args.lr_head, "weight_decay": 0.001},
        {"params": model.dropout.parameters(),        "lr": args.lr_head},
    ])

    total_steps  = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * 2   # 2 epochs warmup
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    s_criterion = nn.CrossEntropyLoss(weight=s_w, label_smoothing=args.label_smooth)
    i_criterion = nn.CrossEntropyLoss(weight=i_w, label_smoothing=args.label_smooth)

    best_avg_f1    = 0.0
    patience_count = 0
    metrics_history = []

    print("\nStarting training...")
    print("-" * 65)

    for epoch in range(args.epochs):
        # Unfreeze BERT from epoch 2 onward
        if epoch == 1:
            unfreeze_bert(model)
            print("Epoch 2: BERT unfrozen — full model training")

        model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            s_labels  = batch["sentiment_label"].to(DEVICE)
            i_labels  = batch["intent_label"].to(DEVICE)

            optimizer.zero_grad()
            s_logits, i_logits = model(input_ids, attn_mask)

            # Weighted combination — sentiment slightly more important
            s_loss = s_criterion(s_logits, s_labels)
            i_loss = i_criterion(i_logits, i_labels)
            loss   = 0.55 * s_loss + 0.45 * i_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            n_batches  += 1

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch+1} | batch {batch_idx+1}/{len(train_loader)} | loss {total_loss/n_batches:.4f}")

        avg_loss = total_loss / n_batches

        # Validate
        model.eval()
        s_preds, s_true = [], []
        i_preds, i_true = [], []

        with torch.no_grad():
            for batch in val_loader:
                s_logits, i_logits = model(
                    batch["input_ids"].to(DEVICE),
                    batch["attention_mask"].to(DEVICE)
                )
                s_preds.extend(s_logits.argmax(1).cpu().numpy())
                s_true.extend(batch["sentiment_label"].numpy())
                i_preds.extend(i_logits.argmax(1).cpu().numpy())
                i_true.extend(batch["intent_label"].numpy())

        s_f1   = f1_score(s_true, s_preds, average="weighted", zero_division=0)
        i_f1   = f1_score(i_true, i_preds, average="weighted", zero_division=0)
        avg_f1 = (s_f1 + i_f1) / 2

        improved = avg_f1 > best_avg_f1
        print(
            f"Epoch {epoch+1:2d}/{args.epochs} | loss {avg_loss:.4f} | "
            f"s_f1 {s_f1:.4f} | i_f1 {i_f1:.4f} | avg {avg_f1:.4f}"
            + (" <- BEST" if improved else f" (patience {patience_count+1}/{args.patience})")
        )

        if improved:
            best_avg_f1    = avg_f1
            patience_count = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        metrics_history.append({
            "epoch": epoch+1, "train_loss": round(avg_loss,4),
            "sentiment_f1": round(s_f1,4), "intent_f1": round(i_f1,4), "avg_f1": round(avg_f1,4),
        })

    # Save
    tok_path = os.path.join(MODEL_DIR, "tokenizer")
    os.makedirs(tok_path, exist_ok=True)
    tokenizer.save_pretrained(tok_path)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_history, f, indent=2)

    print()
    print("=" * 65)
    print(f"Best avg F1: {best_avg_f1:.4f}")
    print()
    print("Final val sentiment report:")
    print(classification_report(s_true, s_preds, target_names=list(SENTIMENT_MAP), zero_division=0))
    print("Final val intent report:")
    print(classification_report(i_true, i_preds, target_names=list(INTENT_MAP), zero_division=0))
    print("Run: python scripts/evaluate.py")
    print("=" * 65)


if __name__ == "__main__":
    train()
