import os
import sys
import pandas as pd

OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
OUT_FILE = os.path.join(OUT_DIR, "train.csv")
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLES_PER_SOURCE = 2000


# ── Label helpers ─────────────────────────────────────────────────────────

def star_to_sentiment(stars) -> str:
    stars = int(stars)
    if stars <= 2:   return "negative"
    elif stars == 3: return "neutral"
    else:            return "positive"


def label_to_sentiment(label) -> str:
    """Map various dataset label formats to our 3 classes."""
    label = str(label).lower().strip()
    mapping = {
        "0": "negative", "1": "neutral", "2": "positive",
        "negative": "negative", "neutral": "neutral", "positive": "positive",
        "neg": "negative", "neu": "neutral", "pos": "positive",
    }
    return mapping.get(label, "neutral")


def infer_intent(text: str, sentiment: str) -> str:
    """Keyword heuristic intent labeling."""
    t = text.lower()

    complaint_kws = [
        "broken", "terrible", "awful", "worst", "damaged", "refund",
        "horrible", "defective", "waste", "disappointed", "scam",
        "useless", "pathetic", "fake", "never again", "do not buy",
        "poor quality", "falling apart", "stopped working",
    ]
    query_kws = [
        "how", "when", "where", "what", "why", "can i", "is there",
        "does it", "do you", "return", "shipping", "warranty", "?",
        "how long", "is it possible", "could you", "how do i",
    ]
    praise_kws = [
        "amazing", "excellent", "love", "perfect", "fantastic",
        "great", "awesome", "outstanding", "best", "brilliant",
        "superb", "incredible", "highly recommend", "five star",
        "exceeded", "impressed", "wonderful",
    ]

    if any(k in t for k in complaint_kws) or sentiment == "negative":
        return "complaint"
    if any(k in t for k in query_kws):
        return "query"
    if any(k in t for k in praise_kws) or sentiment == "positive":
        return "praise"
    return "feedback"


# ── Source 1: mteb/amazon_reviews_multi ──────────────────────────────────

def load_mteb_amazon(n: int) -> pd.DataFrame:
    """
    mteb/amazon_reviews_multi — multilingual Amazon reviews.
    Labels: 1-5 stars mapped to sentiment.
    """
    try:
        from datasets import load_dataset
        print("  Trying mteb/amazon_reviews_multi ...", end=" ", flush=True)
        all_rows = []
        for lang in ["en", "de", "fr", "es"]:
            try:
                ds = load_dataset(
                    "mteb/amazon_reviews_multi",
                    lang,
                    split=f"train[:{n // 4}]",
                    trust_remote_code=True,
                )
                for row in ds:
                    text  = row.get("text", row.get("review_body", ""))
                    stars = row.get("label", row.get("stars", 3))
                    sent  = star_to_sentiment(stars)
                    if text and len(text.strip()) > 10:
                        all_rows.append({
                            "text":      text.strip(),
                            "sentiment": sent,
                            "intent":    infer_intent(text, sent),
                        })
            except Exception:
                continue

        if all_rows:
            df = pd.DataFrame(all_rows)
            print(f"got {len(df)} samples")
            return df
        print("no data")
        return pd.DataFrame()
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


# ── Source 2: cardiffnlp/tweet_sentiment_multilingual ────────────────────

def load_tweet_sentiment(n: int) -> pd.DataFrame:
    """
    cardiffnlp/tweet_sentiment_multilingual
    Labels: 0=negative 1=neutral 2=positive
    """
    try:
        from datasets import load_dataset
        print("  Trying cardiffnlp/tweet_sentiment_multilingual ...", end=" ", flush=True)
        all_rows = []
        for lang in ["english", "arabic", "french", "german", "spanish"]:
            try:
                ds = load_dataset(
                    "cardiffnlp/tweet_sentiment_multilingual",
                    lang,
                    split=f"train[:{n // 5}]",
                    trust_remote_code=True,
                )
                for row in ds:
                    text  = row.get("text", "")
                    label = row.get("label", 1)
                    sent  = label_to_sentiment(label)
                    if text and len(text.strip()) > 5:
                        all_rows.append({
                            "text":      text.strip(),
                            "sentiment": sent,
                            "intent":    infer_intent(text, sent),
                        })
            except Exception:
                continue

        if all_rows:
            df = pd.DataFrame(all_rows)
            print(f"got {len(df)} samples")
            return df
        print("no data")
        return pd.DataFrame()
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


# ── Source 3: sst2 English fallback ──────────────────────────────────────

def load_sst2(n: int) -> pd.DataFrame:
    """
    Stanford Sentiment Treebank v2 — English only but always available.
    Labels: 0=negative, 1=positive (no neutral)
    """
    try:
        from datasets import load_dataset
        print("  Trying stanfordnlp/sst2 ...", end=" ", flush=True)
        ds = load_dataset("stanfordnlp/sst2", split=f"train[:{n}]", trust_remote_code=True)
        rows = []
        for row in ds:
            text  = row.get("sentence", "")
            label = row.get("label", 0)
            sent  = "positive" if label == 1 else "negative"
            if text and len(text.strip()) > 5:
                rows.append({
                    "text":      text.strip(),
                    "sentiment": sent,
                    "intent":    infer_intent(text, sent),
                })
        df = pd.DataFrame(rows)
        print(f"got {len(df)} samples")
        return df
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


# ── Source 4: yelp_review_full ────────────────────────────────────────────

def load_yelp(n: int) -> pd.DataFrame:
    """
    Yelp reviews — English, 1-5 star ratings.
    """
    try:
        from datasets import load_dataset
        print("  Trying Yelp reviews ...", end=" ", flush=True)
        ds = load_dataset("yelp_review_full", split=f"train[:{n}]", trust_remote_code=True)
        rows = []
        for row in ds:
            text  = row.get("text", "")
            stars = row.get("label", 2) + 1   # yelp labels are 0-4, convert to 1-5
            sent  = star_to_sentiment(stars)
            if text and len(text.strip()) > 10:
                rows.append({
                    "text":      text.strip()[:500],   # cap at 500 chars
                    "sentiment": sent,
                    "intent":    infer_intent(text, sent),
                })
        df = pd.DataFrame(rows)
        print(f"got {len(df)} samples")
        return df
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


# ── Synthetic fallback ────────────────────────────────────────────────────

def make_synthetic(n: int) -> pd.DataFrame:
    """
    Generates synthetic training data when all downloads fail.
    Enough to verify the training pipeline runs — NOT for real model quality.
    Replace with real data when internet is available.
    """
    print("  Generating synthetic data as fallback...")
    import random
    random.seed(42)

    templates = {
        ("positive", "praise"): [
            "This product is absolutely amazing!",
            "Exceeded all my expectations, highly recommend.",
            "Best purchase I have made this year.",
            "Outstanding quality, will buy again.",
            "Fantastic product, works perfectly.",
            "Love everything about this, 5 stars.",
            "Incredible value for money.",
            "Perfect in every way, very happy.",
        ],
        ("negative", "complaint"): [
            "Terrible quality, broke after one day.",
            "Complete waste of money, do not buy.",
            "Absolutely horrible, very disappointed.",
            "Worst product I have ever bought.",
            "Broken on arrival, total scam.",
            "Defective product, no refund given.",
            "Useless, stopped working after a week.",
            "Awful experience, never buying again.",
        ],
        ("neutral", "query"): [
            "How long does shipping usually take?",
            "Does this come with a warranty?",
            "Can I return this if it does not fit?",
            "What is the return policy for this item?",
            "Is this compatible with other products?",
            "How do I contact customer support?",
            "When will this be back in stock?",
            "Does this product require batteries?",
        ],
        ("positive", "feedback"): [
            "Works as described, good value.",
            "Decent product, does the job.",
            "Reasonable quality for the price.",
            "Pretty good overall, minor issues.",
            "Satisfied with this purchase.",
            "Good product, arrived on time.",
        ],
        ("negative", "feedback"): [
            "Not what I expected from the description.",
            "Below average quality for this price.",
            "Could be much better, disappointed.",
            "Does not match the product photos.",
            "Average at best, expected more.",
            "Quality is mediocre, not impressed.",
        ],
        ("neutral", "feedback"): [
            "Product is okay, nothing special.",
            "Average product, meets basic needs.",
            "Neither good nor bad, just okay.",
            "Fairly standard product.",
        ],
    }

    rows = []
    per_class = n // len(templates)
    for (sentiment, intent), phrases in templates.items():
        for _ in range(per_class):
            text = random.choice(phrases)
            # add minor variation
            rows.append({
                "text":      text,
                "sentiment": sentiment,
                "intent":    intent,
            })

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Generated {len(df)} synthetic samples")
    return df


# ── Main ──────────────────────────────────────────────────────────────────

def prepare():
    print("=" * 60)
    print("Preparing training data")
    print("=" * 60)
    print(f"Output: {OUT_FILE}")
    print()
    print("Trying data sources in order:")

    all_dfs = []

    # Try each source
    df1 = load_mteb_amazon(SAMPLES_PER_SOURCE)
    if not df1.empty:
        all_dfs.append(df1)

    df2 = load_tweet_sentiment(SAMPLES_PER_SOURCE)
    if not df2.empty:
        all_dfs.append(df2)

    df3 = load_sst2(SAMPLES_PER_SOURCE)
    if not df3.empty:
        all_dfs.append(df3)

    df4 = load_yelp(SAMPLES_PER_SOURCE)
    if not df4.empty:
        all_dfs.append(df4)

    # Use synthetic if everything failed
    if not all_dfs:
        print()
        print("WARNING: All real datasets failed to download.")
        print("Using synthetic data — model will train but quality will be low.")
        print("Try running this script again with a stable internet connection.")
        all_dfs.append(make_synthetic(3000))

    # Combine, shuffle, save
    combined = (
        pd.concat(all_dfs, ignore_index=True)
        .dropna()
        .drop_duplicates(subset=["text"])
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    # Filter very short texts
    combined = combined[combined["text"].str.strip().str.len() >= 5]

    combined.to_csv(OUT_FILE, index=False)

    print()
    print("=" * 60)
    print(f"Saved {len(combined)} samples to:")
    print(f"  {OUT_FILE}")
    print()
    print("Sentiment distribution:")
    print(combined["sentiment"].value_counts().to_string())
    print()
    print("Intent distribution:")
    print(combined["intent"].value_counts().to_string())
    print()
    print("Sample rows (first 5):")
    pd.set_option("display.max_colwidth", 60)
    print(combined[["text", "sentiment", "intent"]].head(5).to_string())
    print()
    print("Done. Run train_model.py next.")
    print("=" * 60)


if __name__ == "__main__":
    prepare()





