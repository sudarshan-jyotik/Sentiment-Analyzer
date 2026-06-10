import os
import sys
import random
import pandas as pd

random.seed(42)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR  = os.path.join(PROJECT_ROOT, "data", "processed")
OUT_FILE = os.path.join(OUT_DIR, "train.csv")
os.makedirs(OUT_DIR, exist_ok=True)


# ── Label helpers ─────────────────────────────────────────────────────────

def star_to_sentiment(stars) -> str:
    stars = int(stars)
    if stars <= 2:   return "negative"
    elif stars == 3: return "neutral"
    else:            return "positive"


def label_to_sentiment(label) -> str:
    label = str(label).lower().strip()
    mapping = {
        "0": "negative", "1": "neutral", "2": "positive",
        "negative": "negative", "neutral": "neutral", "positive": "positive",
        "neg": "negative", "neu": "neutral", "pos": "positive",
    }
    return mapping.get(label, "neutral")


def infer_intent(text: str, sentiment: str) -> str:
    t = text.lower()
    query_kws = ["how do", "how can", "how long", "when will", "where is",
                 "what is", "what are", "can i", "is there", "does it",
                 "do you have", "return policy", "shipping", "warranty",
                 "how to", "?"]
    complaint_kws = ["broken", "defective", "refund", "waste of money",
                     "do not buy", "never again", "scam", "fraud",
                     "stopped working", "fell apart", "useless",
                     "terrible", "horrible", "awful", "worst", "damaged",
                     "disappointed", "poor quality", "does not work"]
    praise_kws = ["highly recommend", "best purchase", "love it", "amazing",
                  "excellent", "perfect", "fantastic", "outstanding",
                  "exceeded", "five star", "absolutely love", "great product",
                  "wonderful", "superb", "brilliant"]

    if any(k in t for k in query_kws):
        return "query"
    if any(k in t for k in complaint_kws) or sentiment == "negative":
        return "complaint"
    if any(k in t for k in praise_kws) or sentiment == "positive":
        return "praise"
    return "feedback"


# ── Data sources ──────────────────────────────────────────────────────────

def load_existing() -> pd.DataFrame:
    """Load existing train.csv if it exists — we add to it, not replace."""
    if os.path.exists(OUT_FILE):
        df = pd.read_csv(OUT_FILE)
        # Keep only rows with valid labels
        valid_s = ["negative", "neutral", "positive"]
        valid_i = ["complaint", "query", "praise", "feedback"]
        df = df[df["sentiment"].isin(valid_s) & df["intent"].isin(valid_i)]
        print(f"  Loaded existing: {len(df)} samples")
        return df
    return pd.DataFrame()


def load_imdb(n: int) -> pd.DataFrame:
    """IMDB movie reviews — English, binary sentiment. Always available."""
    try:
        from datasets import load_dataset
        print("  Trying IMDB ...", end=" ", flush=True)
        ds = load_dataset("imdb", split=f"train[:{n}]", trust_remote_code=True)
        rows = []
        for row in ds:
            text  = row.get("text", "")[:400]
            label = row.get("label", 0)
            sent  = "positive" if label == 1 else "negative"
            if text and len(text.strip()) > 10:
                rows.append({
                    "text":      text.strip(),
                    "sentiment": sent,
                    "intent":    infer_intent(text, sent),
                })
        df = pd.DataFrame(rows)
        print(f"got {len(df)}")
        return df
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


def load_yelp(n: int) -> pd.DataFrame:
    """Yelp reviews — 1-5 stars, English."""
    try:
        from datasets import load_dataset
        print("  Trying yelp_review_full ...", end=" ", flush=True)
        ds = load_dataset("yelp_review_full", split=f"train[:{n}]", trust_remote_code=True)
        rows = []
        for row in ds:
            text  = row.get("text", "")[:400]
            stars = row.get("label", 2) + 1
            sent  = star_to_sentiment(stars)
            if text and len(text.strip()) > 10:
                rows.append({
                    "text":      text.strip(),
                    "sentiment": sent,
                    "intent":    infer_intent(text, sent),
                })
        df = pd.DataFrame(rows)
        print(f"got {len(df)}")
        return df
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


def load_sst2(n: int) -> pd.DataFrame:
    """SST-2 — short English sentences, binary sentiment."""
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
        print(f"got {len(df)}")
        return df
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


def load_tweets(n: int) -> pd.DataFrame:
    """Multilingual tweet sentiment."""
    try:
        from datasets import load_dataset
        print("  Trying tweet_sentiment_multilingual ...", end=" ", flush=True)
        all_rows = []
        for lang in ["english", "french", "german", "spanish", "arabic"]:
            try:
                ds = load_dataset(
                    "cardiffnlp/tweet_sentiment_multilingual",
                    lang,
                    split=f"train[:{n//5}]",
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
            print(f"got {len(df)}")
            return df
        print("no data")
        return pd.DataFrame()
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


def load_mteb(n: int) -> pd.DataFrame:
    """mteb/amazon_reviews_multi — multilingual reviews."""
    try:
        from datasets import load_dataset
        print("  Trying mteb/amazon_reviews_multi ...", end=" ", flush=True)
        all_rows = []
        for lang in ["en", "de", "fr", "es"]:
            try:
                ds = load_dataset(
                    "mteb/amazon_reviews_multi", lang,
                    split=f"train[:{n//4}]",
                    trust_remote_code=True,
                )
                for row in ds:
                    text  = row.get("text", row.get("review_body", ""))
                    stars = row.get("label", row.get("stars", 3))
                    sent  = star_to_sentiment(stars)
                    if text and len(str(text).strip()) > 10:
                        all_rows.append({
                            "text":      str(text).strip(),
                            "sentiment": sent,
                            "intent":    infer_intent(str(text), sent),
                        })
            except Exception:
                continue
        if all_rows:
            df = pd.DataFrame(all_rows)
            print(f"got {len(df)}")
            return df
        print("no data")
        return pd.DataFrame()
    except Exception as e:
        print(f"failed — {e}")
        return pd.DataFrame()


def make_neutral_samples(n: int) -> pd.DataFrame:
    """
    Explicit neutral + feedback samples.
    Neutral is always underrepresented in real review datasets
    because people rarely write 3-star reviews.
    """
    neutral_feedback = [
        "The product is okay, nothing special.",
        "Works as expected, no complaints.",
        "Average quality for the price.",
        "Does the job, nothing more.",
        "Fairly standard product.",
        "Neither great nor terrible.",
        "Acceptable, met basic expectations.",
        "It is what it is, works fine.",
        "Decent build, average performance.",
        "Not bad, not great.",
        "Received it on time, packaging intact.",
        "Product matches the description.",
        "Standard quality, no issues so far.",
        "Gets the job done adequately.",
        "Reasonable value for money.",
        "Works but nothing to write home about.",
        "Mediocre but functional.",
        "Das Produkt ist in Ordnung.",
        "Produit correct, rien d'exceptionnel.",
        "Producto aceptable, cumple su funcion.",
        "Il prodotto funziona come previsto.",
        "Het werkt, meer niet.",
        "Produkt ist okay, entspricht der Beschreibung.",
        "C'est correct, ni bon ni mauvais.",
    ]
    neutral_query = [
        "How long does delivery take?",
        "Does this come with a warranty?",
        "Can I return it if it doesn't fit?",
        "What is the return policy?",
        "Is this compatible with older models?",
        "How do I set this up properly?",
        "When will this be restocked?",
        "Does this require any special tools?",
        "Can I get a replacement part?",
        "What size should I order?",
        "Is this available in other colors?",
        "How do I contact customer service?",
        "Does this work internationally?",
        "What voltage does this support?",
        "Is there a user manual included?",
        "Wie lange dauert der Versand?",
        "Quelle est la politique de retour?",
        "Como puedo hacer una devolucion?",
        "Qual e o prazo de entrega?",
        "Wo finde ich die Bedienungsanleitung?",
    ]
    rows = []
    per_template = n // (len(neutral_feedback) + len(neutral_query)) + 1
    for text in neutral_feedback:
        for _ in range(per_template):
            rows.append({"text": text, "sentiment": "neutral", "intent": "feedback"})
    for text in neutral_query:
        for _ in range(per_template):
            rows.append({"text": text, "sentiment": "neutral", "intent": "query"})
    df = pd.DataFrame(rows).sample(min(n, len(rows)), random_state=42).reset_index(drop=True)
    print(f"  Generated {len(df)} neutral/query/feedback samples")
    return df


# ── Main ──────────────────────────────────────────────────────────────────

def prepare():
    print("=" * 65)
    print("prepare_data_v2.py — Building larger, better dataset")
    print("=" * 65)
    print()

    all_dfs = []

    # 1. Keep existing data
    print("Loading sources:")
    existing = load_existing()
    if not existing.empty:
        all_dfs.append(existing)

    # 2. Download new sources
    df_imdb   = load_imdb(3000)
    df_yelp   = load_yelp(3000)
    df_sst2   = load_sst2(2000)
    df_tweets = load_tweets(2000)
    df_mteb   = load_mteb(2000)

    for df in [df_imdb, df_yelp, df_sst2, df_tweets, df_mteb]:
        if not df.empty:
            all_dfs.append(df)

    # 3. Add synthetic neutral (always needed — real datasets have few neutrals)
    neutral_df = make_neutral_samples(1200)
    all_dfs.append(neutral_df)

    if len(all_dfs) == 1 and all_dfs[0].equals(existing):
        print("\nWARNING: No new data downloaded.")
        print("Adding only synthetic augmentation to existing data.")

    # 4. Combine
    combined = (
        pd.concat(all_dfs, ignore_index=True)
        .dropna(subset=["text", "sentiment", "intent"])
        .drop_duplicates(subset=["text"])
    )
    combined = combined[combined["text"].str.strip().str.len() > 5]
    combined = combined[combined["sentiment"].isin(["negative", "neutral", "positive"])]
    combined = combined[combined["intent"].isin(["complaint", "query", "praise", "feedback"])]

    print(f"\nRaw combined: {len(combined)} samples")
    print(f"Sentiment: {combined['sentiment'].value_counts().to_dict()}")
    print(f"Intent:    {combined['intent'].value_counts().to_dict()}")

    # 5. Smart balancing — cap dominant classes but keep at least 2500 per class
    # DO NOT cut below 2000 per class — that's what hurt last time
    target_per_sentiment = 3000
    target_per_intent    = 2500

    balanced_s = []
    for cls in ["negative", "neutral", "positive"]:
        subset = combined[combined["sentiment"] == cls]
        if len(subset) > target_per_sentiment:
            subset = subset.sample(target_per_sentiment, random_state=42)
        balanced_s.append(subset)

    balanced = pd.concat(balanced_s, ignore_index=True)

    # Re-balance intent within the sentiment-balanced set
    balanced_i = []
    for cls in ["complaint", "query", "praise", "feedback"]:
        subset = balanced[balanced["intent"] == cls]
        if len(subset) > target_per_intent:
            subset = subset.sample(target_per_intent, random_state=42)
        balanced_i.append(subset)

    final = (
        pd.concat(balanced_i, ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    print(f"\nFinal dataset: {len(final)} samples")
    print(f"Sentiment: {final['sentiment'].value_counts().to_dict()}")
    print(f"Intent:    {final['intent'].value_counts().to_dict()}")

    final.to_csv(OUT_FILE, index=False)

    print()
    print("=" * 65)
    print(f"Saved to: {OUT_FILE}")
    print()
    print("Now run:")
    print("  python scripts/train_model_v2.py --epochs 8 --batch_size 32")
    print("=" * 65)


if __name__ == "__main__":
    prepare()
