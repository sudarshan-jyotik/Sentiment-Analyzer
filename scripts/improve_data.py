import os
import sys
import random
import pandas as pd

random.seed(42)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
DATA_PATH =os.path.join(PROJECT_ROOT,"data","processed","train.csv")
OUT_PATH = DATA_PATH

if not os.path.exists(DATA_PATH):
    print(f"ERROR : {DATA_PATH} not found. Run prepare_data.py first.")
    sys.exit(1)

print("=" * 60)
print("Improving training data quality")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"Original size:{len(df)}")
print(f"Sentiment: {df['sentiment'].value_counts().to_dict()}")
print(f"Intent:    {df['intent'].value_counts().to_dict()}")

def relabel_intent(text:str , sentiment : str)-> str:
    t = text.lower()

    strong_query = ["how do", "how can", "how long", "when will", "where is",
                    "what is", "what are", "can i", "is there", "does it",
                    "do you have", "return policy", "shipping time",
                    "warranty", "how to", "?"]
    if any(k in t for k in strong_query):
        return "query"
    
    strong_complaint = ["broken", "defective", "refund", "waste of money",
                        "do not buy", "don't buy", "never again", "scam",
                        "fraud", "stopped working", "fell apart", "useless",
                        "terrible", "horrible", "awful", "worst", "damaged"]
    if any(k in t for k in strong_complaint):
        return "complaint"
    if sentiment == "negative":
        return "complaint"
    
    stron_praise = ["highly recommend", "best purchase", "love it", "amazing",
                     "excellent", "perfect", "fantastic", "outstanding",
                     "exceeded", "five star", "10/10", "absolutely love"]
    if any(k in t for k in stron_praise):
        return "praise"
    if sentiment == "positive" and len(t.split()) > 8:
        return "praise"
    
    return "feedback"

print("\nRelabeling intent with stricter rules...")
df["intent"] = df.apply(lambda r: relabel_intent(r["text"], r["sentiment"]), axis=1)
print(f"After relabeling: {df['intent'].value_counts().to_dict()}")



neutral_templates = [
    "The product is okay, nothing special but gets the job done.",
    "Average quality, meets basic expectations.",
    "It works as described, neither impressed nor disappointed.",
    "Fairly standard product, does what it says.",
    "Not bad, not great, just average.",
    "Received on time, packaging was fine.",
    "The item looks exactly like the photo.",
    "Standard quality for the price range.",
    "Acceptable product, no major issues.",
    "Works fine so far, nothing to complain about.",
    "Decent build quality, average performance.",
    "It serves its purpose adequately.",
    "Product is as expected, no surprises.",
    "Neither particularly good nor bad.",
    "Mediocre quality but acceptable for the price.",
    "Das Produkt ist in Ordnung, entspricht der Beschreibung.",
    "Produit correct, correspond à la description.",
    "Producto aceptable, ni bueno ni malo.",
    "Il prodotto funziona come descritto.",
    "Het product is zoals beschreven, niets bijzonders.",
]

neutral_rows = []
for _ in range(400):
    text = random.choice(neutral_templates)
    neutral_rows.append({
        "text":text,
        "sentiment":"neutral",
        "intent":"feedback",
    })

neutral_df = pd.DataFrame(neutral_rows)
print(f"\n Added {len(neutral_df)} synthetic neutral/feedback samples")


query_templates = [
    "How long does shipping take to my location?",
    "Does this product come with a warranty?",
    "Can I return this if it doesn't fit properly?",
    "What is the maximum weight this can hold?",
    "Is this compatible with older versions?",
    "How do I install this product correctly?",
    "When will this item be back in stock?",
    "Does this come with all necessary accessories?",
    "Can I exchange this for a different size?",
    "What payment methods do you accept?",
    "How do I contact customer support?",
    "Is this product waterproof?",
    "Can this be used outdoors?",
    "What is the return policy for this item?",
    "Does this require batteries or is it rechargeable?",
    "Wie lange dauert die Lieferung?",
    "Quelle est la politique de retour?",
    "Como puedo devolver este producto?",
    "Qual e a garantia deste produto?",
    "Wie kann ich dieses Produkt zurückgeben?",
]

query_rows = []
for _ in range(400):
    text = random.choice(query_templates)
    query_rows.append({
        "text":text,
        "sentiment":"neutral",
        "intent":"query",
    })

query_df = pd.DataFrame(query_rows)
print(f"Added {len(query_df)} synthetic query samples")


# ── Combine + balance ─────────────────────────────────────────────────────
combined = pd.concat([df, neutral_df, query_df], ignore_index=True)
combined = combined.dropna().drop_duplicates(subset=["text"])
combined = combined[combined["text"].str.strip().str.len() > 5]

print(f"\nAfter augmentation: {len(combined)} samples")
print(f"Sentiment: {combined['sentiment'].value_counts().to_dict()}")
print(f"Intent:    {combined['intent'].value_counts().to_dict()}")

# Balance intent classes — downsample dominant classes
min_intent = combined["intent"].value_counts().min()
target     = min(min_intent * 2, 2000)   # cap at 2x minority or 2000

balanced_parts = []
for intent_class in combined["intent"].unique():
    subset = combined[combined["intent"] == intent_class]
    if len(subset) > target:
        subset = subset.sample(target, random_state=42)
    balanced_parts.append(subset)

balanced = (
    pd.concat(balanced_parts, ignore_index=True)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

print(f"\nAfter balancing: {len(balanced)} samples")
print(f"Sentiment: {balanced['sentiment'].value_counts().to_dict()}")
print(f"Intent:    {balanced['intent'].value_counts().to_dict()}")

balanced.to_csv(OUT_PATH, index=False)

print()
print("=" * 60)
print(f"Saved improved dataset to: {OUT_PATH}")
print()
print("Now run:")
print("  python scripts/train_model_v2.py --epochs 8 --batch_size 32")
print("=" * 60)