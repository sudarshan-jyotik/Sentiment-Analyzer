import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
os.environ["MODEL_DIR"] = os.path.join(PROJECT_ROOT, "data", "models")

from app.ml.pipeline.analyzer import SentimentAnalyzer

TEST_TEXTS = [
    # English
    ("This product is absolutely amazing, best purchase ever!",   "positive", "praise"),
    ("Terrible quality, broke after one day. Complete waste.",    "negative", "complaint"),
    ("How do I return this item? What is the return policy?",     "neutral",  "query"),
    ("Works as described, decent value for money.",               "positive", "feedback"),
    ("Very disappointed, not what I expected at all.",            "negative", "feedback"),
    # German
    ("Das Produkt ist fantastisch, sehr empfehlenswert!",         "positive", "praise"),
    ("Schreckliche Qualität, absolut enttäuscht.",                "negative", "complaint"),
    # French
    ("Produit excellent, je suis très satisfait!",                "positive", "praise"),
    ("Horrible expérience, ne jamais acheter.",                   "negative", "complaint"),
    # Spanish
    ("Producto increíble, lo recomiendo totalmente.",             "positive", "praise"),
    ("Pésima calidad, una pérdida de dinero.",                    "negative", "complaint"),
]


def test():
    print("=" * 65)
    print("Testing fine-tuned model on example texts")
    print("=" * 65)

    print("\nLoading model...")
    analyzer = SentimentAnalyzer()
    analyzer.load()

    model_path = os.path.join(os.environ["MODEL_DIR"], "best_model.pt")
    if not os.path.exists(model_path):
        print(f"\nERROR: No model at {model_path}")
        print("Run scripts/train_model.py first.")
        sys.exit(1)

    print(f"\n{'Text':<52} {'Lang':>4}  {'Sentiment':>9}  {'Intent':>10}  {'S-Conf':>6}  {'Match':>5}")
    print("-" * 95)

    correct_s = 0
    correct_i = 0

    for text, exp_sent, exp_intent in TEST_TEXTS:
        result = analyzer.analyze(text)

        s_match = "✓" if result["sentiment"] == exp_sent   else "✗"
        i_match = "✓" if result["intent"]    == exp_intent else "✗"
        both    = "✓✓" if s_match == "✓" and i_match == "✓" else f"{s_match}{i_match}"

        if s_match == "✓": correct_s += 1
        if i_match == "✓": correct_i += 1

        display = text[:50] + ".." if len(text) > 50 else text
        print(
            f"{display:<52} {result['language_detected']:>4}  "
            f"{result['sentiment']:>9}  {result['intent']:>10}  "
            f"{result['sentiment_confidence']:>6.3f}  {both:>5}"
        )

    total = len(TEST_TEXTS)
    print("-" * 95)
    print(f"\nSentiment accuracy: {correct_s}/{total} = {correct_s/total*100:.0f}%")
    print(f"Intent accuracy:    {correct_i}/{total} = {correct_i/total*100:.0f}%")

    print()
    if correct_s / total >= 0.7 and correct_i / total >= 0.6:
        print("Model looks good — move to Day 6 (FastAPI routes).")
    else:
        print("Low accuracy on test examples. This is expected if:")
        print("  - Training used only synthetic data (no real dataset downloaded)")
        print("  - Model trained for < 3 epochs")
        print("  - Class imbalance in train.csv")
        print("Consider running: python scripts/train_model.py --epochs 5")
    print("=" * 65)


if __name__ == "__main__":
    test()
