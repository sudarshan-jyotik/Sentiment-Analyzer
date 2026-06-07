"""
Day 3 shape test — run this after writing bert_multitask.py and analyzer.py.
Does NOT need fine-tuned weights. Uses fake random tensors.

Run from the backend/ folder:
    cd backend
    python ../scripts/test_shapes.py

Expected final line:
    ALL SHAPE TESTS PASSED
"""
import sys
import os

# Add backend/ to path so 'from app.xxx import ...' works
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# Point model_dir to a local folder that exists on Windows
# so load() doesn't crash looking for /data/models
os.environ["MODEL_DIR"] = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "models")
)
# Create the folder if it doesn't exist
os.makedirs(os.environ["MODEL_DIR"], exist_ok=True)

import torch
from app.ml.models.bert_multitask import MultiTaskSentimentModel

print("=" * 50)
print("TEST 1: Model output shapes")
print("=" * 50)

model = MultiTaskSentimentModel(
    model_name="bert-base-multilingual-cased",
    num_sentiment_classes=3,
    num_intent_classes=4,
)
model.eval()

BATCH = 4
SEQ   = 128
VOCAB = model.bert.config.vocab_size  # 119547 for mBERT

fake_input_ids = torch.randint(0, VOCAB, (BATCH, SEQ))
fake_attn_mask = torch.ones(BATCH, SEQ, dtype=torch.long)

with torch.no_grad():
    s_logits, i_logits = model(fake_input_ids, fake_attn_mask)

print(f"sentiment_logits shape: {s_logits.shape}")
assert s_logits.shape == torch.Size([BATCH, 3]), f"Expected (4,3) got {s_logits.shape}"
print("  sentiment_logits shape correct: (4, 3)")

print(f"intent_logits shape:    {i_logits.shape}")
assert i_logits.shape == torch.Size([BATCH, 4]), f"Expected (4,4) got {i_logits.shape}"
print("  intent_logits shape correct: (4, 4)")

print()
print("=" * 50)
print("TEST 2: SentimentAnalyzer.load()")
print("=" * 50)

from app.ml.pipeline.analyzer import SentimentAnalyzer

analyzer = SentimentAnalyzer()
analyzer.load()
print(f"  Analyzer loaded on device: {analyzer.device}")
print(f"  sentiment_labels: {analyzer.sentiment_labels}")
print(f"  intent_labels:    {analyzer.intent_labels}")

# Verify labels are actual lists of strings, not a string with brackets
assert isinstance(analyzer.sentiment_labels, list), \
    f"sentiment_labels should be a list, got {type(analyzer.sentiment_labels)}"
assert analyzer.sentiment_labels == ["negative", "neutral", "positive"], \
    f"Wrong sentiment_labels: {analyzer.sentiment_labels}"
assert analyzer.intent_labels == ["complaint", "query", "praise", "feedback"], \
    f"Wrong intent_labels: {analyzer.intent_labels}"
print("  Labels are correct Python lists")

print()
print("=" * 50)
print("TEST 3: analyze() single text")
print("=" * 50)

result = analyzer.analyze("This product is absolutely amazing!")
print(f"Input:       'This product is absolutely amazing!'")
print(f"Output keys: {list(result.keys())}")

expected_keys = [
    "text", "language_detected", "sentiment", "sentiment_confidence",
    "intent", "intent_confidence", "sentiment_scores", "intent_scores", "processing_ms"
]
for key in expected_keys:
    assert key in result, f"Missing key: {key}"
print(f"  All {len(expected_keys)} keys present")

assert set(result["sentiment_scores"].keys()) == {"negative", "neutral", "positive"}, \
    f"Wrong sentiment_scores keys: {set(result['sentiment_scores'].keys())}"
print("  sentiment_scores has correct 3 keys: negative, neutral, positive")

assert set(result["intent_scores"].keys()) == {"complaint", "query", "praise", "feedback"}, \
    f"Wrong intent_scores keys: {set(result['intent_scores'].keys())}"
print("  intent_scores has correct 4 keys: complaint, query, praise, feedback")

assert 0.0 <= result["sentiment_confidence"] <= 1.0
print(f"  sentiment_confidence in [0, 1]: {result['sentiment_confidence']}")

print(f"  Detected language:  {result['language_detected']}")
print(f"  Sentiment:          {result['sentiment']} ({result['sentiment_confidence']*100:.1f}%)")
print(f"  Intent:             {result['intent']} ({result['intent_confidence']*100:.1f}%)")
print(f"  Processing time:    {result['processing_ms']}ms")

print()
print("=" * 50)
print("TEST 4: analyze_batch() multiple texts")
print("=" * 50)

texts = [
    "Great product, highly recommend!",
    "Terrible quality, broke after one day.",
    "How do I return this item?",
]
batch_results = analyzer.analyze_batch(texts)
print(f"Input count:  {len(texts)}")
print(f"Output count: {len(batch_results)}")
assert len(batch_results) == len(texts), "Output count must match input count"
print("  Output count matches input count")

for i, (text, res) in enumerate(zip(texts, batch_results)):
    print(f"  [{i}] {text[:45]!r}")
    print(f"       sentiment={res['sentiment']}, intent={res['intent']}")

print()
print("=" * 50)
print("ALL SHAPE TESTS PASSED")
print("Day 3 complete. Move to Day 4: data prep + training.")
print("=" * 50)
