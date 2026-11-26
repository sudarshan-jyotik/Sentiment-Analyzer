# Evaluation Results

Results from evaluating the fine-tuned dual-head mBERT (`bert-base-multilingual-cased`) model on the held-out validation/test split (`1,483` samples).

## Test Set Metrics

| Metric | Sentiment | Intent |
|---|---:|---:|
| Weighted F1 | **0.7811** | **0.7470** |
| Accuracy | **0.7775** | **0.7444** |
| Avg Confidence | **0.8942** | **0.8710** |

## Training Summary (`train_model_v3.py`, 10 epochs)

Best average F1 was achieved at **Epoch 8** (`avg_f1 = 0.7640`, `train_loss = 0.3310`, `sentiment_f1 = 0.7811`, `intent_f1 = 0.7470`).

