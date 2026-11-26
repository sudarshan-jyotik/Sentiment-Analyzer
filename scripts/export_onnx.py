"""
Export fine-tuned MultiTaskSentimentModel (best_model.pt) to quantized INT8 ONNX
and save a standalone tokenizer.json so the inference API can run without PyTorch
or Transformers (fitting within low-memory environments such as Render Free Tier).
"""
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

MODEL_DIR = os.path.join(PROJECT_ROOT, "data", "models")
PT_PATH = os.path.join(MODEL_DIR, "best_model.pt")
TOKENIZER_DIR = os.path.join(MODEL_DIR, "tokenizer")
TOKENIZER_JSON = os.path.join(TOKENIZER_DIR, "tokenizer.json")
ONNX_FP32_PATH = os.path.join(MODEL_DIR, "model_fp32.onnx")
ONNX_INT8_PATH = os.path.join(MODEL_DIR, "model_int8.onnx")

import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import BertTokenizerFast

from app.ml.models.bert_multitask import MultiTaskSentimentModel

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
INTENT_LABELS = ["complaint", "query", "praise", "feedback"]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def main():
    if not os.path.exists(PT_PATH):
        print(f"ERROR: {PT_PATH} not found.")
        sys.exit(1)

    print("1. Saving standalone tokenizer.json...")
    fast_tok = BertTokenizerFast.from_pretrained(TOKENIZER_DIR)
    fast_tok.backend_tokenizer.save(TOKENIZER_JSON)
    print(f"   Saved {TOKENIZER_JSON} ({os.path.getsize(TOKENIZER_JSON) / 1e6:.2f} MB)")

    print("2. Loading PyTorch model...")
    model = MultiTaskSentimentModel(
        model_name="bert-base-multilingual-cased",
        num_sentiment_classes=3,
        num_intent_classes=4,
        load_pretrained_encoder=False,
    )
    model.load_state_dict(torch.load(PT_PATH, map_location="cpu", weights_only=True))
    model.eval()

    print("3. Exporting FP32 ONNX...")
    dummy = fast_tok(
        ["This product is amazing!", "Terrible experience."],
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        ONNX_FP32_PATH,
        input_names=["input_ids", "attention_mask"],
        output_names=["sentiment_logits", "intent_logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "sentiment_logits": {0: "batch_size"},
            "intent_logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"   Saved {ONNX_FP32_PATH} ({os.path.getsize(ONNX_FP32_PATH) / 1e6:.1f} MB)")

    print("4. Quantizing to INT8 ONNX...")
    quantize_dynamic(
        model_input=ONNX_FP32_PATH,
        model_output=ONNX_INT8_PATH,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
    print(f"   Saved {ONNX_INT8_PATH} ({os.path.getsize(ONNX_INT8_PATH) / 1e6:.1f} MB)")

    print("5. Verifying PyTorch vs INT8 ONNX parity...")
    sample_texts = [
        "This product is absolutely amazing, best purchase ever!",
        "Terrible quality, broke after one day. Complete waste.",
        "How do I return this item? What is the return policy?",
        "Das Produkt ist fantastisch, sehr empfehlenswert!",
        "Produit excellent, je suis très satisfait!",
    ]
    enc = fast_tok(
        sample_texts,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    with torch.no_grad():
        pt_s, pt_i = model(
            torch.tensor(enc["input_ids"]),
            torch.tensor(enc["attention_mask"]),
        )
        pt_s = pt_s.numpy()
        pt_i = pt_i.numpy()

    sess = ort.InferenceSession(ONNX_INT8_PATH, providers=["CPUExecutionProvider"])
    ort_s, ort_i = sess.run(
        None,
        {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        },
    )

    matches = 0
    for idx, text in enumerate(sample_texts):
        pt_sl = SENTIMENT_LABELS[int(pt_s[idx].argmax())]
        ort_sl = SENTIMENT_LABELS[int(ort_s[idx].argmax())]
        pt_il = INTENT_LABELS[int(pt_i[idx].argmax())]
        ort_il = INTENT_LABELS[int(ort_i[idx].argmax())]
        ok = (pt_sl == ort_sl) and (pt_il == ort_il)
        if ok:
            matches += 1
        print(f"   [{idx}] PT=({pt_sl}, {pt_il}) | ONNX_INT8=({ort_sl}, {ort_il}) | match={ok}")

    print(f"\nParity: {matches}/{len(sample_texts)} exact label matches")


if __name__ == "__main__":
    main()

