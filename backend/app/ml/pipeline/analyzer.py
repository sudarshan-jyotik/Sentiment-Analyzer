import os
import time
import httpx
import numpy as np
from typing import List

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False

try:
    from tokenizers import Tokenizer as FastTokenizer
    TOKENIZERS_AVAILABLE = True
except ImportError:
    TOKENIZERS_AVAILABLE = False

from app.core.config import settings


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class SentimentAnalyzer:
    """
    Wrapper around dual-head mBERT that supports:
        - Lightweight ONNX Runtime inference (for CPU / low-RAM hosting like Render Free Tier)
        - Full PyTorch inference (when running locally/GPU or training)
        - Language detection via langdetect
        - Single-text analyze() and batched analyze_batch() methods
    """

    def __init__(self):
        self.model = None
        self.onnx_session = None
        self.tokenizer = None
        self.fast_tokenizer = None
        self.backend = "none"
        self.device = "cpu"

        try:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
        except ImportError:
            pass

        self.sentiment_labels = ["negative", "neutral", "positive"]
        self.intent_labels = ["complaint", "query", "praise", "feedback"]

    def _folder_has_files(self, path: str) -> bool:
        return (
            os.path.exists(path)
            and os.path.isdir(path)
            and len(os.listdir(path)) > 0
        )

    def _download_if_missing(self, url: str | None, dest_path: str) -> None:
        if not url or os.path.exists(dest_path):
            return
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = f"{dest_path}.part"
        print(f"Downloading {os.path.basename(dest_path)} from {url}...")
        with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        os.replace(tmp_path, dest_path)
        print(f"Downloaded {dest_path} ({os.path.getsize(dest_path) / 1e6:.1f} MB)")

    def load(self):
        model_dir = os.path.abspath(settings.model_dir)
        os.makedirs(model_dir, exist_ok=True)
        tokenizer_dir = os.path.join(model_dir, "tokenizer")
        tokenizer_json = os.path.join(tokenizer_dir, "tokenizer.json")
        bundled_tokenizer_json = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "model_assets", "tokenizer.json")
        )
        onnx_int8_path = os.path.join(model_dir, "model_int8.onnx")
        onnx_fp32_path = os.path.join(model_dir, "model_fp32.onnx")
        pt_path = os.path.join(model_dir, "best_model.pt")

        if settings.model_url:
            target = onnx_int8_path if settings.model_url.endswith(".onnx") else pt_path
            self._download_if_missing(settings.model_url, target)

        if settings.tokenizer_url:
            self._download_if_missing(settings.tokenizer_url, tokenizer_json)

        effective_tokenizer_json = (
            tokenizer_json
            if os.path.exists(tokenizer_json)
            else (bundled_tokenizer_json if os.path.exists(bundled_tokenizer_json) else None)
        )

        onnx_path = (
            onnx_int8_path
            if os.path.exists(onnx_int8_path)
            else (onnx_fp32_path if os.path.exists(onnx_fp32_path) else None)
        )

        # Prefer ONNX when PyTorch isn't installed or PREFER_ONNX=true or no best_model.pt
        use_onnx = (
            ONNXRUNTIME_AVAILABLE
            and TOKENIZERS_AVAILABLE
            and onnx_path is not None
            and effective_tokenizer_json is not None
            and (settings.prefer_onnx or not os.path.exists(pt_path) or not self._torch_available())
        )

        if use_onnx:
            self._load_onnx(onnx_path, effective_tokenizer_json)
            return

        self._load_pytorch(tokenizer_dir, pt_path)

    def _torch_available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_onnx(self, onnx_path: str, tokenizer_json: str):
        tok = FastTokenizer.from_file(tokenizer_json)
        tok.enable_padding(pad_id=0, pad_token="[PAD]", length=settings.max_seq_len)
        tok.enable_truncation(max_length=settings.max_seq_len)
        self.fast_tokenizer = tok

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.onnx_session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.model = self.onnx_session
        self.backend = "onnx"
        self.device = "cpu-onnx"
        print(f"ONNX model loaded from: {onnx_path}")

    def _load_pytorch(self, tokenizer_dir: str, pt_path: str):
        import torch
        from transformers import BertTokenizer
        from app.ml.models.bert_multitask import MultiTaskSentimentModel

        if self._folder_has_files(tokenizer_dir):
            self.tokenizer = BertTokenizer.from_pretrained(tokenizer_dir)
            print(f"Tokenizer loaded from local path: {tokenizer_dir}")
        else:
            self.tokenizer = BertTokenizer.from_pretrained(settings.base_model)
            print(f"Tokenizer loaded from HuggingFace hub: {settings.base_model}")

        has_weights = os.path.exists(pt_path)
        self.model = MultiTaskSentimentModel(
            model_name=settings.base_model,
            num_sentiment_classes=len(self.sentiment_labels),
            num_intent_classes=len(self.intent_labels),
            load_pretrained_encoder=not has_weights,
        )

        if has_weights:
            self.model.load_state_dict(
                torch.load(pt_path, map_location=self.device, weights_only=True)
            )
            print(f"Fine-tuned weights loaded from: {pt_path}")
        else:
            print(
                f"WARNING: No fine-tuned weights at {pt_path}. "
                "Using base pretrained weights — run scripts/train_model.py first."
            )

        self.model.eval()
        self.model.to(self.device)
        self.backend = "pytorch"
        print(f"Model ready on device: {self.device}")

    def detect_language(self, text: str) -> str:
        if not LANGDETECT_AVAILABLE:
            return "unknown"
        try:
            return detect(text)
        except LangDetectException:
            return "unknown"

    def _forward_batch(self, texts: List[str]) -> tuple[np.ndarray, np.ndarray]:
        if self.backend == "onnx":
            encodings = self.fast_tokenizer.encode_batch(texts)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            s_logits, i_logits = self.onnx_session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )
            return s_logits, i_logits

        import torch
        encoding = self.tokenizer(
            texts,
            max_length=settings.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attn_mask = encoding["attention_mask"].to(self.device)
        with torch.no_grad():
            s_logits, i_logits = self.model(input_ids, attn_mask)
        return s_logits.cpu().numpy(), i_logits.cpu().numpy()

    def analyze(self, text: str, language: str = "auto") -> dict:
        start = time.time()
        detected_lang = self.detect_language(text) if language == "auto" else language

        s_logits, i_logits = self._forward_batch([text])
        s_probs = _softmax(s_logits[0])
        i_probs = _softmax(i_logits[0])

        s_idx = int(s_probs.argmax())
        i_idx = int(i_probs.argmax())

        return {
            "text": text,
            "language_detected": detected_lang,
            "sentiment": self.sentiment_labels[s_idx],
            "sentiment_confidence": round(float(s_probs[s_idx]), 4),
            "intent": self.intent_labels[i_idx],
            "intent_confidence": round(float(i_probs[i_idx]), 4),
            "sentiment_scores": {
                label: round(float(p), 4)
                for label, p in zip(self.sentiment_labels, s_probs)
            },
            "intent_scores": {
                label: round(float(p), 4)
                for label, p in zip(self.intent_labels, i_probs)
            },
            "processing_ms": round((time.time() - start) * 1000, 2),
        }

    def analyze_batch(self, texts: List[str], batch_size: int = 32) -> List[dict]:
        results = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            languages = [self.detect_language(t) for t in chunk]

            s_logits, i_logits = self._forward_batch(chunk)
            s_probs_batch = _softmax(s_logits)
            i_probs_batch = _softmax(i_logits)

            for j, text in enumerate(chunk):
                s_idx = int(s_probs_batch[j].argmax())
                i_idx = int(i_probs_batch[j].argmax())

                results.append({
                    "text": text,
                    "language_detected": languages[j],
                    "sentiment": self.sentiment_labels[s_idx],
                    "sentiment_confidence": round(float(s_probs_batch[j][s_idx]), 4),
                    "intent": self.intent_labels[i_idx],
                    "intent_confidence": round(float(i_probs_batch[j][i_idx]), 4),
                    "sentiment_scores": {
                        label: round(float(p), 4)
                        for label, p in zip(self.sentiment_labels, s_probs_batch[j])
                    },
                    "intent_scores": {
                        label: round(float(p), 4)
                        for label, p in zip(self.intent_labels, i_probs_batch[j])
                    },
                    "processing_ms": 0.0,
                })
        return results
