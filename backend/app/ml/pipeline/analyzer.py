import os
import time
import torch
import torch.nn.functional as F
from transformers import BertTokenizer
from typing import List

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

from app.ml.models.bert_multitask import MultiTaskSentimentModel
from app.core.config import settings


class SentimentAnalyzer:
    """
    Wrapper around MultiTaskSentimentModel that handles:
        - Loading model weights + tokenizer from disk
        - Language detection via langdetect
        - Tokenizing input text into BERT-ready tensors
        - Running inference and converting logits to probabilities to labels
        - Single-text analyze() and batched analyze_batch() methods
    """

    def __init__(self):
        self.model: MultiTaskSentimentModel = None
        self.tokenizer: BertTokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Hardcoded — never read from .env to avoid Pydantic v2 list-parsing issues
        self.sentiment_labels = ["negative", "neutral", "positive"]
        self.intent_labels    = ["complaint", "query", "praise", "feedback"]

    # ── helpers ───────────────────────────────────────────────────────────

    def _folder_has_files(self, path: str) -> bool:
        """Returns True only if path exists, is a directory, and is non-empty."""
        return (
            os.path.exists(path)
            and os.path.isdir(path)
            and len(os.listdir(path)) > 0
        )

    # ── Loading ───────────────────────────────────────────────────────────

    def load(self):
        """
        Load tokenizer and model weights from disk.

        Tokenizer loading order:
            1. data/models/tokenizer/  if folder exists AND is non-empty
               (populated by tokenizer.save_pretrained() at end of training)
            2. HuggingFace hub — downloads bert-base-multilingual-cased

        Model weights loading order:
            1. data/models/best_model.pt  if file exists
            2. Base pretrained weights with a warning
               (predictions will be random until you run train_model.py)
        """
        model_dir      = os.path.abspath(settings.model_dir)
        tokenizer_path = os.path.join(model_dir, "tokenizer")
        model_path     = os.path.join(model_dir, "best_model.pt")

        # ── Tokenizer ─────────────────────────────────────────────────────
        # Must check folder is non-empty — an empty tokenizer/ folder
        # causes OSError: "Can't load tokenizer for ..."
        if self._folder_has_files(tokenizer_path):
            self.tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
            print(f"Tokenizer loaded from local path: {tokenizer_path}")
        else:
            # Falls back to HuggingFace hub — downloads ~700MB on first run
            # then caches in ~/.cache/huggingface/
            self.tokenizer = BertTokenizer.from_pretrained(settings.base_model)
            print(f"Tokenizer loaded from HuggingFace hub: {settings.base_model}")

        # ── Model architecture ────────────────────────────────────────────
        self.model = MultiTaskSentimentModel(
            model_name=settings.base_model,
            num_sentiment_classes=len(self.sentiment_labels),
            num_intent_classes=len(self.intent_labels),
        )

        # ── Weights ───────────────────────────────────────────────────────
        if os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
            print(f"Fine-tuned weights loaded from: {model_path}")
        else:
            print(
                f"WARNING: No fine-tuned weights at {model_path}. "
                "Using base pretrained weights — run scripts/train_model.py first."
            )

        self.model.eval()
        self.model.to(self.device)
        print(f"Model ready on device: {self.device}")

    # ── Language detection ────────────────────────────────────────────────

    def detect_language(self, text: str) -> str:
        """
        Detect language using langdetect.
        Returns ISO 639-1 code e.g. 'en', 'de', 'fr'.
        Returns 'unknown' if detection fails.
        """
        if not LANGDETECT_AVAILABLE:
            return "unknown"
        try:
            return detect(text)
        except LangDetectException:
            return "unknown"

    # ── Tokenization ──────────────────────────────────────────────────────

    def _tokenize(self, texts: List[str]) -> dict:
        """
        Tokenize a list of texts into BERT-ready tensors.
        Returns dict with input_ids and attention_mask tensors.
        """
        return self.tokenizer(
            texts,
            max_length=settings.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    # ── Single text inference ─────────────────────────────────────────────

    def analyze(self, text: str, language: str = "auto") -> dict:
        """Analyze sentiment and intent of a single text."""
        start = time.time()

        detected_lang = self.detect_language(text) if language == "auto" else language

        encoding  = self._tokenize([text])
        input_ids = encoding["input_ids"].to(self.device)
        attn_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            sentiment_logits, intent_logits = self.model(input_ids, attn_mask)

        s_probs = F.softmax(sentiment_logits[0], dim=-1).cpu().numpy()
        i_probs = F.softmax(intent_logits[0],    dim=-1).cpu().numpy()

        s_idx = int(s_probs.argmax())
        i_idx = int(i_probs.argmax())

        return {
            "text":                   text,
            "language_detected":      detected_lang,
            "sentiment":              self.sentiment_labels[s_idx],
            "sentiment_confidence":   round(float(s_probs[s_idx]), 4),
            "intent":                 self.intent_labels[i_idx],
            "intent_confidence":      round(float(i_probs[i_idx]), 4),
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

    # ── Batch inference ───────────────────────────────────────────────────

    def analyze_batch(self, texts: List[str], batch_size: int = 32) -> List[dict]:
        """
        Analyze a list of texts in mini-batches of 32 to avoid OOM errors.
        Order is preserved: results[i] corresponds to texts[i].
        """
        results = []

        for i in range(0, len(texts), batch_size):
            chunk     = texts[i : i + batch_size]
            languages = [self.detect_language(t) for t in chunk]

            encoding  = self._tokenize(chunk)
            input_ids = encoding["input_ids"].to(self.device)
            attn_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                sentiment_logits, intent_logits = self.model(input_ids, attn_mask)

            s_probs_batch = F.softmax(sentiment_logits, dim=-1).cpu().numpy()
            i_probs_batch = F.softmax(intent_logits,    dim=-1).cpu().numpy()

            for j, text in enumerate(chunk):
                s_idx = int(s_probs_batch[j].argmax())
                i_idx = int(i_probs_batch[j].argmax())

                results.append({
                    "text":                 text,
                    "language_detected":    languages[j],
                    "sentiment":            self.sentiment_labels[s_idx],
                    "sentiment_confidence": round(float(s_probs_batch[j][s_idx]), 4),
                    "intent":               self.intent_labels[i_idx],
                    "intent_confidence":    round(float(i_probs_batch[j][i_idx]), 4),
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
