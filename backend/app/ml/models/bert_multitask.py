import torch
import torch.nn as nn
from transformers import BertModel


class MultiTaskSentimentModel(nn.Module):
    """
    Dual-head classifier built on top of multilingual BERT (mBERT).

    Architecture:
        Input text
            ↓
        BertTokenizer  (done outside this class, in analyzer.py)
            ↓
        BertModel (bert-base-multilingual-cased)
            ↓
        outputs.pooler_output  →  shape: (batch_size, 768)
            ↓              ↓
        sentiment_head    intent_head
            ↓              ↓
        (batch, 3)      (batch, 4)
        neg/neu/pos     complaint/query/praise/feedback

    Why shared encoder:
        - One BERT encoder serves both tasks — halves parameters vs two separate models
        - Forces shared representations that are jointly useful for both tasks
        - In practice this often improves both F1 scores vs single-task models

    Args:
        model_name:             HuggingFace model string. Default: bert-base-multilingual-cased
        num_sentiment_classes:  3  (negative, neutral, positive)
        num_intent_classes:     4  (complaint, query, praise, feedback)
        dropout:                Dropout probability applied before each head. Default 0.3
    """

    def __init__(
        self,
        model_name: str = "bert-base-multilingual-cased",
        num_sentiment_classes: int = 3,
        num_intent_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ── Shared encoder ────────────────────────────────────────────────
        # from_pretrained downloads weights on first run (~700MB),
        # then caches them in ~/.cache/huggingface/
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768 for bert-base

        # Shared dropout applied to CLS token before both heads
        self.dropout = nn.Dropout(dropout)

        # ── Sentiment head ────────────────────────────────────────────────
        # 768 → 256 → ReLU → Dropout → num_sentiment_classes
        self.sentiment_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_sentiment_classes),
        )

        # ── Intent head ───────────────────────────────────────────────────
        # Same structure as sentiment head but outputs num_intent_classes
        self.intent_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_intent_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,        # shape: (batch_size, seq_len)
        attention_mask: torch.Tensor,   # shape: (batch_size, seq_len)  1=real token, 0=padding
        token_type_ids: torch.Tensor = None,  # optional, not needed for single-sentence tasks
    ) -> tuple:
        """
        Forward pass through shared encoder then both classification heads.

        Args:
            input_ids:      Token IDs from BertTokenizer. Shape (batch_size, seq_len).
            attention_mask: 1 for real tokens, 0 for padding. Shape (batch_size, seq_len).
            token_type_ids: Segment IDs. Optional — not needed here.

        Returns:
            Tuple of (sentiment_logits, intent_logits)
            sentiment_logits: shape (batch_size, 3)  — raw unnormalized scores
            intent_logits:    shape (batch_size, 4)  — raw unnormalized scores

            These are LOGITS not probabilities.
            Apply F.softmax(logits, dim=-1) to get probabilities.
            Apply logits.argmax(dim=-1) to get predicted class index.
        """
        # Run text through BERT encoder
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        # pooler_output is the CLS token representation
        # Shape: (batch_size, 768)
        # This is the sentence-level representation BERT uses for classification tasks
        cls_output = self.dropout(outputs.pooler_output)

        # Pass through both heads independently
        sentiment_logits = self.sentiment_head(cls_output)  # (batch_size, 3)
        intent_logits    = self.intent_head(cls_output)     # (batch_size, 4)

        return sentiment_logits, intent_logits
