"""Frozen DistilBERT text features with tokenizer- and cache-safe identity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json

import torch
from torch import Tensor, nn
import tokenizers
import transformers
from transformers import AutoModel, AutoTokenizer


DISTILBERT_MODEL_ID = "distilbert/distilbert-base-uncased"
DISTILBERT_MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
DISTILBERT_ENCODER_ID = (
    f"{DISTILBERT_MODEL_ID}@{DISTILBERT_MODEL_REVISION}"
)
DISTILBERT_TOKENIZATION_PROTOCOL_ID = (
    "distilbert_base_uncased_512_first_token_v1"
)
DISTILBERT_MAX_LENGTH = 512
DISTILBERT_REPRESENTATION_KIND = "first_token_last_hidden_state"
DISTILBERT_REPRESENTATION_DIMENSION = 768

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _tokenizer_metadata() -> dict[str, object]:
    return {
        "id": DISTILBERT_MODEL_ID,
        "revision": DISTILBERT_MODEL_REVISION,
        "implementation": "DistilBertTokenizerFast",
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "use_fast": True,
    }


def _tokenization_metadata() -> dict[str, object]:
    return {
        "protocol_id": DISTILBERT_TOKENIZATION_PROTOCOL_ID,
        "raw_corruption_order": "before_tokenization",
        "add_special_tokens": True,
        "padding": "longest",
        "truncation": True,
        "max_length": DISTILBERT_MAX_LENGTH,
        "return_attention_mask": True,
    }


def distilbert_tokenization_fingerprint() -> str:
    """Fingerprint every tokenizer choice that can alter produced token IDs."""

    identity = {
        "tokenizer": _tokenizer_metadata(),
        "tokenization": _tokenization_metadata(),
    }
    return sha256(_canonical_json_bytes(identity)).hexdigest()


def distilbert_encoder_metadata() -> dict[str, object]:
    """Return canonical representation-affecting identity for cache keys."""

    return {
        "schema": {
            "name": "robust_mm.frozen_text_encoder",
            "version": 1,
        },
        "model": {
            "id": DISTILBERT_MODEL_ID,
            "revision": DISTILBERT_MODEL_REVISION,
            "architecture": "DistilBertModel",
            "transformers_version": transformers.__version__,
        },
        "tokenizer": _tokenizer_metadata(),
        "tokenization": _tokenization_metadata(),
        "tokenization_fingerprint": distilbert_tokenization_fingerprint(),
        "representation": {
            "kind": DISTILBERT_REPRESENTATION_KIND,
            "dimension": DISTILBERT_REPRESENTATION_DIMENSION,
            "attention_mask_contract": "first_token_must_be_available",
            "learned_projection_inside_encoder": False,
        },
        "execution": {
            "parameters_frozen": True,
            "default_mode": "eval",
        },
    }


def distilbert_encoder_fingerprint() -> str:
    """SHA-256 over canonical tokenizer, model, and representation metadata."""

    return sha256(_canonical_json_bytes(distilbert_encoder_metadata())).hexdigest()


class FrozenDistilBertEncoder(nn.Module):
    """Pretrained DistilBERT exposing its frozen 768-D first-token feature.

    Callers pass raw text to :meth:`tokenize` or :meth:`encode_texts` only
    after applying any raw-text corruption. The wrapper performs no linguistic
    cleaning or learned projection; the 256-D projection remains downstream.
    """

    encoder_id = DISTILBERT_ENCODER_ID
    representation_kind = DISTILBERT_REPRESENTATION_KIND
    output_dimension = DISTILBERT_REPRESENTATION_DIMENSION
    max_length = DISTILBERT_MAX_LENGTH

    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            DISTILBERT_MODEL_ID,
            revision=DISTILBERT_MODEL_REVISION,
            use_fast=True,
        )
        self.backbone = AutoModel.from_pretrained(
            DISTILBERT_MODEL_ID,
            revision=DISTILBERT_MODEL_REVISION,
        )
        if not bool(getattr(self.tokenizer, "is_fast", False)):
            raise ValueError("the frozen contract requires a fast tokenizer")
        if int(getattr(self.tokenizer, "model_max_length", 0)) < self.max_length:
            raise ValueError("tokenizer model_max_length is below the frozen 512 limit")
        hidden_size = int(getattr(self.backbone.config, "hidden_size", 0))
        if hidden_size != self.output_dimension:
            raise ValueError(
                "DistilBERT hidden size changed: "
                f"expected {self.output_dimension}, found {hidden_size}"
            )
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.train(False)

    @property
    def encoder_version(self) -> str:
        return transformers.__version__

    @property
    def metadata(self) -> dict[str, object]:
        return distilbert_encoder_metadata()

    @property
    def fingerprint(self) -> str:
        return distilbert_encoder_fingerprint()

    @property
    def preprocessing_fingerprint(self) -> str:
        return distilbert_tokenization_fingerprint()

    def train(self, mode: bool = True) -> FrozenDistilBertEncoder:
        """Keep the frozen backbone in evaluation mode for every caller."""

        super().train(False)
        return self

    def tokenize(self, texts: Sequence[str]) -> dict[str, Tensor]:
        """Tokenize already-corrupted raw texts under the frozen 512 policy."""

        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        if not texts:
            raise ValueError("texts must not be empty")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must be a sequence of strings")
        encoded = self.tokenizer(
            list(texts),
            add_special_tokens=True,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def encode_texts(self, texts: Sequence[str]) -> Tensor:
        """Tokenize caller-supplied text and extract frozen representations."""

        tokens = self.tokenize(texts)
        device = next(self.backbone.parameters()).device
        return self(
            input_ids=tokens["input_ids"].to(device),
            attention_mask=tokens["attention_mask"].to(device),
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Pool the available first token from the final hidden-state sequence."""

        if not isinstance(input_ids, Tensor) or not isinstance(attention_mask, Tensor):
            raise TypeError("input_ids and attention_mask must be torch tensors")
        if input_ids.ndim != 2 or attention_mask.ndim != 2:
            raise ValueError("input_ids and attention_mask must be 2D")
        if input_ids.shape != attention_mask.shape:
            raise ValueError("input_ids and attention_mask must have the same shape")
        if input_ids.dtype not in _INTEGER_DTYPES:
            raise TypeError("input_ids must use an integer dtype")
        if attention_mask.dtype not in _INTEGER_DTYPES | {torch.bool}:
            raise TypeError("attention_mask must use a Boolean or integer dtype")
        if input_ids.device != attention_mask.device:
            raise ValueError("input_ids and attention_mask must use the same device")
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("token batches must not be empty")
        if input_ids.shape[1] > self.max_length:
            raise ValueError("token sequence exceeds the frozen maximum length of 512")
        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("attention_mask must contain only zero or one")
        if not torch.all(attention_mask[:, 0] == 1):
            raise ValueError("the pooled first token must be available")

        with torch.no_grad():
            output = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            representation = output.last_hidden_state[:, 0, :]
        if representation.ndim != 2 or representation.shape[1] != self.output_dimension:
            raise RuntimeError("DistilBERT returned an incompatible hidden representation")
        return representation


__all__ = [
    "DISTILBERT_ENCODER_ID",
    "DISTILBERT_MAX_LENGTH",
    "DISTILBERT_MODEL_ID",
    "DISTILBERT_MODEL_REVISION",
    "DISTILBERT_REPRESENTATION_DIMENSION",
    "DISTILBERT_REPRESENTATION_KIND",
    "FrozenDistilBertEncoder",
    "distilbert_encoder_fingerprint",
    "distilbert_encoder_metadata",
    "distilbert_tokenization_fingerprint",
]
