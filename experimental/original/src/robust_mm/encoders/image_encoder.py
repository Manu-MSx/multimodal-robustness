"""Frozen pretrained ResNet-50 feature extraction with cache-safe identity."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json

import torch
from torch import Tensor, nn
import torchvision
from torchvision.models import ResNet50_Weights, resnet50

from robust_mm.data.transforms import (
    RESNET50_CANONICAL_PROTOCOL_ID,
    build_resnet50_image_transform,
    resnet50_preprocessing_metadata,
)


RESNET50_ENCODER_ID = (
    "torchvision.models.resnet50/ResNet50_Weights.IMAGENET1K_V2"
)
RESNET50_REPRESENTATION_KIND = "penultimate_avgpool"
RESNET50_REPRESENTATION_DIMENSION = 2048
RESNET50_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _torchvision_public_version() -> str:
    """Return the representation-relevant release without a CPU/CUDA build tag."""

    return torchvision.__version__.split("+", 1)[0]


def _preprocessing_fingerprint() -> str:
    metadata = resnet50_preprocessing_metadata(RESNET50_CANONICAL_PROTOCOL_ID)
    return sha256(_canonical_json_bytes(metadata)).hexdigest()


def resnet50_encoder_metadata() -> dict[str, object]:
    """Return deterministic encoder metadata suitable for cache identity.

    The public torchvision release and exact weight enum distinguish the
    backbone. The dataset-neutral preprocessing record distinguishes every
    input transformation that can alter the representation. Runtime device,
    hostname, filesystem paths, and CPU/CUDA build tags are deliberately
    excluded from scientific identity.
    """

    preprocessing = resnet50_preprocessing_metadata(
        RESNET50_CANONICAL_PROTOCOL_ID
    )
    return {
        "schema": {
            "name": "robust_mm.frozen_image_encoder",
            "version": 1,
        },
        "encoder_id": RESNET50_ENCODER_ID,
        "encoder_version": _torchvision_public_version(),
        "weights": {
            "enum": "torchvision.models.ResNet50_Weights.IMAGENET1K_V2",
            "url": RESNET50_WEIGHTS.url,
        },
        "representation": {
            "kind": RESNET50_REPRESENTATION_KIND,
            "dimension": RESNET50_REPRESENTATION_DIMENSION,
            "learned_projection_inside_encoder": False,
        },
        "execution": {
            "parameters_frozen": True,
            "default_mode": "eval",
        },
        "preprocessing": preprocessing,
        "preprocessing_fingerprint": sha256(
            _canonical_json_bytes(preprocessing)
        ).hexdigest(),
    }


def resnet50_encoder_fingerprint() -> str:
    """SHA-256 over canonical representation-affecting encoder metadata."""

    return sha256(_canonical_json_bytes(resnet50_encoder_metadata())).hexdigest()


class FrozenResNet50Encoder(nn.Module):
    """Pretrained ResNet-50 exposing its 2,048-D penultimate representation.

    Inputs must already have passed through the shared preprocessing transform.
    Raw-image corruption therefore remains an explicit caller-owned step before
    preprocessing and encoding.
    """

    encoder_id = RESNET50_ENCODER_ID
    representation_kind = RESNET50_REPRESENTATION_KIND
    output_dimension = RESNET50_REPRESENTATION_DIMENSION

    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet50(weights=RESNET50_WEIGHTS)
        self.backbone.fc = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.train(False)

    @property
    def encoder_version(self) -> str:
        return _torchvision_public_version()

    @property
    def metadata(self) -> dict[str, object]:
        return resnet50_encoder_metadata()

    @property
    def fingerprint(self) -> str:
        return resnet50_encoder_fingerprint()

    @property
    def preprocessing_fingerprint(self) -> str:
        return _preprocessing_fingerprint()

    @staticmethod
    def build_preprocessing_transform():
        """Return the single shared 224/ImageNet evaluation transform."""

        return build_resnet50_image_transform()

    def train(self, mode: bool = True) -> FrozenResNet50Encoder:
        """Keep the frozen backbone in evaluation mode for every caller."""

        super().train(False)
        return self

    def forward(self, images: Tensor) -> Tensor:
        """Extract deterministic penultimate features from a preprocessed batch."""

        if not isinstance(images, Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4:
            raise ValueError("images must be a 4D batch shaped [N, 3, H, W]")
        if images.shape[1] != 3:
            raise ValueError("images must contain exactly three RGB channels")
        if not torch.is_floating_point(images):
            raise TypeError("images must use a floating-point dtype")
        with torch.no_grad():
            return self.backbone(images)


__all__ = [
    "FrozenResNet50Encoder",
    "RESNET50_ENCODER_ID",
    "RESNET50_REPRESENTATION_DIMENSION",
    "RESNET50_REPRESENTATION_KIND",
    "resnet50_encoder_fingerprint",
    "resnet50_encoder_metadata",
]
