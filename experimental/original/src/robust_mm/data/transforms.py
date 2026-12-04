"""Deterministic image decoding and pretrained ResNet-50 preprocessing."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


RESNET50_CANONICAL_PROTOCOL_ID = "resnet50_imagenet1k_v2_shared_recipe_v1"
RESNET50_HISTORICAL_PROTOCOL_ID = "fashion_resnet50_imagenet1k_v2"
RESNET50_PROTOCOL_ALIASES = MappingProxyType(
    {
        RESNET50_HISTORICAL_PROTOCOL_ID: RESNET50_CANONICAL_PROTOCOL_ID,
        RESNET50_CANONICAL_PROTOCOL_ID: RESNET50_CANONICAL_PROTOCOL_ID,
    }
)

_RESNET50_PREPROCESSING_RECIPE = {
    "schema": {"name": "image_preprocessing", "version": 1},
    "protocol_version": "1.0.0",
    "pretrained_weights": "torchvision.models.ResNet50_Weights.IMAGENET1K_V2",
    "decode": {"mode": "RGB", "channels": 3},
    "resize": {
        "rule": "shorter_edge",
        "size": 232,
        "interpolation": "bilinear",
        "antialias": True,
    },
    "center_crop": {"height": 224, "width": 224},
    "tensor": {"dtype": "float32", "range_before_normalization": [0.0, 1.0]},
    "normalize": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
}


def resnet50_preprocessing_metadata(
    protocol_id: str = RESNET50_HISTORICAL_PROTOCOL_ID,
) -> dict[str, object]:
    """Return structured, JSON-safe metadata for cache fingerprinting.

    A defensive copy prevents callers from mutating the frozen protocol. The
    metadata, rather than a Python transform representation, defines identity.
    """

    if protocol_id not in RESNET50_PROTOCOL_ALIASES:
        allowed = ", ".join(sorted(RESNET50_PROTOCOL_ALIASES))
        raise ValueError(f"unknown ResNet-50 preprocessing protocol; expected: {allowed}")
    metadata = deepcopy(_RESNET50_PREPROCESSING_RECIPE)
    return {
        "schema": metadata.pop("schema"),
        "protocol_id": protocol_id,
        **metadata,
    }


def load_rgb_image(path: str | Path) -> Image.Image:
    """Decode one image fully and return an independent three-channel RGB image."""

    image_path = Path(path)
    with Image.open(image_path) as image:
        image.load()
        return image.convert("RGB")


def build_resnet50_image_transform() -> transforms.Compose:
    """Build the deterministic evaluation transform for ImageNet-v2 ResNet-50.

    This exactly declares the spatial and normalization recipe used by
    ``ResNet50_Weights.IMAGENET1K_V2``: bilinear shorter-edge resize to 232,
    antialiasing, a centered 224-by-224 crop, float32 tensor conversion from
    ``[0, 255]`` to ``[0, 1]``, and ImageNet mean/standard-deviation scaling.
    """

    resize = _RESNET50_PREPROCESSING_RECIPE["resize"]
    crop = _RESNET50_PREPROCESSING_RECIPE["center_crop"]
    normalize = _RESNET50_PREPROCESSING_RECIPE["normalize"]
    interpolation = {
        "bilinear": InterpolationMode.BILINEAR,
    }[resize["interpolation"]]
    return transforms.Compose(
        [
            transforms.Resize(
                resize["size"],
                interpolation=interpolation,
                antialias=resize["antialias"],
            ),
            transforms.CenterCrop((crop["height"], crop["width"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalize["mean"],
                std=normalize["std"],
            ),
        ]
    )
