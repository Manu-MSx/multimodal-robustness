"""Ordinary decision-level Late Fusion on supplied CPU branch scores.

Scientific arithmetic from Mritunjay Singh, robust_mm, revision
214e6e6c89f2c33782a8a7dc5056752be596dd2b, models/late_fusion.py.
"""
from typing import NamedTuple

import torch
from torch import Tensor


class LateScores(NamedTuple):
    image_probabilities: Tensor
    text_probabilities: Tensor
    weights: Tensor
    fused_probabilities: Tensor
    logits: Tensor


def _log_weights(weights: Tensor) -> Tensor:
    negative_infinity = torch.full_like(weights, float("-inf"))
    return torch.where(weights > 0, torch.log(weights), negative_infinity)


def _weights(availability_mask: Tensor, *, dtype: torch.dtype) -> Tensor:
    availability = availability_mask.to(dtype=dtype)
    return availability / availability.sum(dim=1, keepdim=True)


def _multiclass_fusion(
    image_logits: Tensor, text_logits: Tensor, weights: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    image_probabilities = torch.softmax(image_logits, dim=1)
    text_probabilities = torch.softmax(text_logits, dim=1)
    fused_probabilities = (
        weights[:, 0:1] * image_probabilities
        + weights[:, 1:2] * text_probabilities
    )
    component_log_probabilities = torch.stack(
        (
            torch.log_softmax(image_logits, dim=1),
            torch.log_softmax(text_logits, dim=1),
        ),
        dim=1,
    )
    logits = torch.logsumexp(
        component_log_probabilities + _log_weights(weights).unsqueeze(2),
        dim=1,
    )
    return image_probabilities, text_probabilities, fused_probabilities, logits


def _multilabel_fusion(
    image_logits: Tensor, text_logits: Tensor, weights: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    image_probabilities = torch.sigmoid(image_logits)
    text_probabilities = torch.sigmoid(text_logits)
    fused_probabilities = (
        weights[:, 0:1] * image_probabilities
        + weights[:, 1:2] * text_probabilities
    )
    log_weight = _log_weights(weights).unsqueeze(2)
    stacked_logits = torch.stack((image_logits, text_logits), dim=1)
    log_positive = torch.logsumexp(
        log_weight + torch.nn.functional.logsigmoid(stacked_logits), dim=1
    )
    log_negative = torch.logsumexp(
        log_weight + torch.nn.functional.logsigmoid(-stacked_logits), dim=1
    )
    logits = log_positive - log_negative
    return image_probabilities, text_probabilities, fused_probabilities, logits


@torch.no_grad()
def combine_logits(image_logits: Tensor, text_logits: Tensor, availability_mask: Tensor, *, dataset: str) -> LateScores:
    """Combine two ordered [batch, classes] tensors. Mask columns are image, text."""
    widths = {"fashion": 142, "n24news": 24, "mmimdb": 23}
    if not isinstance(dataset, str) or dataset not in widths:
        raise ValueError("dataset must be fashion, n24news or mmimdb")
    for value in (image_logits, text_logits, availability_mask):
        if not isinstance(value, Tensor):
            raise TypeError("logits and availability_mask must be tensors")
        if value.device.type != "cpu" or value.layout != torch.strided:
            raise ValueError("inputs must be dense strided CPU tensors")
    if image_logits.dtype != torch.float32 or text_logits.dtype != torch.float32:
        raise TypeError("branch logits must have dtype float32")
    if (image_logits.ndim != 2 or image_logits.shape != text_logits.shape
            or image_logits.shape[0] == 0 or image_logits.shape[1] != widths[dataset]):
        raise ValueError("branch logits must share a nonempty [batch, dataset width] shape")
    if availability_mask.dtype != torch.bool:
        raise TypeError("availability_mask must have dtype bool")
    if availability_mask.shape != (image_logits.shape[0], 2):
        raise ValueError("availability_mask must have shape [batch, 2]")
    if not availability_mask.any(dim=1).all().item():
        raise ValueError("every row needs at least one available branch")
    if not (torch.isfinite(image_logits).all().item() and torch.isfinite(text_logits).all().item()):
        raise ValueError("branch logits must be finite")
    with torch.autocast(device_type="cpu", enabled=False):
        weights = _weights(availability_mask, dtype=image_logits.dtype)
        fusion = _multilabel_fusion if dataset == "mmimdb" else _multiclass_fusion
        image, text, probabilities, native = fusion(image_logits, text_logits, weights)
    return LateScores(image, text, weights, probabilities, native)
