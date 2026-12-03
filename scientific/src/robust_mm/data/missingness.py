"""Shared representation-level missing-modality masking.

The canonical boolean mask is ordered ``(image, text)``. Unavailable
representations are replaced with exact zero vectors before learned fusion;
the same authoritative availability bits are returned for every model family.
This module does not represent absence as a raw-input corruption or learned
missing token.
"""

from __future__ import annotations

import torch


def _validate_representation(name: str, value: object) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must use a dense strided tensor layout")
    if value.ndim != 2:
        raise ValueError(f"{name} must have rank 2 [batch, dimension]")
    if value.shape[0] < 1:
        raise ValueError("representation batch must contain at least one sample")
    if value.shape[1] < 1:
        raise ValueError(f"{name} representation dimension must be at least 1")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating representation dtype")
    return value


def _validate_mask(mask: object, *, batch_size: int) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch.Tensor")
    if mask.layout != torch.strided:
        raise ValueError("mask must use a dense strided tensor layout")
    if mask.dtype != torch.bool:
        raise ValueError("mask must use boolean dtype bool")
    if tuple(mask.shape) != (batch_size, 2):
        raise ValueError("mask must have canonical shape [batch, 2]")
    both_missing = ~mask.any(dim=1)
    if bool(both_missing.any().item()):
        row = int(torch.nonzero(both_missing, as_tuple=False)[0, 0].item())
        raise ValueError(f"both modalities missing is invalid at batch row {row}")
    return mask


def apply_availability_mask(
    z_image: torch.Tensor,
    z_text: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero unavailable representations and propagate the canonical mask.

    Inputs are batched representation tensors. Their feature dimensions and
    floating dtypes may differ, but their batch size and device must match the
    authoritative boolean ``mask`` shaped ``[batch, 2]`` in fixed image-first,
    text-second order. The operation is out-of-place and differentiable only
    through available pathways.
    """

    image = _validate_representation("z_image", z_image)
    text = _validate_representation("z_text", z_text)
    if image.shape[0] != text.shape[0]:
        raise ValueError("image and text representation batch sizes must match")
    availability = _validate_mask(mask, batch_size=image.shape[0])
    if not (image.device == text.device == availability.device):
        raise ValueError("representations and mask must be on the same device")

    image_available = availability[:, 0].unsqueeze(1)
    text_available = availability[:, 1].unsqueeze(1)
    masked_image = torch.where(image_available, image, torch.zeros_like(image))
    masked_text = torch.where(text_available, text, torch.zeros_like(text))
    propagated = availability.detach().clone(memory_format=torch.contiguous_format)
    return masked_image, masked_text, propagated


__all__ = ["apply_availability_mask"]
