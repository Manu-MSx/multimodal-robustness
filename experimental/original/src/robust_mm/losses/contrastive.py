"""Symmetric current-batch InfoNCE for the frozen alignment protocol.

The loss consumes paired 256-dimensional image and text projections.  It
normalizes each projection inside the loss, uses the diagonal as the paired
instance target in both directions, and forms one denominator over exactly
256 current-batch pairs.  Temperature ``0.07`` is a fixed scientific value,
not a learned parameter or prediction-calibration temperature.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ALIGNMENT_TEMPERATURE = 0.07
CONTRASTIVE_BATCH_SIZE = 256
PROJECTION_DIMENSION = 256


@dataclass(frozen=True, slots=True)
class InfoNCEConfig:
    """The fixed Packet 052 scientific configuration."""

    temperature: float = ALIGNMENT_TEMPERATURE
    batch_size: int = CONTRASTIVE_BATCH_SIZE
    projection_dimension: int = PROJECTION_DIMENSION

    def __post_init__(self) -> None:
        if self.temperature != ALIGNMENT_TEMPERATURE:
            raise ValueError(
                f"alignment temperature must be fixed at {ALIGNMENT_TEMPERATURE}"
            )
        if self.batch_size != CONTRASTIVE_BATCH_SIZE:
            raise ValueError(
                f"contrastive batch size must be exactly {CONTRASTIVE_BATCH_SIZE}"
            )
        if self.projection_dimension != PROJECTION_DIMENSION:
            raise ValueError(
                f"projection dimension must be exactly {PROJECTION_DIMENSION}"
            )


class SymmetricInfoNCELoss(nn.Module):
    """Compute symmetric image-to-text and text-to-image InfoNCE.

    The module is deliberately stateless: negatives are the other paired
    examples in the current batch, with no queue, memory bank, or cross-batch
    state.  Missing modalities must never enter the loss; the zero vectors
    produced by the project's missing-modality contract are rejected.
    """

    def __init__(self, config: InfoNCEConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = InfoNCEConfig()
        if not isinstance(config, InfoNCEConfig):
            raise TypeError("config must be an InfoNCEConfig")
        self.config = config

    def _validate_inputs(
        self, image_representations: Tensor, text_representations: Tensor
    ) -> None:
        for name, representations in (
            ("image_representations", image_representations),
            ("text_representations", text_representations),
        ):
            if not isinstance(representations, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if representations.ndim != 2:
                raise ValueError(f"{name} must be a rank-2 tensor")
            if not representations.is_floating_point():
                raise TypeError(f"{name} must use a floating-point dtype")

        if image_representations.shape != text_representations.shape:
            raise ValueError("image and text representations must have the same shape")
        if image_representations.shape[0] != self.config.batch_size:
            raise ValueError(
                f"contrastive batch size must be exactly {self.config.batch_size}"
            )
        if image_representations.shape[1] != self.config.projection_dimension:
            raise ValueError(
                "representation projection width must be exactly "
                f"{self.config.projection_dimension}"
            )
        if image_representations.device != text_representations.device:
            raise ValueError("image and text representations must be on the same device")
        if image_representations.dtype != text_representations.dtype:
            raise ValueError("image and text representations must use the same dtype")

        for name, representations in (
            ("image_representations", image_representations),
            ("text_representations", text_representations),
        ):
            if not torch.isfinite(representations).all().item():
                raise ValueError(f"{name} must contain only finite values")
            row_norms = torch.linalg.vector_norm(representations, ord=2, dim=1)
            if torch.any(row_norms == 0).item():
                raise ValueError(
                    f"{name} rows must have non-zero L2 norm; missing modalities "
                    "are not eligible for InfoNCE"
                )

    def forward(
        self,
        image_representations: Tensor,
        text_representations: Tensor,
        *,
        return_similarity_matrix: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return scalar symmetric loss and, optionally, its similarity matrix."""

        if type(return_similarity_matrix) is not bool:
            raise TypeError("return_similarity_matrix must be bool")
        self._validate_inputs(image_representations, text_representations)

        normalized_image = F.normalize(image_representations, p=2, dim=1)
        normalized_text = F.normalize(text_representations, p=2, dim=1)
        similarity = (
            normalized_image @ normalized_text.transpose(0, 1)
        ) / self.config.temperature
        targets = torch.arange(
            self.config.batch_size,
            dtype=torch.int64,
            device=similarity.device,
        )
        image_to_text = F.cross_entropy(similarity, targets)
        text_to_image = F.cross_entropy(similarity.transpose(0, 1), targets)
        loss = 0.5 * (image_to_text + text_to_image)

        if return_similarity_matrix:
            return loss, similarity
        return loss


__all__ = [
    "ALIGNMENT_TEMPERATURE",
    "CONTRASTIVE_BATCH_SIZE",
    "PROJECTION_DIMENSION",
    "InfoNCEConfig",
    "SymmetricInfoNCELoss",
]
