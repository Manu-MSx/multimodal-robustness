"""Installed configuration and CPU FP32 scoring interface for the ordinary GMU."""
from importlib.resources import as_file, files

import torch

from .early_cpu import _require_cpu_tensor
from .gmu import GMUConfig, GMUOutput, GatedMultimodalUnit, load_gmu_config


def packaged_config(dataset_id: str) -> GMUConfig:
    with as_file(files(__package__).joinpath("gmu.yaml")) as path:
        return load_gmu_config(path, dataset_id=dataset_id)


@torch.inference_mode()
def score_features(model: GatedMultimodalUnit, image_features: torch.Tensor,
                   text_features: torch.Tensor, *, availability_mask: torch.Tensor,
                   targets: torch.Tensor | None = None) -> GMUOutput:
    """Return all native GMU fields, including the unmodified normalized weights."""
    if not isinstance(model, GatedMultimodalUnit):
        raise TypeError("model must be a GatedMultimodalUnit")
    for name, parameter in model.named_parameters():
        _require_cpu_tensor(name, parameter, torch.float32)
    _require_cpu_tensor("image_features", image_features, torch.float32)
    _require_cpu_tensor("text_features", text_features, torch.float32)
    _require_cpu_tensor("availability_mask", availability_mask, torch.bool)
    if targets is not None:
        _require_cpu_tensor("targets", targets)
    with torch.autocast(device_type="cpu", enabled=False):
        return model(image_features, text_features, availability_mask=availability_mask, targets=targets)

