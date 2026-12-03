"""Installed configuration and synthetic CPU scoring boundary for ordinary Early Fusion."""
from importlib.resources import as_file, files

import torch

from .early_fusion import EarlyFusionClassifier, EarlyFusionConfig, EarlyFusionOutput, load_early_fusion_config


def packaged_config(dataset_id: str) -> EarlyFusionConfig:
    resource = files(__package__).joinpath("early_fusion.yaml")
    with as_file(resource) as path:
        return load_early_fusion_config(path, dataset_id=dataset_id)


def _require_cpu_tensor(name, value, dtype=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"{name} must be a dense strided CPU tensor")
    if dtype is not None and value.dtype != dtype:
        raise TypeError(f"{name} must use {dtype}")


@torch.inference_mode()
def score_features(model: EarlyFusionClassifier, image_features: torch.Tensor,
                   text_features: torch.Tensor, *, availability_mask: torch.Tensor,
                   targets: torch.Tensor | None = None) -> EarlyFusionOutput:
    """Return the five historical output fields on the CPU FP32 example domain."""
    if not isinstance(model, EarlyFusionClassifier):
        raise TypeError("model must be an EarlyFusionClassifier")
    for name, parameter in model.named_parameters():
        _require_cpu_tensor(name, parameter, torch.float32)
    _require_cpu_tensor("image_features", image_features, torch.float32)
    _require_cpu_tensor("text_features", text_features, torch.float32)
    _require_cpu_tensor("availability_mask", availability_mask, torch.bool)
    if targets is not None:
        _require_cpu_tensor("targets", targets)
    with torch.autocast(device_type="cpu", enabled=False):
        return model(image_features, text_features, availability_mask=availability_mask, targets=targets)

