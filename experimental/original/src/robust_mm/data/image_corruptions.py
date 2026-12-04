"""Deterministic raw-input image corruptions for the frozen stress protocol.

Corruption is applied to a decoded RGB image on the ``[0, 1]`` pixel scale
before ResNet resizing, cropping, normalization, or frozen encoding.  The
module never writes a corrupted image and never mutates its input.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import torch
import yaml

from robust_mm.config.paths import resolve_paths


_CONFIG_RELATIVE_PATH = Path("configs") / "corruptions" / "image.yaml"
_SEVERITY_ORDER = ("mild", "medium", "severe")
_CORRUPTIONS = ("clean", "gaussian_noise", "gaussian_blur", "jpeg")
_MAX_SEED = (1 << 63) - 1


def _config_path(config_path: str | Path | None) -> Path:
    if config_path is None:
        return resolve_paths().project_root / _CONFIG_RELATIVE_PATH
    return Path(config_path).expanduser().resolve()


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"image corruption config field {key!r} must be a mapping")
    return value


def _validate_protocol(payload: object, *, source: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"image corruption config must contain a mapping: {source}")
    if payload.get("schema") != {"name": "image_corruptions", "version": 1}:
        raise ValueError("unsupported image corruption config schema")
    if payload.get("protocol_id") != "image_corruptions_v1":
        raise ValueError("unsupported image corruption protocol_id")
    if payload.get("protocol_version") != "1.0.0":
        raise ValueError("unsupported image corruption protocol_version")
    if payload.get("stage") != "decoded_raw_rgb_before_resnet_preprocessing":
        raise ValueError("image corruption stage must remain raw-before-preprocessing")
    if payload.get("severity_order") != list(_SEVERITY_ORDER):
        raise ValueError("image corruption severity order must be mild/medium/severe")

    input_contract = _require_mapping(payload, "input_contract")
    if input_contract != {
        "pil_mode": "RGB",
        "tensor_layout": "CHW",
        "tensor_dtype": "floating",
        "pixel_range": [0.0, 1.0],
    }:
        raise ValueError("image corruption raw-input contract changed")
    output_contract = _require_mapping(payload, "output_contract")
    if output_contract != {
        "type": "same_as_input",
        "tensor_quantization": "uint8_equivalent",
    }:
        raise ValueError("image corruption output contract changed")

    seed_contract = _require_mapping(payload, "seed_contract")
    if seed_contract.get("owner") != "PACKET_031" or seed_contract.get(
        "components"
    ) != ["sample_id", "corruption_family", "severity", "global_seed"]:
        raise ValueError("image corruption seed contract changed")

    corruptions = _require_mapping(payload, "corruptions")
    if set(corruptions) != set(_CORRUPTIONS):
        raise ValueError("image corruption families differ from the frozen protocol")
    clean = _require_mapping(corruptions, "clean")
    if clean.get("severity") != "clean" or clean.get("operation") != "independent_copy":
        raise ValueError("clean image corruption contract changed")

    noise_config = _require_mapping(corruptions, "gaussian_noise")
    blur_config = _require_mapping(corruptions, "gaussian_blur")
    jpeg_config = _require_mapping(corruptions, "jpeg")
    noise = _require_mapping(noise_config, "values")
    blur = _require_mapping(blur_config, "values")
    jpeg = _require_mapping(jpeg_config, "values")
    if noise_config.get("rng") != "numpy.PCG64":
        raise ValueError("Gaussian-noise rng must remain numpy.PCG64")
    if noise_config.get("pixel_scale") != [0.0, 1.0] or noise_config.get(
        "clipping"
    ) != [0.0, 1.0]:
        raise ValueError("Gaussian-noise pixel scale or clipping changed")
    if blur_config.get("implementation") != "Pillow.ImageFilter.GaussianBlur":
        raise ValueError("Gaussian-blur implementation changed")
    if jpeg_config.get("implementation") != "Pillow.JPEG":
        raise ValueError("JPEG implementation changed")
    if _require_mapping(jpeg_config, "encoder") != {
        "subsampling": 2,
        "optimize": False,
        "progressive": False,
    }:
        raise ValueError("JPEG encoder parameters changed")
    if noise != {"mild": 0.05, "medium": 0.10, "severe": 0.20}:
        raise ValueError("Gaussian-noise severities differ from the frozen protocol")
    if blur != {"mild": 1.0, "medium": 2.0, "severe": 4.0}:
        raise ValueError("Gaussian-blur severities differ from the frozen protocol")
    if set(jpeg) != set(_SEVERITY_ORDER) or len(jpeg) != len(_SEVERITY_ORDER):
        raise ValueError("JPEG config must contain exactly mild/medium/severe values")
    jpeg_values = tuple(jpeg[name] for name in _SEVERITY_ORDER)
    if any(type(value) is not int or not 1 <= value <= 95 for value in jpeg_values):
        raise ValueError("JPEG qualities must be integers in [1, 95]")
    if not jpeg_values[0] > jpeg_values[1] > jpeg_values[2]:
        raise ValueError("JPEG qualities must decrease from mild to severe")
    return payload


@lru_cache(maxsize=None)
def _load_validated_config(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"image corruption config is missing: {path}") from error
    return _validate_protocol(payload, source=path)


def load_image_corruption_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a defensive copy of the validated frozen corruption protocol."""

    path = _config_path(config_path)
    return deepcopy(_load_validated_config(str(path)))


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be a non-negative integer <= {_MAX_SEED}")


def _validate_image(image: Image.Image | torch.Tensor) -> None:
    if isinstance(image, Image.Image):
        if image.mode != "RGB":
            raise ValueError("PIL image corruption input must already be decoded as RGB")
        if image.width < 1 or image.height < 1:
            raise ValueError("image dimensions must be positive")
        return
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a PIL RGB image or a raw float tensor")
    if image.device.type != "cpu":
        raise ValueError("raw tensor corruption input must be on CPU")
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("raw tensor corruption input must have RGB CHW shape")
    if not image.is_floating_point():
        raise ValueError("raw tensor corruption input must use a floating dtype")
    if image.numel() == 0 or not bool(torch.isfinite(image).all()):
        raise ValueError("raw tensor corruption input must be finite and non-empty")
    if float(image.min()) < 0.0 or float(image.max()) > 1.0:
        raise ValueError("raw tensor corruption input must be on the [0, 1] scale")


def _severity_value(
    config: dict[str, Any], corruption: str, severity: str | float
) -> float:
    if corruption == "clean":
        if severity != "clean":
            raise ValueError("clean severity must be the string 'clean'")
        return 0.0
    values = config["corruptions"][corruption]["values"]
    if isinstance(severity, str):
        if severity not in _SEVERITY_ORDER:
            raise ValueError("severity must be mild, medium, or severe")
        return float(values[severity])
    if type(severity) not in (int, float) or not np.isfinite(severity):
        raise ValueError("severity must be a frozen name or finite numeric value")
    numeric = float(severity)
    if numeric not in {float(value) for value in values.values()}:
        raise ValueError(f"{numeric} is not a frozen severity for {corruption}")
    return numeric


def _to_unit_array(image: Image.Image | torch.Tensor) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image, dtype=np.float64) / 255.0
    return image.detach().numpy().transpose(1, 2, 0).astype(np.float64, copy=True)


def _unit_array_to_pil(array: np.ndarray) -> Image.Image:
    encoded = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(encoded, mode="RGB")


def _restore_type(
    image: Image.Image,
    original: Image.Image | torch.Tensor,
) -> Image.Image | torch.Tensor:
    if isinstance(original, Image.Image):
        return image
    array = np.asarray(image, dtype=np.float64) / 255.0
    chw = np.ascontiguousarray(array.transpose(2, 0, 1))
    return torch.from_numpy(chw).to(dtype=original.dtype)


def _gaussian_noise(
    image: Image.Image | torch.Tensor,
    sigma: float,
    seed: int,
) -> Image.Image | torch.Tensor:
    pixels = _to_unit_array(image)
    generator = np.random.Generator(np.random.PCG64(seed))
    corrupted = np.clip(
        pixels + generator.normal(0.0, sigma, size=pixels.shape),
        0.0,
        1.0,
    )
    return _restore_type(_unit_array_to_pil(corrupted), image)


def _gaussian_blur(
    image: Image.Image | torch.Tensor,
    sigma: float,
) -> Image.Image | torch.Tensor:
    source = image.copy() if isinstance(image, Image.Image) else _unit_array_to_pil(
        _to_unit_array(image)
    )
    corrupted = source.filter(ImageFilter.GaussianBlur(radius=sigma))
    return _restore_type(corrupted, image)


def _jpeg(
    image: Image.Image | torch.Tensor,
    quality: int,
    encoder: dict[str, Any],
) -> Image.Image | torch.Tensor:
    source = image.copy() if isinstance(image, Image.Image) else _unit_array_to_pil(
        _to_unit_array(image)
    )
    buffer = BytesIO()
    source.save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=int(encoder["subsampling"]),
        optimize=bool(encoder["optimize"]),
        progressive=bool(encoder["progressive"]),
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded.load()
        corrupted = decoded.convert("RGB").copy()
    return _restore_type(corrupted, image)


def corrupt_image(
    image: Image.Image | torch.Tensor,
    corruption: str,
    severity: str | float,
    seed: int,
) -> Image.Image | torch.Tensor:
    """Apply one frozen corruption before ResNet preprocessing.

    ``seed`` is the final per-sample seed supplied by the later corruption
    manifest.  Packet 031 derives it from stable sample identity, corruption
    family, severity, and the global corruption seed.
    """

    _validate_seed(seed)
    _validate_image(image)
    if not isinstance(corruption, str) or corruption not in _CORRUPTIONS:
        allowed = ", ".join(_CORRUPTIONS)
        raise ValueError(f"unknown image corruption; expected one of: {allowed}")
    config = _load_validated_config(str(_config_path(None)))
    value = _severity_value(config, corruption, severity)

    if corruption == "clean":
        return image.copy() if isinstance(image, Image.Image) else image.clone()
    if corruption == "gaussian_noise":
        return _gaussian_noise(image, value, seed)
    if corruption == "gaussian_blur":
        return _gaussian_blur(image, value)
    jpeg_config = config["corruptions"]["jpeg"]
    return _jpeg(image, int(value), jpeg_config["encoder"])


__all__ = ["corrupt_image", "load_image_corruption_config"]
