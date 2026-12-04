"""Deterministic raw-text corruptions for the frozen stress protocol.

Corruption operates on usable whitespace-token units before DistilBERT
tokenization or frozen encoding.  It never mutates the caller's string,
invents replacement content, or applies linguistic normalization.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import yaml

from robust_mm.config.paths import resolve_paths


_CONFIG_RELATIVE_PATH = Path("configs") / "corruptions" / "text.yaml"
_SEVERITY_ORDER = ("mild", "medium", "severe")
_CORRUPTIONS = ("clean", "token_deletion", "truncation")
_MAX_SEED = (1 << 63) - 1
_TOKEN_CONTRACT = {
    "unit": "python_str_split_whitespace",
    "output_separator": "single_ascii_space",
    "preserve_order": True,
    "empty_output": "empty_string",
    "nonempty_minimum_tokens": 1,
}
_DATA_QUALITY_CONTRACT = {
    "empty_or_whitespace_only": "emit_EmptyTextDataQualityWarning",
    "invented_content": "prohibited",
}


class EmptyTextDataQualityWarning(UserWarning):
    """Signals an observed empty text without inventing replacement content."""


def _config_path(config_path: str | Path | None) -> Path:
    if config_path is None:
        return resolve_paths().project_root / _CONFIG_RELATIVE_PATH
    return Path(config_path).expanduser().resolve()


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"text corruption config field {key!r} must be a mapping")
    return value


def _validate_protocol(payload: object, *, source: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"text corruption config must contain a mapping: {source}")
    if payload.get("schema") != {"name": "text_corruptions", "version": 1}:
        raise ValueError("unsupported text corruption config schema")
    if payload.get("protocol_id") != "text_corruptions_v1":
        raise ValueError("unsupported text corruption protocol_id")
    if payload.get("protocol_version") != "1.0.0":
        raise ValueError("unsupported text corruption protocol_version")
    if payload.get("stage") != "raw_text_before_distilbert_tokenization":
        raise ValueError("text corruption stage must remain before tokenization")
    if payload.get("severity_order") != list(_SEVERITY_ORDER):
        raise ValueError("text corruption severity order must be mild/medium/severe")

    input_contract = _require_mapping(payload, "input_contract")
    if input_contract != {
        "type": "python_str",
        "tokenizer_execution": False,
        "input_mutation": False,
    }:
        raise ValueError("text corruption input contract changed")
    if _require_mapping(payload, "token_contract") != _TOKEN_CONTRACT:
        raise ValueError("text corruption token contract changed")
    if _require_mapping(payload, "data_quality_contract") != _DATA_QUALITY_CONTRACT:
        raise ValueError("text corruption data-quality contract changed")

    seed_contract = _require_mapping(payload, "seed_contract")
    if seed_contract.get("owner") != "PACKET_031" or seed_contract.get(
        "components"
    ) != ["sample_id", "corruption_family", "severity", "global_seed"]:
        raise ValueError("text corruption seed contract changed")

    corruptions = _require_mapping(payload, "corruptions")
    if set(corruptions) != set(_CORRUPTIONS):
        raise ValueError("text corruption families differ from the frozen protocol")
    clean = _require_mapping(corruptions, "clean")
    if clean != {"severity": "clean", "operation": "exact_string_return"}:
        raise ValueError("clean text corruption contract changed")

    deletion = _require_mapping(corruptions, "token_deletion")
    truncation = _require_mapping(corruptions, "truncation")
    if deletion.get("parameter") != "deletion_probability":
        raise ValueError("token-deletion parameter changed")
    if deletion.get("rng") != "numpy.PCG64":
        raise ValueError("token-deletion rng must remain numpy.PCG64")
    if deletion.get("operation") != "independent_uniform_draw_per_token":
        raise ValueError("token-deletion operation changed")
    if deletion.get("retain_rule") != (
        "draw_greater_than_or_equal_to_deletion_probability"
    ):
        raise ValueError("token-deletion retention rule changed")
    if deletion.get("all_deleted_fallback") != "retain_first_maximum_draw_token":
        raise ValueError("token-deletion non-empty fallback changed")
    if deletion.get("training_exposure") != "seen_in_robust_mixed_quality":
        raise ValueError("token-deletion training exposure changed")
    if truncation.get("parameter") != "retained_fraction":
        raise ValueError("truncation parameter changed")
    if truncation.get("operation") != "prefix":
        raise ValueError("truncation operation changed")
    if truncation.get("rounding") != "floor":
        raise ValueError("truncation rounding changed")
    if truncation.get("retained_count") != "max_one_for_nonempty":
        raise ValueError("truncation non-empty retention rule changed")
    if truncation.get("training_exposure") != "unseen_evaluation_family":
        raise ValueError("truncation training exposure changed")

    deletion_values = _require_mapping(deletion, "values")
    truncation_values = _require_mapping(truncation, "values")
    if deletion_values != {"mild": 0.15, "medium": 0.30, "severe": 0.50}:
        raise ValueError("token-deletion severities differ from the frozen protocol")
    if truncation_values != {"mild": 0.75, "medium": 0.50, "severe": 0.25}:
        raise ValueError("truncation severities differ from the frozen protocol")
    return payload


def _read_validated_config(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"text corruption config is missing: {path}") from error
    return _validate_protocol(payload, source=path)


@lru_cache(maxsize=1)
def _load_default_config(path_string: str) -> dict[str, Any]:
    return _read_validated_config(Path(path_string))


def load_text_corruption_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a defensive copy of the validated frozen corruption protocol."""

    path = _config_path(config_path)
    if config_path is None:
        payload = _load_default_config(str(path))
    else:
        # Explicit paths are audit/test inputs and are revalidated on every load.
        payload = _read_validated_config(path)
    return deepcopy(payload)


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be a non-negative integer <= {_MAX_SEED}")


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


def _delete_tokens(tokens: list[str], probability: float, seed: int) -> list[str]:
    if not tokens:
        return []
    generator = np.random.Generator(np.random.PCG64(seed))
    draws = generator.random(len(tokens))
    kept = [token for token, draw in zip(tokens, draws) if draw >= probability]
    if kept:
        return kept
    return [tokens[int(np.argmax(draws))]]


def _truncate_tokens(tokens: list[str], fraction: float) -> list[str]:
    if not tokens:
        return []
    retained_count = max(1, int(len(tokens) * fraction))
    return tokens[:retained_count]


def corrupt_text(
    text: str,
    corruption: str,
    severity: str | float,
    seed: int,
) -> str:
    """Apply one frozen corruption before DistilBERT tokenization.

    ``seed`` is the final per-sample seed supplied by the later corruption
    manifest. Packet 031 derives it from stable sample identity, corruption
    family, severity, and the global corruption seed.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _validate_seed(seed)
    if not isinstance(corruption, str) or corruption not in _CORRUPTIONS:
        allowed = ", ".join(_CORRUPTIONS)
        raise ValueError(f"unknown text corruption; expected one of: {allowed}")
    config = _load_default_config(str(_config_path(None)))
    value = _severity_value(config, corruption, severity)

    tokens = text.split()
    if not tokens:
        warnings.warn(
            "empty or whitespace-only text observed as a data-quality issue; "
            "no replacement content was invented",
            EmptyTextDataQualityWarning,
            stacklevel=2,
        )

    if corruption == "clean":
        return text

    if corruption == "token_deletion":
        result = _delete_tokens(tokens, value, seed)
    else:
        result = _truncate_tokens(tokens, value)
    return " ".join(result)


__all__ = [
    "EmptyTextDataQualityWarning",
    "corrupt_text",
    "load_text_corruption_config",
]
