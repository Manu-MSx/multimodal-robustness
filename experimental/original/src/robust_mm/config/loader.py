"""Load experiment configuration from YAML."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    DATASET_SCIENTIFIC_HASH_FIELDS,
    CheckpointPolicy,
    ExperimentConfig,
)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses ambiguous duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as error:
            raise ValueError(
                f"YAML mapping key must be hashable at line {key_node.start_mark.line + 1}"
            ) from error
        if duplicate:
            line = key_node.start_mark.line + 1
            raise ValueError(f"Duplicate YAML key {key!r} at line {line}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


_CONFIG_KEYS = frozenset(
    {
        "dataset",
        "split_manifest",
        "model_name",
        "projection_dim",
        "seed",
        "optimizer",
        "scheduler",
        "epochs",
        "batch_size",
        "learning_rate",
        "training_regime",
        "alignment_intervention",
        "alignment_lambda",
        "corruption_manifest",
        "checkpoint_policy",
        "fitting_role",
        "role_manifest",
        "role_manifest_sha256",
    }
    | set(DATASET_SCIENTIFIC_HASH_FIELDS)
)
_REQUIRED_CONFIG_KEYS = frozenset(
    {
        "dataset",
        "split_manifest",
        "model_name",
        "seed",
        "optimizer",
        "scheduler",
        "epochs",
        "batch_size",
        "learning_rate",
        "training_regime",
        "corruption_manifest",
        "checkpoint_policy",
    }
)
_CHECKPOINT_POLICY_KEYS = frozenset(
    {"last_every_epochs", "save_best", "periodic_every_epochs"}
)


def _merge_mappings(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in changes.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_mappings(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _validate_keys(
    data: dict[str, Any], allowed: frozenset[str], *, context: str
) -> None:
    non_string_keys = [key for key in data if not isinstance(key, str)]
    if non_string_keys:
        raise ValueError(f"{context} keys must be strings: {non_string_keys!r}")
    unknown = sorted(set(data) - allowed)
    if unknown:
        label = "configuration" if context == "Top-level configuration" else context
        raise ValueError(f"Unknown {label} key(s): {', '.join(unknown)}")


def _checkpoint_policy(data: object) -> CheckpointPolicy:
    if not isinstance(data, dict):
        raise ValueError("checkpoint_policy must be a mapping")
    _validate_keys(data, _CHECKPOINT_POLICY_KEYS, context="checkpoint_policy")
    missing = sorted(_CHECKPOINT_POLICY_KEYS - set(data))
    if missing:
        raise ValueError(f"Missing checkpoint_policy key(s): {', '.join(missing)}")
    return CheckpointPolicy(**data)


def load_experiment_config(
    path: Path, overrides: dict | None = None
) -> ExperimentConfig:
    """Load, override and validate an experiment configuration from YAML."""

    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(data, dict):
        raise ValueError("Experiment YAML must contain a top-level mapping")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("overrides must be a mapping or None")
        data = _merge_mappings(data, overrides)

    _validate_keys(data, _CONFIG_KEYS, context="Top-level configuration")
    missing = sorted(_REQUIRED_CONFIG_KEYS - set(data))
    if missing:
        raise ValueError(f"Missing required configuration key(s): {', '.join(missing)}")

    data = deepcopy(data)
    data["checkpoint_policy"] = _checkpoint_policy(data["checkpoint_policy"])
    return ExperimentConfig(**data)


def config_fingerprint(config: ExperimentConfig) -> str:
    """Return a deterministic SHA-256 identity for a validated config."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    payload = asdict(config)
    for field_name in DATASET_SCIENTIFIC_HASH_FIELDS:
        if payload[field_name] is None:
            del payload[field_name]
    for field_name in ("fitting_role", "role_manifest", "role_manifest_sha256"):
        if payload[field_name] is None:
            del payload[field_name]
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()
