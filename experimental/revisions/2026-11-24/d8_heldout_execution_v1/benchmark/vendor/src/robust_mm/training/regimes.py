"""Deterministic training-only samplers for the three frozen regimes.

Packet 047 owns sampling instructions only.  This module never loads a dataset,
infers a split or fitting role, mutates an input, applies a corruption, trains a
model, calibrates a head, or evaluates a checkpoint.  The caller supplies the
authorized role membership and applies the returned instruction through the
already-frozen Packet 027--029 corruption and availability interfaces.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, TypeAlias

import yaml

from robust_mm.config.paths import resolve_paths
from robust_mm.data.image_corruptions import load_image_corruption_config
from robust_mm.data.text_corruptions import load_text_corruption_config


TrainingRegime: TypeAlias = Literal[
    "clean", "modality_dropout", "robust_mixed_quality"
]

TRAINING_REGIME_PROTOCOL = "training-regime-sampling-v1"
_CONFIG_RELATIVE_PATH = Path("configs") / "experiments" / "training_regimes.yaml"
_DATASETS = ("fashion", "mmimdb", "n24news")
_REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
_SEVERITIES = ("mild", "medium", "severe")
_MAX_INTEGER = (1 << 63) - 1
_APPLICATION_STAGES = {
    "image": "decoded_raw_rgb_before_resnet_preprocessing",
    "text": "raw_text_before_distilbert_tokenization",
    "missingness": "representation_mask_before_learned_fusion",
}


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _config_path(config_path: str | Path | None) -> Path:
    if config_path is None:
        return resolve_paths().project_root / _CONFIG_RELATIVE_PATH
    return Path(config_path).expanduser().resolve()


def _require_mapping(parent: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"training-regime config field {key!r} must be a mapping")
    return value


def _validate_probability_map(
    value: object, expected: Mapping[str, float], *, name: str
) -> None:
    if not isinstance(value, dict) or value != dict(expected):
        raise ValueError(f"{name} differs from the frozen training-regime protocol")
    if abs(sum(float(item) for item in value.values()) - 1.0) > 1e-12:
        raise ValueError(f"{name} probabilities must sum to one")


def _validate_protocol(payload: object, *, source: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"training-regime config must contain a mapping: {source}")
    if payload.get("schema") != {"name": "training_regimes", "version": 1}:
        raise ValueError("unsupported training-regime config schema")
    if payload.get("protocol_id") != TRAINING_REGIME_PROTOCOL:
        raise ValueError("unsupported training-regime protocol_id")
    if payload.get("protocol_version") != "1.0.0":
        raise ValueError("unsupported training-regime protocol_version")
    if payload.get("owner") != "PACKET_047" or payload.get("scope") != "training_only":
        raise ValueError("training-regime ownership or scope changed")
    if payload.get("datasets") != list(_DATASETS):
        raise ValueError("training-regime datasets changed")

    determinism = _require_mapping(payload, "determinism")
    expected_components = [
        "protocol_identity_sha256",
        "dataset_id",
        "regime",
        "run_seed",
        "sample_id",
        "epoch",
        "decision_domain",
    ]
    if determinism != {
        "digest": "SHA-256",
        "canonical_serialization": "sorted_compact_ascii_json",
        "components": expected_components,
        "invariant_to": ["batch_size", "worker_count", "sample_order", "hardware"],
    }:
        raise ValueError("training-regime determinism contract changed")

    if _require_mapping(payload, "authorization") != {
        "caller_supplies_role_membership": True,
        "outer_split": "train",
        "validation_and_test_rejected": True,
    }:
        raise ValueError("training-regime authorization contract changed")
    if _require_mapping(payload, "application_stages") != _APPLICATION_STAGES:
        raise ValueError("training-regime application stages changed")
    if _require_mapping(payload, "source_protocols") != {
        "gaussian_noise": "image_corruptions_v1",
        "token_deletion": "text_corruptions_v1",
        "missingness": "packet029_representation_availability_contract",
    }:
        raise ValueError("training-regime source protocols changed")

    regimes = _require_mapping(payload, "regimes")
    if set(regimes) != set(_REGIMES):
        raise ValueError("training-regime roster changed")
    clean = _require_mapping(regimes, "clean")
    _validate_probability_map(clean.get("components"), {"clean": 1.0}, name="clean")
    if clean.get("availability") != [True, True]:
        raise ValueError("clean availability changed")

    dropout = _require_mapping(regimes, "modality_dropout")
    dropout_probabilities = {
        "both_present": 0.70,
        "image_only": 0.15,
        "text_only": 0.15,
    }
    _validate_probability_map(
        dropout.get("components"), dropout_probabilities, name="modality dropout"
    )
    if dropout.get("both_missing") != "prohibited":
        raise ValueError("both-missing modality-dropout state must remain prohibited")

    mixed = _require_mapping(regimes, "robust_mixed_quality")
    _validate_probability_map(
        mixed.get("outer_components"),
        {
            "clean": 0.25,
            "modality_dropout": 0.25,
            "gaussian_noise": 0.25,
            "token_deletion": 0.25,
        },
        name="robust-mixed outer components",
    )
    _validate_probability_map(
        mixed.get("modality_dropout_inner"),
        dropout_probabilities,
        name="robust-mixed modality-dropout inner components",
    )
    if mixed.get("severity_names") != list(_SEVERITIES):
        raise ValueError("robust-mixed severity names changed")
    if mixed.get("severity_sampling") != "uniform":
        raise ValueError("robust-mixed severity sampling must remain uniform")
    if mixed.get("mutual_exclusivity") != "exactly_one_outer_component_per_sample_epoch":
        raise ValueError("robust-mixed mutual-exclusivity contract changed")
    if mixed.get("gaussian_noise_values") != {
        "mild": 0.05,
        "medium": 0.10,
        "severe": 0.20,
    }:
        raise ValueError("robust-mixed Gaussian-noise severities changed")
    if mixed.get("token_deletion_values") != {
        "mild": 0.15,
        "medium": 0.30,
        "severe": 0.50,
    }:
        raise ValueError("robust-mixed token-deletion severities changed")
    if payload.get("sampling_interpretation") != "probabilities_not_fixed_epoch_quotas":
        raise ValueError("training-regime probability interpretation changed")

    image = load_image_corruption_config()
    text = load_text_corruption_config()
    if image["corruptions"]["gaussian_noise"]["values"] != mixed[
        "gaussian_noise_values"
    ]:
        raise ValueError("Packet 047 Gaussian-noise values differ from Packet 027")
    if text["corruptions"]["token_deletion"]["values"] != mixed[
        "token_deletion_values"
    ]:
        raise ValueError("Packet 047 token-deletion values differ from Packet 028")
    return payload


@lru_cache(maxsize=None)
def _load_validated_config(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"training-regime config is missing: {path}") from error
    return _validate_protocol(payload, source=path)


def load_training_regime_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a defensive copy of the strictly validated Packet 047 protocol."""

    return deepcopy(_load_validated_config(str(_config_path(config_path))))


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_nonnegative_integer(name: str, value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_INTEGER:
        raise ValueError(
            f"{name} must be a non-negative non-boolean integer <= {_MAX_INTEGER}"
        )
    return value


def _availability(state: str) -> tuple[bool, bool]:
    if state == "both_present":
        return True, True
    if state == "image_only":
        return True, False
    if state == "text_only":
        return False, True
    raise ValueError(f"unknown availability state: {state}")


@dataclass(frozen=True, slots=True)
class TrainingRegimeDecision:
    """One immutable training instruction for one sample and epoch."""

    dataset_id: str
    sample_id: str
    epoch: int
    run_seed: int
    role: str
    regime: str
    outer_component: str
    availability_state: str
    availability: tuple[bool, bool]
    image_corruption: str
    image_severity: str
    image_severity_value: float | None
    text_corruption: str
    text_severity: str
    text_severity_value: float | None
    protocol_identity_sha256: str
    provenance_tag: str
    decision_identity_sha256: str

    @property
    def application_stage(self) -> dict[str, str]:
        return dict(_APPLICATION_STAGES)

    def to_record(self) -> dict[str, object]:
        return {
            "protocol": TRAINING_REGIME_PROTOCOL,
            "protocol_identity_sha256": self.protocol_identity_sha256,
            "decision_identity_sha256": self.decision_identity_sha256,
            "dataset_id": self.dataset_id,
            "sample_id": self.sample_id,
            "epoch": self.epoch,
            "run_seed": self.run_seed,
            "base_split": "train",
            "role": self.role,
            "regime": self.regime,
            "outer_component": self.outer_component,
            "availability_state": self.availability_state,
            "availability": {
                "image": self.availability[0],
                "text": self.availability[1],
            },
            "image_corruption": {
                "family": self.image_corruption,
                "severity": self.image_severity,
                "value": self.image_severity_value,
                "application_stage": _APPLICATION_STAGES["image"],
            },
            "text_corruption": {
                "family": self.text_corruption,
                "severity": self.text_severity,
                "value": self.text_severity_value,
                "application_stage": _APPLICATION_STAGES["text"],
            },
            "missingness_application_stage": _APPLICATION_STAGES["missingness"],
            "provenance_tag": self.provenance_tag,
        }


class TrainingRegimeSampler:
    """Deterministically sample one of the three frozen training regimes.

    Membership is deliberately supplied by the caller.  The sampler rejects
    any sample outside that set, any fitting-role mismatch, and any outer
    validation/test request instead of inferring or changing those identities.
    """

    def __init__(
        self,
        *,
        dataset_id: str,
        regime: TrainingRegime | str,
        run_seed: int,
        authorized_sample_ids: Iterable[str],
        authorized_role: str,
        config_path: str | Path | None = None,
    ) -> None:
        if dataset_id not in _DATASETS:
            raise ValueError("dataset_id must be fashion, mmimdb, or n24news")
        if regime not in _REGIMES:
            raise ValueError(f"regime must be one of: {', '.join(_REGIMES)}")
        _require_nonnegative_integer("run_seed", run_seed)
        role = _require_text("authorized_role", authorized_role)
        values = tuple(authorized_sample_ids)
        if not values:
            raise ValueError("authorized_sample_ids must not be empty")
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("authorized_sample_ids must contain non-empty strings")
        if len(values) != len(set(values)):
            raise ValueError("authorized_sample_ids must be unique")

        self.dataset_id = dataset_id
        self.regime = str(regime)
        self.run_seed = run_seed
        self.authorized_role = role
        self._authorized_sample_ids = frozenset(values)
        self._config = load_training_regime_config(config_path)
        self.protocol_identity_sha256 = _canonical_sha256(self._config)

    def _uniform(self, *, sample_id: str, epoch: int, domain: str) -> float:
        payload = {
            "protocol": TRAINING_REGIME_PROTOCOL,
            "protocol_identity_sha256": self.protocol_identity_sha256,
            "dataset_id": self.dataset_id,
            "regime": self.regime,
            "run_seed": self.run_seed,
            "sample_id": sample_id,
            "epoch": epoch,
            "decision_domain": domain,
        }
        integer = int.from_bytes(
            hashlib.sha256(_canonical_json_bytes(payload)).digest()[:8],
            byteorder="big",
            signed=False,
        )
        return integer / float(1 << 64)

    def _dropout_state(self, *, sample_id: str, epoch: int, domain: str) -> str:
        value = self._uniform(sample_id=sample_id, epoch=epoch, domain=domain)
        if value < 0.70:
            return "both_present"
        if value < 0.85:
            return "image_only"
        return "text_only"

    def _severity(self, *, sample_id: str, epoch: int, domain: str) -> str:
        value = self._uniform(sample_id=sample_id, epoch=epoch, domain=domain)
        return _SEVERITIES[min(int(value * len(_SEVERITIES)), 2)]

    def sample(
        self,
        sample_id: str,
        *,
        epoch: int,
        base_split: str,
        role: str,
    ) -> TrainingRegimeDecision:
        sample = _require_text("sample_id", sample_id)
        _require_nonnegative_integer("epoch", epoch)
        if base_split != "train":
            raise ValueError("training-regime sampling is restricted to the outer training split")
        if role != self.authorized_role:
            raise ValueError("requested role differs from the authorized training role")
        if sample not in self._authorized_sample_ids:
            raise ValueError("sample is not present in the caller-supplied authorized role membership")

        outer = "clean"
        availability_state = "both_present"
        image_corruption = "clean"
        image_severity = "clean"
        image_value: float | None = None
        text_corruption = "clean"
        text_severity = "clean"
        text_value: float | None = None

        if self.regime == "modality_dropout":
            outer = "modality_dropout"
            availability_state = self._dropout_state(
                sample_id=sample, epoch=epoch, domain="modality_dropout"
            )
        elif self.regime == "robust_mixed_quality":
            draw = self._uniform(sample_id=sample, epoch=epoch, domain="outer_component")
            if draw < 0.25:
                outer = "clean"
            elif draw < 0.50:
                outer = "modality_dropout"
                availability_state = self._dropout_state(
                    sample_id=sample,
                    epoch=epoch,
                    domain="robust_mixed_modality_dropout_inner",
                )
            elif draw < 0.75:
                outer = "gaussian_noise"
                image_corruption = "gaussian_noise"
                image_severity = self._severity(
                    sample_id=sample, epoch=epoch, domain="gaussian_noise_severity"
                )
                image_value = float(
                    self._config["regimes"]["robust_mixed_quality"][
                        "gaussian_noise_values"
                    ][image_severity]
                )
            else:
                outer = "token_deletion"
                text_corruption = "token_deletion"
                text_severity = self._severity(
                    sample_id=sample, epoch=epoch, domain="token_deletion_severity"
                )
                text_value = float(
                    self._config["regimes"]["robust_mixed_quality"][
                        "token_deletion_values"
                    ][text_severity]
                )

        availability = _availability(availability_state)
        provenance_tag = "/".join(
            (
                TRAINING_REGIME_PROTOCOL,
                self.regime,
                outer,
                availability_state,
                f"image-{image_corruption}-{image_severity}",
                f"text-{text_corruption}-{text_severity}",
            )
        )
        identity_payload = {
            "protocol_identity_sha256": self.protocol_identity_sha256,
            "dataset_id": self.dataset_id,
            "sample_id": sample,
            "epoch": epoch,
            "run_seed": self.run_seed,
            "role": role,
            "regime": self.regime,
            "outer_component": outer,
            "availability_state": availability_state,
            "image_corruption": image_corruption,
            "image_severity": image_severity,
            "image_severity_value": image_value,
            "text_corruption": text_corruption,
            "text_severity": text_severity,
            "text_severity_value": text_value,
            "provenance_tag": provenance_tag,
        }
        return TrainingRegimeDecision(
            dataset_id=self.dataset_id,
            sample_id=sample,
            epoch=epoch,
            run_seed=self.run_seed,
            role=role,
            regime=self.regime,
            outer_component=outer,
            availability_state=availability_state,
            availability=availability,
            image_corruption=image_corruption,
            image_severity=image_severity,
            image_severity_value=image_value,
            text_corruption=text_corruption,
            text_severity=text_severity,
            text_severity_value=text_value,
            protocol_identity_sha256=self.protocol_identity_sha256,
            provenance_tag=provenance_tag,
            decision_identity_sha256=_canonical_sha256(identity_payload),
        )


__all__ = [
    "TRAINING_REGIME_PROTOCOL",
    "TrainingRegimeDecision",
    "TrainingRegimeSampler",
    "load_training_regime_config",
]
