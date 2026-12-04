"""Typed experiment configuration values."""

from dataclasses import dataclass
from math import isfinite
from pathlib import PurePosixPath, PureWindowsPath
import re


_TRAINING_REGIMES = frozenset({"clean", "modality_dropout", "robust_mixed_quality"})
_ALIGNMENT_LAMBDAS = frozenset({0.0, 0.01, 0.1, 0.3, 1.0})
_DATASETS = frozenset({"fashion", "mmimdb", "n24news"})
_FITTING_ROLES = frozenset({"head_fit", "temperature_fit", "gate_fit"})
DATASET_SCIENTIFIC_HASH_FIELDS = (
    "raw_manifest_sha256",
    "population_artifact_sha256",
    "population_identity_sha256",
    "project_split_artifact_sha256",
    "project_split_identity_sha256",
    "label_map_artifact_sha256",
    "label_map_identity_sha256",
    "processed_logical_sha256",
    "processed_protocol_sha256",
)
_LOWERCASE_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_non_empty_string(field_name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_integer(field_name: str, value: object, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}")


def _require_portable_manifest(field_name: str, value: object) -> None:
    _require_non_empty_string(field_name, value)
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        "\\" in value
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or ".." in posix_path.parts
    ):
        raise ValueError(
            f"{field_name} must be a project-relative POSIX-style path"
        )


def _as_finite_float(field_name: str, value: object) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    return float(value)


def _require_lowercase_sha256(field_name: str, value: object) -> None:
    if not isinstance(value, str) or _LOWERCASE_SHA256.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must be a lowercase 64-character SHA-256 digest"
        )


@dataclass(frozen=True, slots=True)
class CheckpointPolicy:
    """Persistent checkpoint cadence for an experiment."""

    last_every_epochs: int
    save_best: bool
    periodic_every_epochs: int

    def __post_init__(self) -> None:
        _require_integer("last_every_epochs", self.last_every_epochs, minimum=1)
        if self.last_every_epochs != 1:
            raise ValueError("last_every_epochs must remain fixed at 1")
        if type(self.save_best) is not bool or not self.save_best:
            raise ValueError("save_best must remain enabled")
        _require_integer(
            "periodic_every_epochs", self.periodic_every_epochs, minimum=1
        )
        if self.periodic_every_epochs != 5:
            raise ValueError("periodic_every_epochs must remain fixed at 5")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Complete settings required to reproduce one experiment run."""

    dataset: str
    split_manifest: str
    model_name: str
    seed: int
    optimizer: str
    scheduler: str
    epochs: int
    batch_size: int
    learning_rate: float
    training_regime: str
    corruption_manifest: str | None
    checkpoint_policy: CheckpointPolicy
    projection_dim: int = 256
    alignment_intervention: bool = False
    alignment_lambda: float | None = None
    raw_manifest_sha256: str | None = None
    population_artifact_sha256: str | None = None
    population_identity_sha256: str | None = None
    project_split_artifact_sha256: str | None = None
    project_split_identity_sha256: str | None = None
    label_map_artifact_sha256: str | None = None
    label_map_identity_sha256: str | None = None
    processed_logical_sha256: str | None = None
    processed_protocol_sha256: str | None = None
    fitting_role: str | None = None
    role_manifest: str | None = None
    role_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "dataset",
            "split_manifest",
            "model_name",
            "optimizer",
            "scheduler",
        ):
            _require_non_empty_string(field_name, getattr(self, field_name))
        if self.dataset not in _DATASETS:
            allowed = ", ".join(sorted(_DATASETS))
            raise ValueError(f"dataset must be one of: {allowed}")
        scientific_hashes = {
            field_name: getattr(self, field_name)
            for field_name in DATASET_SCIENTIFIC_HASH_FIELDS
        }
        supplied_hashes = {
            field_name: value
            for field_name, value in scientific_hashes.items()
            if value is not None
        }
        if self.dataset == "n24news":
            missing = [
                field_name
                for field_name, value in scientific_hashes.items()
                if value is None
            ]
            if missing:
                raise ValueError(
                    "N24News scientific component SHA-256 values are required: "
                    + ", ".join(missing)
                )
            for field_name, value in scientific_hashes.items():
                _require_lowercase_sha256(field_name, value)
        elif supplied_hashes:
            raise ValueError(
                "Dataset-3 scientific component hashes are only valid for n24news: "
                + ", ".join(sorted(supplied_hashes))
            )
        _require_portable_manifest("split_manifest", self.split_manifest)
        if self.corruption_manifest is not None:
            _require_portable_manifest(
                "corruption_manifest", self.corruption_manifest
            )
        role_fields = (
            self.fitting_role,
            self.role_manifest,
            self.role_manifest_sha256,
        )
        if any(value is not None for value in role_fields):
            if any(value is None for value in role_fields):
                raise ValueError(
                    "fitting_role, role_manifest and role_manifest_sha256 must "
                    "be supplied together"
                )
            if self.fitting_role not in _FITTING_ROLES:
                allowed = ", ".join(sorted(_FITTING_ROLES))
                raise ValueError(f"fitting_role must be one of: {allowed}")
            _require_portable_manifest("role_manifest", self.role_manifest)
            _require_lowercase_sha256(
                "role_manifest_sha256", self.role_manifest_sha256
            )
        if not isinstance(self.checkpoint_policy, CheckpointPolicy):
            raise ValueError("checkpoint_policy must be a CheckpointPolicy")

        _require_integer("projection_dim", self.projection_dim, minimum=1)
        _require_integer("seed", self.seed, minimum=0)
        _require_integer("epochs", self.epochs, minimum=1)
        _require_integer("batch_size", self.batch_size, minimum=1)

        learning_rate = _as_finite_float("learning_rate", self.learning_rate)
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")
        object.__setattr__(self, "learning_rate", learning_rate)

        if self.training_regime not in _TRAINING_REGIMES:
            allowed = ", ".join(sorted(_TRAINING_REGIMES))
            raise ValueError(f"training_regime must be one of: {allowed}")
        if (
            self.training_regime == "robust_mixed_quality"
            and self.corruption_manifest is None
        ):
            raise ValueError(
                "corruption_manifest is required for robust_mixed_quality training"
            )
        if type(self.alignment_intervention) is not bool:
            raise ValueError("alignment_intervention must be a boolean")

        if self.alignment_lambda is None:
            if self.alignment_intervention:
                raise ValueError(
                    "alignment_lambda is required for an alignment intervention"
                )
            object.__setattr__(self, "alignment_lambda", 0.0)
            return

        alignment_lambda = _as_finite_float(
            "alignment_lambda", self.alignment_lambda
        )
        alignment_lambda = 0.0 if alignment_lambda == 0.0 else alignment_lambda
        object.__setattr__(self, "alignment_lambda", alignment_lambda)
        if self.alignment_intervention:
            if alignment_lambda not in _ALIGNMENT_LAMBDAS:
                allowed = ", ".join(str(value) for value in sorted(_ALIGNMENT_LAMBDAS))
                raise ValueError(f"alignment_lambda must be one of: {allowed}")
        elif alignment_lambda != 0.0:
            raise ValueError(
                "alignment_intervention must be enabled for a nonzero alignment_lambda"
            )
