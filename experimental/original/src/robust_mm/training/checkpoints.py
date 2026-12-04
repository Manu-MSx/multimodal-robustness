"""Fault-tolerant, compatibility-checked PyTorch training checkpoints.

``completed_epoch`` is deliberately one-based: the first completed epoch is
1, normal resume continues at ``completed_epoch + 1``, and permanent
checkpoints are written at epochs 5, 10, 15, ... only.

CUDA RNG compatibility is a restore-time topology concern, not scientific
run identity.  Physical GPU model, hostname, CUDA device index, and other
environment-specific values are therefore never compared by this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import re
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from robust_mm.config.loader import config_fingerprint
from robust_mm.config.schema import ExperimentConfig
from robust_mm.training.run_registry import RunContext


_FORMAT_NAME = "robust_mm.training_checkpoint"
_FORMAT_VERSION = 1
_MISSING = object()
_RUNTIME_ONLY_METADATA_KEYS = frozenset(
    {
        "cache_dir",
        "colab_session_path",
        "cuda_device",
        "cuda_device_count",
        "cuda_device_index",
        "device",
        "device_index",
        "gpu_model",
        "gpu_name",
        "host",
        "hostname",
        "machine",
        "output_dir",
        "output_directory",
        "temp_dir",
        "temporary_cache_location",
        "temporary_directory",
        "timestamp",
    }
)
_CONFIGURED_IMPLEMENTATION_ALIASES = {
    ("scheduler", "cosine"): frozenset(
        {"cosineannealinglr", "cosineannealingwarmrestarts"}
    ),
}


class CheckpointCompatibilityError(ValueError):
    """Raised before restore when checkpoint scientific identity differs."""


def _canonical_json_mapping(
    value: Mapping[str, Any], *, field_name: str, allow_empty: bool = True
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    if not allow_empty and not value:
        raise ValueError(f"{field_name} must not be empty")
    if any(not isinstance(key, str) or not key for key in value):
        raise ValueError(f"{field_name} keys must be non-empty strings")
    try:
        encoded = json.dumps(
            dict(value),
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must contain JSON-compatible values") from error
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):  # Defensive: ``value`` was already a Mapping.
        raise ValueError(f"{field_name} must be a mapping")
    return decoded


def _require_non_empty_string(field_name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _assert_scientific_architecture_metadata(
    value: object, *, field_path: str = "architecture_metadata"
) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized_key = str(key).strip().lower().replace("-", "_").replace(
                " ", "_"
            )
            child_path = f"{field_path}.{key}"
            if normalized_key in _RUNTIME_ONLY_METADATA_KEYS:
                raise ValueError(
                    "runtime-only metadata cannot define scientific checkpoint "
                    f"identity: {child_path}"
                )
            _assert_scientific_architecture_metadata(child, field_path=child_path)
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_scientific_architecture_metadata(
                child, field_path=f"{field_path}[{index}]"
            )
        return
    if isinstance(value, str):
        posix_path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
            raise ValueError(
                "runtime-only absolute filesystem paths cannot define scientific "
                f"checkpoint identity: {field_path}"
            )


def _validate_architecture_schema(
    architecture: Mapping[str, Any], experiment_config: Mapping[str, Any]
) -> None:
    for field_name in ("model_family", "task"):
        value = architecture.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"architecture_metadata.{field_name} must be a non-empty string"
            )
    class_count = architecture.get("class_count")
    if type(class_count) is not int or class_count < 1:
        raise ValueError(
            "architecture_metadata.class_count must be an integer >= 1"
        )
    projection_dim = architecture.get("projection_dim")
    configured_projection_dim = experiment_config.get("projection_dim")
    if type(projection_dim) is not int or projection_dim < 1:
        raise ValueError(
            "architecture_metadata.projection_dim must be an integer >= 1"
        )
    if projection_dim != configured_projection_dim:
        raise ValueError(
            "architecture_metadata.projection_dim must match experiment_config "
            f"projection_dim {configured_projection_dim}; found {projection_dim}"
        )


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """Stable experiment-defining values used to authorize normal resume."""

    run_id: str
    config_fingerprint: str
    dataset_split_id: str
    corruption_id: str | None
    seed: int
    architecture_metadata: Mapping[str, Any]
    experiment_config: Mapping[str, Any]

    def __post_init__(self) -> None:
        for field_name in ("run_id", "config_fingerprint", "dataset_split_id"):
            _require_non_empty_string(field_name, getattr(self, field_name))
        if self.corruption_id is not None:
            _require_non_empty_string("corruption_id", self.corruption_id)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        _assert_scientific_architecture_metadata(self.architecture_metadata)
        canonical_architecture = _canonical_json_mapping(
            self.architecture_metadata,
            field_name="architecture_metadata",
            allow_empty=False,
        )
        canonical_config = _canonical_json_mapping(
            self.experiment_config,
            field_name="experiment_config",
            allow_empty=False,
        )
        _validate_architecture_schema(canonical_architecture, canonical_config)
        object.__setattr__(
            self,
            "architecture_metadata",
            canonical_architecture,
        )
        object.__setattr__(
            self,
            "experiment_config",
            canonical_config,
        )

    @classmethod
    def from_run(
        cls,
        run: RunContext,
        config: ExperimentConfig,
        architecture_metadata: Mapping[str, Any],
    ) -> CheckpointIdentity:
        """Build identity from Packet 014 state and Packet 011 configuration."""

        if not isinstance(run, RunContext):
            raise TypeError("run must be a RunContext")
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        fingerprint = config_fingerprint(config)
        if run.config_fingerprint != fingerprint:
            raise ValueError(
                "RunContext config fingerprint does not match the supplied "
                f"ExperimentConfig: expected {run.config_fingerprint}, found "
                f"{fingerprint}"
            )
        return cls(
            run_id=run.run_id,
            config_fingerprint=fingerprint,
            dataset_split_id=run.dataset_manifest_sha256,
            corruption_id=run.corruption_manifest_sha256,
            seed=config.seed,
            architecture_metadata=architecture_metadata,
            experiment_config=asdict(config),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-safe identity copy."""

        return {
            "run_id": self.run_id,
            "config_fingerprint": self.config_fingerprint,
            "dataset_split_id": self.dataset_split_id,
            "corruption_id": self.corruption_id,
            "seed": self.seed,
            "architecture_metadata": _canonical_json_mapping(
                self.architecture_metadata, field_name="architecture_metadata"
            ),
            "experiment_config": _canonical_json_mapping(
                self.experiment_config, field_name="experiment_config"
            ),
        }


@dataclass(frozen=True, slots=True)
class SavedCheckpointPaths:
    """Files committed by one completed-epoch save."""

    last: Path
    best: Path | None
    periodic: Path | None


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """Resume coordinates and selection state recovered from a checkpoint."""

    path: Path
    completed_epoch: int
    next_epoch: int
    best_metric: float
    early_stop_state: Mapping[str, Any]
    identity: CheckpointIdentity


def _display(value: object) -> str:
    return "<missing>" if value is _MISSING else repr(value)


def _identity_differences(
    expected: object,
    found: object,
    *,
    path: str = "",
) -> list[tuple[str, object, object]]:
    if isinstance(expected, Mapping) and isinstance(found, Mapping):
        differences: list[tuple[str, object, object]] = []
        keys = sorted(set(expected) | set(found))
        for key in keys:
            child_path = f"{path}.{key}" if path else str(key)
            differences.extend(
                _identity_differences(
                    expected.get(key, _MISSING),
                    found.get(key, _MISSING),
                    path=child_path,
                )
            )
        return differences
    if expected != found:
        return [(path, expected, found)]
    return []


def assert_checkpoint_compatible(
    checkpoint: Mapping[str, Any], expected_identity: CheckpointIdentity
) -> None:
    """Reject incompatible normal resume with a field-by-field difference."""

    if not isinstance(checkpoint, Mapping):
        raise CheckpointCompatibilityError("Checkpoint payload must be a mapping")
    if not isinstance(expected_identity, CheckpointIdentity):
        raise TypeError("expected_identity must be a CheckpointIdentity")
    header_differences = []
    if checkpoint.get("format_name", _MISSING) != _FORMAT_NAME:
        header_differences.append(
            (
                "format_name",
                _FORMAT_NAME,
                checkpoint.get("format_name", _MISSING),
            )
        )
    if checkpoint.get("format_version", _MISSING) != _FORMAT_VERSION:
        header_differences.append(
            (
                "format_version",
                _FORMAT_VERSION,
                checkpoint.get("format_version", _MISSING),
            )
        )
    found_identity = checkpoint.get("identity", _MISSING)
    if isinstance(found_identity, Mapping):
        identity_differences = _identity_differences(
            expected_identity.to_dict(), found_identity
        )
    else:
        identity_differences = [("identity", expected_identity.to_dict(), found_identity)]
    differences = header_differences + identity_differences
    if differences:
        details = "\n".join(
            f"- {field}: expected {_display(expected)}; found {_display(found)}"
            for field, expected, found in differences
        )
        raise CheckpointCompatibilityError(
            "Checkpoint is incompatible with the requested experiment:\n" + details
        )


def _require_completed_epoch(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("completed_epoch must be an integer >= 1")
    return value


def _require_metric(value: object) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("best_metric must be a finite number")
    return float(value)


def _capture_rng_states() -> dict[str, Any]:
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def _code_revision(run: RunContext) -> str:
    path = run.run_dir / "git_commit.txt"
    try:
        revision = path.read_text(encoding="utf-8").strip()
    except OSError:
        return "UNAVAILABLE"
    return revision or "UNAVAILABLE"


def _normalized_family_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _component_family(component: Any | None) -> str | None:
    if component is None:
        return None
    return _normalized_family_name(type(component).__name__)


def _component_matches_config(
    kind: str, configured_family: str, implementation_family: str | None
) -> bool:
    normalized_config = _normalized_family_name(configured_family)
    allowed = _CONFIGURED_IMPLEMENTATION_ALIASES.get(
        (kind, normalized_config), frozenset({normalized_config})
    )
    return implementation_family in allowed


def _atomic_checkpoint_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_training_checkpoint(
    run: RunContext,
    model: Any,
    optimizer: Any,
    *,
    scheduler: Any | None,
    scaler: Any | None,
    completed_epoch: int,
    best_metric: float,
    early_stop_state: Mapping[str, Any],
    config: ExperimentConfig,
    architecture_metadata: Mapping[str, Any],
    validation_improved: bool,
) -> SavedCheckpointPaths:
    """Atomically save all state after a positive one-based completed epoch."""

    epoch = _require_completed_epoch(completed_epoch)
    metric = _require_metric(best_metric)
    if type(validation_improved) is not bool:
        raise ValueError("validation_improved must be a boolean")
    early_stop = _canonical_json_mapping(
        early_stop_state, field_name="early_stop_state"
    )
    identity = CheckpointIdentity.from_run(run, config, architecture_metadata)
    if optimizer is None or not callable(getattr(optimizer, "state_dict", None)):
        raise TypeError("optimizer must provide state_dict()")
    if not callable(getattr(model, "state_dict", None)):
        raise TypeError("model must provide state_dict()")
    if scheduler is not None and not callable(getattr(scheduler, "state_dict", None)):
        raise TypeError("scheduler must provide state_dict() when supplied")
    if scaler is not None and not callable(getattr(scaler, "state_dict", None)):
        raise TypeError("scaler must provide state_dict() when supplied")
    optimizer_family = _component_family(optimizer)
    scheduler_family = _component_family(scheduler)
    if not _component_matches_config("optimizer", config.optimizer, optimizer_family):
        raise ValueError(
            "optimizer family does not match ExperimentConfig: expected "
            f"{config.optimizer!r}, found {type(optimizer).__name__!r}"
        )
    if not _component_matches_config("scheduler", config.scheduler, scheduler_family):
        raise ValueError(
            "scheduler family does not match ExperimentConfig: expected "
            f"{config.scheduler!r}, found "
            f"{None if scheduler is None else type(scheduler).__name__!r}"
        )

    payload = {
        "format_name": _FORMAT_NAME,
        "format_version": _FORMAT_VERSION,
        "completed_epoch": epoch,
        "best_metric": metric,
        "early_stop_state": early_stop,
        "identity": identity.to_dict(),
        "code_revision": _code_revision(run),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "component_families": {
            "optimizer": optimizer_family,
            "scheduler": scheduler_family,
            "scaler": _component_family(scaler),
        },
        "rng_states": _capture_rng_states(),
    }

    periodic_path = (
        run.periodic_checkpoints_dir / f"epoch_{epoch:03d}.pt"
        if epoch % 5 == 0
        else None
    )
    best_path = run.checkpoints_dir / "best.pt" if validation_improved else None
    last_path = run.checkpoints_dir / "last.pt"

    # Optional durable artifacts commit first; ``last.pt`` is the epoch marker.
    if periodic_path is not None:
        _atomic_checkpoint_write(periodic_path, payload)
    if best_path is not None:
        _atomic_checkpoint_write(best_path, payload)
    _atomic_checkpoint_write(last_path, payload)
    return SavedCheckpointPaths(last=last_path, best=best_path, periodic=periodic_path)


def _checkpoint_identity(checkpoint: Mapping[str, Any]) -> CheckpointIdentity:
    identity = checkpoint.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("Checkpoint identity is missing or malformed")
    try:
        return CheckpointIdentity(
            run_id=identity["run_id"],
            config_fingerprint=identity["config_fingerprint"],
            dataset_split_id=identity["dataset_split_id"],
            corruption_id=identity["corruption_id"],
            seed=identity["seed"],
            architecture_metadata=identity["architecture_metadata"],
            experiment_config=identity["experiment_config"],
        )
    except KeyError as error:
        raise ValueError(
            f"Checkpoint identity is missing required field: {error.args[0]}"
        ) from error


def _validate_checkpoint_state(checkpoint: Mapping[str, Any]) -> None:
    _require_completed_epoch(checkpoint.get("completed_epoch"))
    _require_metric(checkpoint.get("best_metric"))
    if not isinstance(checkpoint.get("early_stop_state"), Mapping):
        raise ValueError("Checkpoint early_stop_state is missing or malformed")
    for field_name in (
        "model_state",
        "optimizer_state",
        "component_families",
        "rng_states",
    ):
        if not isinstance(checkpoint.get(field_name), Mapping):
            raise ValueError(f"Checkpoint {field_name} is missing or malformed")
    rng_states = checkpoint["rng_states"]
    required_rng = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing_rng = sorted(required_rng - set(rng_states))
    if missing_rng:
        raise ValueError(
            "Checkpoint RNG state is incomplete: missing " + ", ".join(missing_rng)
        )


def _validate_component_restore(
    checkpoint: Mapping[str, Any],
    *,
    optimizer: Any,
    scheduler: Any | None,
    scaler: Any | None,
) -> None:
    if optimizer is None or not callable(getattr(optimizer, "load_state_dict", None)):
        raise ValueError("optimizer is required for training resume")
    for name, component in (("scheduler", scheduler), ("scaler", scaler)):
        saved = checkpoint[f"{name}_state"]
        if (saved is None) != (component is None):
            raise ValueError(
                f"Checkpoint {name} presence does not match the requested resume"
            )
        if component is not None and not callable(
            getattr(component, "load_state_dict", None)
        ):
            raise TypeError(f"{name} must provide load_state_dict() when supplied")


def _assert_component_families_compatible(
    checkpoint: Mapping[str, Any],
    *,
    optimizer: Any | None,
    scheduler: Any | None,
    scaler: Any | None,
    resume_training: bool,
) -> None:
    saved = checkpoint["component_families"]
    if not resume_training:
        return
    expected = {
        "optimizer": _component_family(optimizer),
        "scheduler": _component_family(scheduler),
        "scaler": _component_family(scaler),
    }
    found = {key: saved.get(key, _MISSING) for key in expected}
    differences = _identity_differences(
        expected, found, path="component_families"
    )
    if differences:
        details = "\n".join(
            f"- {field}: expected {_display(wanted)}; found {_display(stored)}"
            for field, wanted, stored in differences
        )
        raise CheckpointCompatibilityError(
            "Checkpoint component families are incompatible with the requested "
            "restore:\n" + details
        )


def _validate_cuda_rng_topology(rng_states: Mapping[str, Any]) -> None:
    cuda_states = rng_states["torch_cuda"]
    if not isinstance(cuda_states, (list, tuple)):
        raise ValueError("Checkpoint torch_cuda RNG state must be a sequence")
    for index, state in enumerate(cuda_states):
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8:
            raise ValueError(
                f"Checkpoint CUDA RNG state {index} must be a uint8 tensor"
            )
    if not cuda_states:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA RNG topology cannot be restored: checkpoint contains "
            f"{len(cuda_states)} device state(s), but CUDA is unavailable"
        )
    available_count = torch.cuda.device_count()
    if len(cuda_states) != available_count:
        raise RuntimeError(
            "CUDA RNG topology mismatch: checkpoint contains "
            f"{len(cuda_states)} device state(s), current runtime exposes "
            f"{available_count}. Physical GPU model and device index are not "
            "identity fields; only restorable topology is required."
        )


def _preflight_cuda_rng_restore(rng_states: Mapping[str, Any]) -> None:
    """Prove saved CUDA states are restorable before mutating training state."""

    _validate_cuda_rng_topology(rng_states)
    cuda_states = rng_states["torch_cuda"]
    if not cuda_states:
        return
    current_states = torch.cuda.get_rng_state_all()
    if len(current_states) != len(cuda_states):
        raise RuntimeError(
            "CUDA RNG topology changed during restore preflight: checkpoint "
            f"contains {len(cuda_states)} device state(s), current runtime "
            f"returned {len(current_states)}"
        )
    try:
        torch.cuda.set_rng_state_all(cuda_states)
    except Exception as error:
        try:
            torch.cuda.set_rng_state_all(current_states)
        except Exception as rollback_error:
            raise RuntimeError(
                "CUDA RNG state cannot be restored, and the preflight could not "
                "restore the runtime's previous CUDA RNG state"
            ) from rollback_error
        raise RuntimeError(
            "CUDA RNG state cannot be restored by the current runtime despite "
            "matching device topology"
        ) from error
    try:
        torch.cuda.set_rng_state_all(current_states)
    except Exception as error:
        raise RuntimeError(
            "CUDA RNG restore preflight could not restore the runtime's previous "
            "CUDA RNG state"
        ) from error


def _preflight_host_rng_state(
    *,
    label: str,
    saved_state: Any,
    get_state: Any,
    set_state: Any,
) -> None:
    current_state = get_state()
    try:
        set_state(saved_state)
    except Exception as error:
        try:
            set_state(current_state)
        except Exception as rollback_error:
            raise RuntimeError(
                f"{label} RNG state cannot be restored, and preflight rollback "
                "also failed"
            ) from rollback_error
        raise RuntimeError(
            f"{label} RNG state cannot be restored by the current runtime"
        ) from error
    try:
        set_state(current_state)
    except Exception as error:
        raise RuntimeError(
            f"{label} RNG restore preflight could not restore the runtime's "
            "previous state"
        ) from error


def _preflight_rng_restore(rng_states: Mapping[str, Any]) -> None:
    _preflight_host_rng_state(
        label="Python",
        saved_state=rng_states["python"],
        get_state=random.getstate,
        set_state=random.setstate,
    )
    _preflight_host_rng_state(
        label="NumPy",
        saved_state=rng_states["numpy"],
        get_state=np.random.get_state,
        set_state=np.random.set_state,
    )
    _preflight_host_rng_state(
        label="PyTorch CPU",
        saved_state=rng_states["torch_cpu"],
        get_state=torch.get_rng_state,
        set_state=torch.set_rng_state,
    )
    _preflight_cuda_rng_restore(rng_states)


def _restore_rng_states(rng_states: Mapping[str, Any]) -> None:
    random.setstate(rng_states["python"])
    np.random.set_state(rng_states["numpy"])
    torch.set_rng_state(rng_states["torch_cpu"])
    if rng_states["torch_cuda"]:
        torch.cuda.set_rng_state_all(rng_states["torch_cuda"])


def load_training_checkpoint(
    path: str | Path,
    model: Any,
    *,
    expected_identity: CheckpointIdentity,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    resume_training: bool = True,
    map_location: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    """Load a trusted local checkpoint after compatibility validation.

    ``torch.load`` uses pickle for the complete Python/NumPy RNG state, so this
    function must not be used with untrusted checkpoint files.
    """

    checkpoint_path = Path(path)
    if type(resume_training) is not bool:
        raise ValueError("resume_training must be a boolean")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint payload must be a mapping")
    assert_checkpoint_compatible(checkpoint, expected_identity)
    _validate_checkpoint_state(checkpoint)
    identity = _checkpoint_identity(checkpoint)

    if resume_training:
        _validate_component_restore(
            checkpoint,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )
    _assert_component_families_compatible(
        checkpoint,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        resume_training=resume_training,
    )
    if resume_training:
        _preflight_rng_restore(checkpoint["rng_states"])
    if not callable(getattr(model, "load_state_dict", None)):
        raise TypeError("model must provide load_state_dict()")

    model.load_state_dict(checkpoint["model_state"])
    if resume_training:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler_state"])
        _restore_rng_states(checkpoint["rng_states"])

    completed_epoch = checkpoint["completed_epoch"]
    return LoadedCheckpoint(
        path=checkpoint_path,
        completed_epoch=completed_epoch,
        next_epoch=completed_epoch + 1,
        best_metric=float(checkpoint["best_metric"]),
        early_stop_state=_canonical_json_mapping(
            checkpoint["early_stop_state"], field_name="early_stop_state"
        ),
        identity=identity,
    )
