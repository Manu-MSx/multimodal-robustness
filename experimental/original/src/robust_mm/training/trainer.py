"""Common checkpoint-aware trainer for frozen-backbone learned heads.

The trainer consumes, but never constructs, an explicit Packet 039 fitting-role
manifest.  Outer validation is used for selection; held-out test evaluation is
an explicit operation that is refused until the selected checkpoint is loaded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from types import MappingProxyType
from typing import Any, Callable, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from robust_mm.config.schema import ExperimentConfig
from robust_mm.evaluation.task_metrics import (
    FASHION_LABEL_SPACE_IDENTITY,
    MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
    N24NEWS_LABEL_SPACE_IDENTITY,
    TaskMetricResult,
    evaluate_fashion,
    evaluate_mmimdb,
    evaluate_n24news,
    select_global_multilabel_threshold,
)
from robust_mm.training.checkpoints import (
    CheckpointIdentity,
    load_training_checkpoint,
    save_training_checkpoint,
)
from robust_mm.training.roles import FITTING_ROLES, TrainingRoleManifest
from robust_mm.training.run_registry import RunContext


TaskKind = Literal["multiclass", "multilabel"]


@dataclass(frozen=True, slots=True)
class TrainerTaskContract:
    dataset_id: str
    target_kind: TaskKind
    output_dimension: int
    label_space_identity: str
    threshold_grid: tuple[float, ...] = ()

    @classmethod
    def for_dataset(cls, dataset_id: str) -> "TrainerTaskContract":
        contracts = {
            "fashion": cls(
                "fashion", "multiclass", 142, FASHION_LABEL_SPACE_IDENTITY
            ),
            "mmimdb": cls(
                "mmimdb",
                "multilabel",
                23,
                MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
                (0.3, 0.4, 0.5, 0.6, 0.7),
            ),
            "n24news": cls(
                "n24news", "multiclass", 24, N24NEWS_LABEL_SPACE_IDENTITY
            ),
        }
        try:
            return contracts[dataset_id]
        except KeyError as error:
            raise ValueError(f"unsupported dataset_id: {dataset_id!r}") from error

    def loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        if not isinstance(logits, Tensor) or logits.ndim != 2:
            raise ValueError("logits must have shape [batch, output_dimension]")
        if logits.shape[1] != self.output_dimension:
            raise ValueError(
                f"logits width must be {self.output_dimension}; found {logits.shape[1]}"
            )
        if self.target_kind == "multiclass":
            if targets.dtype is not torch.int64 or targets.shape != (logits.shape[0],):
                raise ValueError("multiclass targets must be int64 with shape [batch]")
            return nn.functional.cross_entropy(logits, targets)
        if targets.dtype is not torch.float32 or targets.shape != logits.shape:
            raise ValueError(
                "multilabel targets must be float32 with the same shape as logits"
            )
        if not torch.all((targets == 0.0) | (targets == 1.0)).item():
            raise ValueError("multilabel targets must contain only binary 0/1 values")
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    sample_ids: tuple[str, ...]
    model_inputs: Mapping[str, Tensor]
    targets: Tensor

    def __post_init__(self) -> None:
        if not self.sample_ids or any(
            not isinstance(value, str) or not value for value in self.sample_ids
        ):
            raise ValueError("sample_ids must contain stable non-empty strings")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample_ids must be unique within a batch")
        if not isinstance(self.model_inputs, Mapping) or not self.model_inputs:
            raise ValueError("model_inputs must be a non-empty mapping")
        if any(not isinstance(key, str) or not key for key in self.model_inputs):
            raise ValueError("model_inputs keys must be non-empty strings")
        batch_size = len(self.sample_ids)
        for key, value in self.model_inputs.items():
            if not isinstance(value, Tensor) or value.ndim < 1:
                raise TypeError(f"model_inputs.{key} must be a batched tensor")
            if value.shape[0] != batch_size:
                raise ValueError(f"model_inputs.{key} batch size does not match sample_ids")
        if not isinstance(self.targets, Tensor) or self.targets.ndim < 1:
            raise TypeError("targets must be a batched tensor")
        if self.targets.shape[0] != batch_size:
            raise ValueError("targets batch size does not match sample_ids")
        object.__setattr__(self, "model_inputs", MappingProxyType(dict(self.model_inputs)))


@dataclass(frozen=True, slots=True)
class EpochBatchRequest:
    """Immutable context supplied to an opt-in deterministic batch provider."""

    epoch: int
    dataset_id: str
    experimental_seed: int
    role_manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch < 1:
            raise ValueError("epoch must be an integer >= 1")
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if type(self.experimental_seed) is not int or self.experimental_seed < 0:
            raise ValueError("experimental_seed must be an integer >= 0")
        if (
            not isinstance(self.role_manifest_sha256, str)
            or len(self.role_manifest_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.role_manifest_sha256)
        ):
            raise ValueError("role_manifest_sha256 must be a lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class EpochBatchPlan:
    """Full deterministic role ordering plus its consumed full batches."""

    ordered_role_sample_ids: tuple[str, ...]
    batches: tuple[TrainingBatch, ...]

    def __post_init__(self) -> None:
        if not self.ordered_role_sample_ids:
            raise ValueError("ordered_role_sample_ids must not be empty")
        if any(
            not isinstance(sample_id, str) or not sample_id
            for sample_id in self.ordered_role_sample_ids
        ):
            raise ValueError("ordered_role_sample_ids must contain non-empty strings")
        if not isinstance(self.batches, tuple):
            raise TypeError("batches must be a tuple")
        if any(not isinstance(batch, TrainingBatch) for batch in self.batches):
            raise TypeError("batches must contain only TrainingBatch values")


@dataclass(frozen=True, slots=True)
class EpochBatchAudit:
    complete_batch_count: int
    consumed_count: int
    dropped_count: int
    dropped_sample_ids: tuple[str, ...]
    batch_order_sha256: str


@dataclass(frozen=True, slots=True)
class DeterministicDropLastBatchPolicy:
    """Validate deterministic full-batch prefixes without weakening normal fitting."""

    protocol: str
    effective_batch_size: int
    drop_last: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.protocol, str) or not self.protocol:
            raise ValueError("protocol must be a non-empty string")
        if type(self.effective_batch_size) is not int or self.effective_batch_size < 1:
            raise ValueError("effective_batch_size must be an integer >= 1")
        if self.drop_last is not True:
            raise ValueError("deterministic drop-last policy requires drop_last=True")

    def identity(self) -> dict[str, object]:
        return {
            "protocol": self.protocol,
            "effective_batch_size": self.effective_batch_size,
            "drop_last": True,
        }

    def validate_epoch_plan(
        self,
        plan: EpochBatchPlan,
        *,
        request: EpochBatchRequest,
        authorized_sample_ids: frozenset[str],
    ) -> EpochBatchAudit:
        if not isinstance(plan, EpochBatchPlan):
            raise TypeError("epoch batch provider must return EpochBatchPlan")
        if not isinstance(request, EpochBatchRequest):
            raise TypeError("request must be EpochBatchRequest")
        if not isinstance(authorized_sample_ids, frozenset) or not authorized_sample_ids:
            raise ValueError("authorized_sample_ids must be a non-empty frozenset")

        ordered = plan.ordered_role_sample_ids
        if len(set(ordered)) != len(ordered) or set(ordered) != set(authorized_sample_ids):
            raise ValueError(
                "epoch full ordering must contain the full authorized fitting-role membership"
            )

        consumed_count = len(ordered) // self.effective_batch_size * self.effective_batch_size
        expected_batch_count = consumed_count // self.effective_batch_size
        for batch in plan.batches:
            if len(batch.sample_ids) != self.effective_batch_size:
                raise ValueError(
                    f"every drop-last training batch must contain exactly {self.effective_batch_size} samples"
                )
        if len(plan.batches) != expected_batch_count:
            raise ValueError("epoch batches do not contain every deterministic complete batch")

        observed = tuple(
            sample_id for batch in plan.batches for sample_id in batch.sample_ids
        )
        if observed != ordered[:consumed_count]:
            raise ValueError(
                "consumed samples must equal the deterministic ordered prefix"
            )

        dropped = ordered[consumed_count:]
        payload = {
            "protocol": self.protocol,
            "dataset_id": request.dataset_id,
            "role_manifest_sha256": request.role_manifest_sha256,
            "experimental_seed": request.experimental_seed,
            "epoch": request.epoch,
            "effective_batch_size": self.effective_batch_size,
            "drop_last": True,
            "ordered_role_sample_ids": list(ordered),
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return EpochBatchAudit(
            complete_batch_count=expected_batch_count,
            consumed_count=consumed_count,
            dropped_count=len(dropped),
            dropped_sample_ids=dropped,
            batch_order_sha256=hashlib.sha256(encoded).hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    completed_epoch: int
    next_epoch: int
    best_metric: float
    best_completed_epoch: int
    stopped_early: bool
    history_path: Path


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_parquet(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        pd.DataFrame(list(rows)).to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CheckpointAwareTrainer:
    """Train one standard-forward head under explicit scientific identities."""

    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
        scaler: Any | None,
        config: ExperimentConfig,
        run: RunContext,
        task_contract: TrainerTaskContract,
        role_manifest: TrainingRoleManifest,
        architecture_metadata: Mapping[str, Any],
        early_stopping_patience: int,
        early_stopping_min_delta: float = 0.0,
        device: str | torch.device = "cpu",
        epoch_batch_provider: Callable[[EpochBatchRequest], EpochBatchPlan] | None = None,
        batch_policy: DeterministicDropLastBatchPolicy | None = None,
        auxiliary_loss_hook: Callable[[Any], Tensor] | None = None,
        auxiliary_loss_identity: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if not isinstance(run, RunContext):
            raise TypeError("run must be a RunContext")
        if not isinstance(task_contract, TrainerTaskContract):
            raise TypeError("task_contract must be a TrainerTaskContract")
        if not isinstance(role_manifest, TrainingRoleManifest):
            raise TypeError("role_manifest must be a TrainingRoleManifest")
        if type(early_stopping_patience) is not int or early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be an integer >= 1")
        if not np.isfinite(early_stopping_min_delta) or early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be finite and >= 0")
        if task_contract.dataset_id != config.dataset:
            raise ValueError("task contract dataset does not match ExperimentConfig")
        if role_manifest.dataset_id != config.dataset:
            raise ValueError("role manifest dataset does not match ExperimentConfig")
        if config.fitting_role not in FITTING_ROLES:
            raise ValueError("ExperimentConfig must supply an explicit fitting role")
        if config.role_manifest_sha256 != role_manifest.sha256:
            raise ValueError("role manifest SHA-256 does not match ExperimentConfig")
        if run.role_manifest_sha256 != role_manifest.sha256:
            raise ValueError("role manifest SHA-256 does not match RunContext")
        if run.dataset_manifest_sha256 != role_manifest.split_manifest_sha256:
            raise ValueError("role manifest split identity does not match RunContext")
        if (epoch_batch_provider is None) != (batch_policy is None):
            raise ValueError(
                "epoch_batch_provider and batch_policy must be supplied together"
            )
        if epoch_batch_provider is not None and not callable(epoch_batch_provider):
            raise TypeError("epoch_batch_provider must be callable")
        if batch_policy is not None:
            if not isinstance(batch_policy, DeterministicDropLastBatchPolicy):
                raise TypeError("batch_policy must be DeterministicDropLastBatchPolicy")
            if batch_policy.effective_batch_size != config.batch_size:
                raise ValueError(
                    "batch_policy effective_batch_size must match ExperimentConfig.batch_size"
                )
        if (auxiliary_loss_hook is None) != (auxiliary_loss_identity is None):
            raise ValueError(
                "auxiliary_loss_hook and auxiliary_loss_identity must be supplied together"
            )
        if auxiliary_loss_hook is not None:
            if not callable(auxiliary_loss_hook):
                raise TypeError("auxiliary_loss_hook must be callable")
            if not config.alignment_intervention or config.alignment_lambda is None:
                raise ValueError(
                    "auxiliary_loss_hook requires an explicit alignment intervention"
                )
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.config = config
        self.run = run
        self.task_contract = task_contract
        self.role_manifest = role_manifest
        self.architecture_metadata = dict(architecture_metadata)
        if batch_policy is not None:
            if "training_batch_policy" in self.architecture_metadata:
                raise ValueError("architecture_metadata reserves training_batch_policy")
            self.architecture_metadata["training_batch_policy"] = batch_policy.identity()
        if auxiliary_loss_identity is not None:
            if "auxiliary_loss" in self.architecture_metadata:
                raise ValueError("architecture_metadata reserves auxiliary_loss")
            self.architecture_metadata["auxiliary_loss"] = dict(auxiliary_loss_identity)
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = float(early_stopping_min_delta)
        self.device = torch.device(device)
        self.model.to(self.device)
        self._best_metric = float("-inf")
        self._best_completed_epoch = 0
        self._epochs_without_improvement = 0
        self._selected_threshold: float | None = None
        self._selected_checkpoint_loaded = False
        self._epoch_batch_provider = epoch_batch_provider
        self._batch_policy = batch_policy
        self._auxiliary_loss_hook = auxiliary_loss_hook
        self._last_batch_audit: EpochBatchAudit | None = None

    @property
    def selection_state(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "best_metric": self._best_metric,
                "best_completed_epoch": self._best_completed_epoch,
                "epochs_without_improvement": self._epochs_without_improvement,
                "selected_threshold": self._selected_threshold,
                "selected_checkpoint_loaded": self._selected_checkpoint_loaded,
            }
        )

    def _checkpoint_identity(self) -> CheckpointIdentity:
        return CheckpointIdentity.from_run(
            self.run, self.config, self.architecture_metadata
        )

    def _model_output(self, batch: TrainingBatch) -> Any:
        inputs = {key: value.to(self.device) for key, value in batch.model_inputs.items()}
        return self.model(**inputs)

    @staticmethod
    def _extract_logits(output: Any) -> Tensor:
        logits = output if isinstance(output, Tensor) else getattr(output, "logits", None)
        if not isinstance(logits, Tensor):
            raise TypeError("standard model forward must return logits or expose .logits")
        return logits

    def _forward(self, batch: TrainingBatch) -> Tensor:
        return self._extract_logits(self._model_output(batch))

    def _active_fit_sample_ids(self) -> frozenset[str]:
        role = self.config.fitting_role
        return frozenset(
            sample_id
            for sample_id, assigned_role in self.role_manifest.assignment_map.items()
            if assigned_role == role
        )

    def _validate_fit_membership(self, batches: Sequence[TrainingBatch]) -> None:
        role = self.config.fitting_role
        expected = self._active_fit_sample_ids()
        observed: list[str] = [
            sample_id for batch in batches for sample_id in batch.sample_ids
        ]
        if len(set(observed)) != len(observed) or set(observed) != expected:
            raise ValueError(
                "training batches must exactly match the active fitting-role membership"
            )

    def _validate_outer_evaluation_membership(
        self, batches: Sequence[TrainingBatch]
    ) -> None:
        training_ids = set(self.role_manifest.assignment_map)
        observed = [sample_id for batch in batches for sample_id in batch.sample_ids]
        if len(set(observed)) != len(observed):
            raise ValueError("evaluation sample IDs must be unique")
        if training_ids.intersection(observed):
            raise ValueError("outer evaluation batches must not contain training-role IDs")

    def _collect(
        self, batches: Sequence[TrainingBatch]
    ) -> tuple[Tensor, Tensor, tuple[str, ...]]:
        if not batches:
            raise ValueError("evaluation batches must not be empty")
        self._validate_outer_evaluation_membership(batches)
        was_training = self.model.training
        self.model.eval()
        logits: list[Tensor] = []
        targets: list[Tensor] = []
        sample_ids: list[str] = []
        with torch.no_grad():
            for batch in batches:
                logits.append(self._forward(batch).detach().cpu())
                targets.append(batch.targets.detach().cpu())
                sample_ids.extend(batch.sample_ids)
        self.model.train(was_training)
        return torch.cat(logits), torch.cat(targets), tuple(sample_ids)

    def _metric_result(
        self,
        batches: Sequence[TrainingBatch],
        *,
        split: Literal["validation", "test"],
        threshold: float | None,
        select_threshold: bool,
    ) -> tuple[TaskMetricResult, float | None]:
        logits, targets, sample_ids = self._collect(batches)
        if self.task_contract.dataset_id == "fashion":
            return (
                evaluate_fashion(
                    logits, targets, sample_ids=sample_ids, split=split
                ),
                None,
            )
        if self.task_contract.dataset_id == "n24news":
            return (
                evaluate_n24news(
                    logits, targets, sample_ids=sample_ids, split=split
                ),
                None,
            )
        if select_threshold:
            if split != "validation":
                raise ValueError("MM-IMDb threshold selection is validation-only")
            selected = select_global_multilabel_threshold(
                targets,
                logits,
                self.task_contract.threshold_grid,
                split="validation",
                label_space_identity=self.task_contract.label_space_identity,
            )
            threshold = selected.threshold
        if threshold is None:
            raise RuntimeError("MM-IMDb evaluation requires a frozen threshold")
        return (
            evaluate_mmimdb(
                logits,
                targets,
                sample_ids=sample_ids,
                split=split,
                label_space_identity=self.task_contract.label_space_identity,
                threshold=threshold,
            ),
            threshold,
        )

    def _early_stop_payload(self, *, stopped: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "fitting_role": self.config.fitting_role,
            "role_manifest_sha256": self.role_manifest.sha256,
            "best_completed_epoch": self._best_completed_epoch,
            "epochs_without_improvement": self._epochs_without_improvement,
            "patience": self.early_stopping_patience,
            "min_delta": self.early_stopping_min_delta,
            "selected_threshold": self._selected_threshold,
            "stopped": stopped,
        }
        if self._last_batch_audit is not None:
            payload["last_batch_order_sha256"] = (
                self._last_batch_audit.batch_order_sha256
            )
        return payload

    def _restore_selection_state(self, state: Mapping[str, Any], best_metric: float) -> None:
        if state.get("fitting_role") != self.config.fitting_role:
            raise ValueError("checkpoint fitting role is incompatible")
        if state.get("role_manifest_sha256") != self.role_manifest.sha256:
            raise ValueError("checkpoint role-manifest identity is incompatible")
        self._best_metric = float(best_metric)
        self._best_completed_epoch = int(state["best_completed_epoch"])
        self._epochs_without_improvement = int(state["epochs_without_improvement"])
        threshold = state.get("selected_threshold")
        self._selected_threshold = None if threshold is None else float(threshold)

    def _write_history(self, rows: Sequence[Mapping[str, object]]) -> Path:
        path = self.run.run_dir / "training_history.parquet"
        _atomic_parquet(path, rows)
        return path

    def fit(
        self,
        train_batches: Sequence[TrainingBatch] | None,
        validation_batches: Sequence[TrainingBatch],
        *,
        max_epochs: int | None = None,
        resume_from: Path | str | None = None,
    ) -> TrainingOutcome:
        if self.config.fitting_role != "head_fit":
            raise ValueError(
                "Packet 039 fitting is restricted to head_fit; temperature_fit and "
                "gate_fit are reserved for their owning packets"
            )
        if not validation_batches:
            raise ValueError("outer-validation batches must not be empty")
        if self._epoch_batch_provider is None:
            if not train_batches:
                raise ValueError("training batches must not be empty")
            self._validate_fit_membership(train_batches)
        elif train_batches is not None:
            raise ValueError(
                "train_batches must be None when epoch_batch_provider is active"
            )
        target_epoch = self.config.epochs if max_epochs is None else max_epochs
        if type(target_epoch) is not int or not 1 <= target_epoch <= self.config.epochs:
            raise ValueError("max_epochs must be within [1, config.epochs]")
        history_path = self.run.run_dir / "training_history.parquet"
        history: list[dict[str, object]] = []
        start_epoch = 1
        if resume_from is None:
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
            torch.manual_seed(self.config.seed)
        else:
            loaded = load_training_checkpoint(
                resume_from,
                self.model,
                expected_identity=self._checkpoint_identity(),
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                resume_training=True,
                map_location="cpu",
            )
            self._restore_selection_state(loaded.early_stop_state, loaded.best_metric)
            start_epoch = loaded.next_epoch
            if not history_path.is_file():
                raise RuntimeError("resume requires the persisted training history")
            history = pd.read_parquet(history_path).to_dict(orient="records")
            if not history or int(history[-1]["completed_epoch"]) != loaded.completed_epoch:
                raise RuntimeError("training history does not match checkpoint epoch")
        if start_epoch > target_epoch:
            raise ValueError("resume checkpoint is already beyond max_epochs")

        completed_epoch = start_epoch - 1
        stopped = False
        for epoch in range(start_epoch, target_epoch + 1):
            epoch_batches: Sequence[TrainingBatch]
            if self._epoch_batch_provider is None:
                assert train_batches is not None
                epoch_batches = train_batches
                self._last_batch_audit = None
            else:
                assert self._batch_policy is not None
                request = EpochBatchRequest(
                    epoch=epoch,
                    dataset_id=self.config.dataset,
                    experimental_seed=self.config.seed,
                    role_manifest_sha256=self.role_manifest.sha256,
                )
                plan = self._epoch_batch_provider(request)
                self._last_batch_audit = self._batch_policy.validate_epoch_plan(
                    plan,
                    request=request,
                    authorized_sample_ids=self._active_fit_sample_ids(),
                )
                epoch_batches = plan.batches
            self.model.train(True)
            total_loss = 0.0
            total_task_loss = 0.0
            total_auxiliary_loss = 0.0
            total_samples = 0
            for batch in epoch_batches:
                self.optimizer.zero_grad(set_to_none=True)
                output = self._model_output(batch)
                logits = self._extract_logits(output)
                targets = batch.targets.to(self.device)
                task_loss = self.task_contract.loss(logits, targets)
                auxiliary_loss: Tensor | None = None
                loss = task_loss
                if self._auxiliary_loss_hook is not None:
                    auxiliary_loss = self._auxiliary_loss_hook(output)
                    if not isinstance(auxiliary_loss, Tensor) or auxiliary_loss.ndim != 0:
                        raise ValueError("auxiliary loss must be a scalar tensor")
                    if auxiliary_loss.device != task_loss.device:
                        raise ValueError(
                            "auxiliary loss must be on the same device as task loss"
                        )
                    if not torch.isfinite(auxiliary_loss).item():
                        raise ValueError("auxiliary loss must be finite")
                    loss = task_loss + float(self.config.alignment_lambda) * auxiliary_loss
                loss.backward()
                self.optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(batch.sample_ids)
                total_task_loss += float(task_loss.detach().cpu()) * len(batch.sample_ids)
                if auxiliary_loss is not None:
                    total_auxiliary_loss += float(auxiliary_loss.detach().cpu()) * len(
                        batch.sample_ids
                    )
                total_samples += len(batch.sample_ids)
            if self.scheduler is not None:
                self.scheduler.step()
            validation, threshold = self._metric_result(
                validation_batches,
                split="validation",
                threshold=self._selected_threshold,
                select_threshold=self.task_contract.target_kind == "multilabel",
            )
            metric = float(validation.metrics[validation.primary_metric_name])
            improved = metric > self._best_metric + self.early_stopping_min_delta
            if improved:
                self._best_metric = metric
                self._best_completed_epoch = epoch
                self._epochs_without_improvement = 0
                self._selected_threshold = threshold
            else:
                self._epochs_without_improvement += 1
            stopped = self._epochs_without_improvement >= self.early_stopping_patience
            history_row: dict[str, object] = {
                "completed_epoch": epoch,
                "fitting_role": self.config.fitting_role,
                "training_loss": total_loss / total_samples,
                "validation_macro_f1": metric,
                "validation_improved": improved,
                "selected_threshold": self._selected_threshold,
            }
            if self._last_batch_audit is not None:
                history_row.update(
                    {
                        "training_task_loss": total_task_loss / total_samples,
                        "training_auxiliary_loss": total_auxiliary_loss / total_samples,
                        "training_complete_batch_count": self._last_batch_audit.complete_batch_count,
                        "training_consumed_count": self._last_batch_audit.consumed_count,
                        "training_dropped_count": self._last_batch_audit.dropped_count,
                        "training_dropped_sample_ids_json": json.dumps(
                            self._last_batch_audit.dropped_sample_ids,
                            separators=(",", ":"),
                        ),
                        "training_batch_order_sha256": self._last_batch_audit.batch_order_sha256,
                    }
                )
            history.append(history_row)
            self._write_history(history)
            save_training_checkpoint(
                self.run,
                self.model,
                self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                completed_epoch=epoch,
                best_metric=self._best_metric,
                early_stop_state=self._early_stop_payload(stopped=stopped),
                config=self.config,
                architecture_metadata=self.architecture_metadata,
                validation_improved=improved,
            )
            completed_epoch = epoch
            self._selected_checkpoint_loaded = False
            if stopped:
                break
        return TrainingOutcome(
            completed_epoch=completed_epoch,
            next_epoch=completed_epoch + 1,
            best_metric=self._best_metric,
            best_completed_epoch=self._best_completed_epoch,
            stopped_early=stopped,
            history_path=history_path,
        )

    def load_selected_checkpoint(self) -> None:
        path = self.run.checkpoints_dir / "best.pt"
        if not path.is_file():
            raise FileNotFoundError("selected best checkpoint does not exist")
        loaded = load_training_checkpoint(
            path,
            self.model,
            expected_identity=self._checkpoint_identity(),
            resume_training=False,
            map_location=self.device,
        )
        self._restore_selection_state(loaded.early_stop_state, loaded.best_metric)
        self._selected_checkpoint_loaded = True

    def evaluate(
        self,
        batches: Sequence[TrainingBatch],
        *,
        split: Literal["validation", "test"],
    ) -> TaskMetricResult:
        if split not in {"validation", "test"}:
            raise ValueError("explicit evaluation split must be validation or test")
        if split == "test" and not self._selected_checkpoint_loaded:
            raise RuntimeError(
                "held-out test evaluation requires the selected checkpoint to be loaded"
            )
        result, _ = self._metric_result(
            batches,
            split=split,
            threshold=self._selected_threshold,
            select_threshold=False,
        )
        _atomic_parquet(
            self.run.run_dir / f"predictions_{split}.parquet",
            result.sample_rows(),
        )
        metrics_path = self.run.run_dir / "metrics.json"
        stored: dict[str, object] = {}
        if metrics_path.is_file():
            stored = json.loads(metrics_path.read_text(encoding="utf-8"))
        stored[split] = {
            "dataset_id": result.dataset_id,
            "label_space_identity": result.label_space_identity,
            "primary_metric_name": result.primary_metric_name,
            "metrics": dict(result.metrics),
            "threshold": result.threshold,
            "selected_checkpoint_completed_epoch": self._best_completed_epoch,
        }
        _atomic_bytes(
            metrics_path,
            (json.dumps(stored, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        )
        return result


__all__ = [
    "CheckpointAwareTrainer",
    "DeterministicDropLastBatchPolicy",
    "EpochBatchAudit",
    "EpochBatchPlan",
    "EpochBatchRequest",
    "TrainerTaskContract",
    "TrainingBatch",
    "TrainingOutcome",
]
