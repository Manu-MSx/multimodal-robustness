"""Versioned D2 correction helpers.

This module does not change the executed qualification runtime.  It provides
the corrected pair guard, a real D2-only variable-batch symmetric InfoNCE
implementation for a proposed future rerun, and read-only history analysis.
The proposal is intentionally unapproved until manager review.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Mapping, Sequence


METRIC_TOLERANCE = 1e-6
LOGIT_TOLERANCE = 1e-5


def _plain(value: object) -> object:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def adapt_persisted_validation_payload(
    payload: Mapping[str, object],
    *,
    checkpoint_role: str,
    checkpoint_sha256: str,
    membership_identity: str,
    label_identity: Mapping[str, object],
) -> dict[str, object]:
    """Attach independently verified bindings to an existing validation payload.

    The validation file itself records context, epoch, IDs, targets, logits and
    metric.  Checkpoint role/hash and membership/label identities come from the
    corresponding persisted checkpoint inventory and scientific records; they
    are required rather than inferred from a shared result dictionary.
    """

    required = (
        "schema",
        "context_id",
        "completed_epoch",
        "validation_macro_f1",
        "sample_ids",
        "targets",
        "logits",
        "held_out_test_accessed",
    )
    missing = [field for field in required if field not in payload or payload[field] is None]
    if missing:
        raise ValueError(f"validation payload required fields missing: {missing}")
    if payload["held_out_test_accessed"] is not False:
        raise ValueError("validation payload held-out guard is not false")
    if checkpoint_role not in {"selected", "last"}:
        raise ValueError("validation payload checkpoint role must be selected or last")
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64:
        raise ValueError("validation payload checkpoint SHA-256 is required")
    if not isinstance(membership_identity, str) or not membership_identity:
        raise ValueError("validation payload membership identity is required")
    if not isinstance(label_identity, Mapping) or not label_identity:
        raise ValueError("validation payload label identity is required")
    return {
        "schema": payload["schema"],
        "context_id": payload["context_id"],
        "completed_epoch": payload["completed_epoch"],
        "validation_macro_f1": payload["validation_macro_f1"],
        "sample_ids": _plain(payload["sample_ids"]),
        "targets": _plain(payload["targets"]),
        "logits": _plain(payload["logits"]),
        "held_out_test_accessed": False,
        "checkpoint_role": checkpoint_role,
        "checkpoint_sha256": checkpoint_sha256,
        "membership_identity": membership_identity,
        "label_identity": dict(label_identity),
    }


def _required_result(result: Mapping[str, object], *, side: str) -> None:
    required = (
        "context_id",
        "validation_ids",
        "validation_targets",
        "best_validation_macro_f1",
        "last_validation_macro_f1",
        "best_epoch",
        "completed_epoch",
        "best_checkpoint_sha256",
        "last_checkpoint_sha256",
        "validation_membership_identity",
        "label_identity",
    )
    missing = [field for field in required if field not in result or result[field] is None]
    if missing:
        raise ValueError(f"{side} result required fields missing: {missing}")
    ids = _plain(result["validation_ids"])
    targets = _plain(result["validation_targets"])
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{side} validation IDs are required and must be nonempty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{side} validation IDs must be unique")
    if not isinstance(targets, list) or not targets or len(targets) != len(ids):
        raise ValueError(f"{side} validation targets are required and must match ID length")


def _validate_payload_binding(
    payload: Mapping[str, object],
    result: Mapping[str, object],
    *,
    role: str,
    side: str,
) -> tuple[list[list[float]], list[object]]:
    if payload.get("checkpoint_role") != role:
        raise ValueError(f"{side} {role} payload checkpoint role mismatch")
    if payload.get("context_id") != result["context_id"]:
        raise ValueError(f"{side} {role} payload context mismatch")
    epoch_key = "best_epoch" if role == "selected" else "completed_epoch"
    checkpoint_key = "best_checkpoint_sha256" if role == "selected" else "last_checkpoint_sha256"
    metric_key = "best_validation_macro_f1" if role == "selected" else "last_validation_macro_f1"
    if int(payload.get("completed_epoch", -1)) != int(result[epoch_key]):
        raise ValueError(f"{side} {role} payload epoch mismatch")
    if payload.get("checkpoint_sha256") != result[checkpoint_key]:
        raise ValueError(f"{side} {role} payload checkpoint hash mismatch")
    if payload.get("membership_identity") != result["validation_membership_identity"]:
        raise ValueError(f"{side} {role} payload membership identity mismatch")
    if payload.get("label_identity") != result["label_identity"]:
        raise ValueError(f"{side} {role} payload label identity mismatch")

    ids = _plain(payload.get("sample_ids"))
    targets = _plain(payload.get("targets"))
    expected_ids = _plain(result["validation_ids"])
    expected_targets = _plain(result["validation_targets"])
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{side} {role} payload IDs are required and must be nonempty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{side} {role} payload IDs must be unique")
    if ids != expected_ids:
        raise ValueError(f"{side} {role} payload ordered validation ID mismatch")
    if targets != expected_targets:
        raise ValueError(f"{side} {role} payload validation target mismatch")

    label_identity = result["label_identity"]
    if not isinstance(label_identity, Mapping):
        raise ValueError(f"{side} label identity is incompatible")
    output_dimension = label_identity.get("output_dimension")
    task_type = label_identity.get("task_type")
    order_sha256 = label_identity.get("order_sha256")
    if not isinstance(output_dimension, int) or output_dimension < 2 or not order_sha256:
        raise ValueError(f"{side} label identity is incompatible")
    if task_type == "single_label":
        if any(not isinstance(target, int) or target < 0 or target >= output_dimension for target in targets):
            raise ValueError(f"{side} {role} payload target shape or label ordering is incompatible")
    elif task_type in {"multi_label", "multilabel"}:
        if any(
            not isinstance(target, list)
            or len(target) != output_dimension
            or any(float(value) not in (0.0, 1.0) for value in target)
            for target in targets
        ):
            raise ValueError(f"{side} {role} payload target shape or label ordering is incompatible")
    else:
        raise ValueError(f"{side} label identity task type is incompatible")

    raw_logits = _plain(payload.get("logits"))
    if not isinstance(raw_logits, list) or len(raw_logits) != len(ids):
        raise ValueError(f"{side} {role} validation logit row count does not match membership")
    logits: list[list[float]] = []
    for row in raw_logits:
        if not isinstance(row, list) or len(row) != output_dimension:
            raise ValueError(f"{side} {role} validation logits are not rectangular with the expected output dimension")
        converted = [float(value) for value in row]
        if not all(math.isfinite(value) for value in converted):
            raise ValueError(f"{side} {role} validation logits must be finite")
        logits.append(converted)
    metric = abs(float(payload["validation_macro_f1"]) - float(result[metric_key]))
    if not math.isfinite(metric) or metric > METRIC_TOLERANCE:
        raise ValueError(f"{side} {role} payload Macro-F1 binding mismatch")
    return logits, targets


def _matrix_max_abs_error(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], *, label: str
) -> float:
    if len(left) != len(right) or not left:
        raise ValueError(f"{label} validation logit shapes differ or are empty")
    if any(len(a) != len(b) or not a for a, b in zip(left, right, strict=True)):
        raise ValueError(f"{label} validation logit shapes differ or are empty")
    values = [
        abs(float(a) - float(b))
        for left_row, right_row in zip(left, right, strict=True)
        for a, b in zip(left_row, right_row, strict=True)
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} validation logits must be finite")
    return max(values)


def audit_complete_pair_equivalence(
    ordinary: Mapping[str, object],
    comparison: Mapping[str, object],
    *,
    selected_left: Mapping[str, object],
    selected_right: Mapping[str, object],
    last_left: Mapping[str, object],
    last_right: Mapping[str, object],
) -> dict[str, object]:
    """Enforce both selected and last checkpoint equivalence guards."""

    _required_result(ordinary, side="ordinary")
    _required_result(comparison, side="comparison")
    if _plain(ordinary["validation_ids"]) != _plain(comparison["validation_ids"]):
        raise ValueError("ordered validation ID mismatch")
    if _plain(ordinary["validation_targets"]) != _plain(comparison["validation_targets"]):
        raise ValueError("validation target mismatch")
    if ordinary["validation_membership_identity"] != comparison["validation_membership_identity"]:
        raise ValueError("validation membership identity mismatch")
    if ordinary["label_identity"] != comparison["label_identity"]:
        raise ValueError("validation label identity mismatch")

    selected_left_logits, _ = _validate_payload_binding(
        selected_left, ordinary, role="selected", side="ordinary"
    )
    selected_right_logits, _ = _validate_payload_binding(
        selected_right, comparison, role="selected", side="comparison"
    )
    last_left_logits, _ = _validate_payload_binding(last_left, ordinary, role="last", side="ordinary")
    last_right_logits, _ = _validate_payload_binding(last_right, comparison, role="last", side="comparison")
    selected_metric = abs(
        float(ordinary["best_validation_macro_f1"])
        - float(comparison["best_validation_macro_f1"])
    )
    last_metric = abs(
        float(ordinary["last_validation_macro_f1"])
        - float(comparison["last_validation_macro_f1"])
    )
    if not math.isfinite(selected_metric) or not math.isfinite(last_metric):
        raise ValueError("selected/last Macro-F1 values must be finite")
    if selected_metric > METRIC_TOLERANCE:
        raise ValueError("selected Macro-F1 equivalence tolerance exceeded")
    if last_metric > METRIC_TOLERANCE:
        raise ValueError("last Macro-F1 equivalence tolerance exceeded")
    selected_logits = _matrix_max_abs_error(selected_left_logits, selected_right_logits, label="selected")
    last_logits = _matrix_max_abs_error(last_left_logits, last_right_logits, label="last")
    if selected_logits > LOGIT_TOLERANCE:
        raise ValueError("selected validation logit equivalence tolerance exceeded")
    if last_logits > LOGIT_TOLERANCE:
        raise ValueError("last validation logit equivalence tolerance exceeded")
    return {
        "status": "PASS",
        "selected_macro_f1_abs_difference": selected_metric,
        "last_macro_f1_abs_difference": last_metric,
        "selected_validation_logit_max_abs_error": selected_logits,
        "last_validation_logit_max_abs_error": last_logits,
        "metric_tolerance": METRIC_TOLERANCE,
        "logit_tolerance": LOGIT_TOLERANCE,
        "selected_and_last_guards_enforced": True,
        "payload_bindings_enforced": True,
    }


def classify_executed_alignment_path(path: Path) -> dict[str, object]:
    source = path.read_text(encoding="utf-8")
    placeholder = (
        "auxiliary_loss = output.z_image.sum() * 0.0 + output.z_text.sum() * 0.0"
        in source
    )
    real_call = "SymmetricInfoNCELoss" in source or "real_symmetric_infonce(" in source
    classification = (
        "TASK_LOSS_ZERO_PLACEHOLDER" if placeholder and not real_call else "UNRESOLVED"
    )
    return {
        "classification": classification,
        "placeholder_expression_found": placeholder,
        "real_infonce_called": real_call,
        "scientific_scope": (
            "ordinary task-loss versus zero-placeholder optimization equivalence; "
            "not real lambda-zero InfoNCE qualification"
        ),
    }


def build_protocol_resolution_proposal() -> dict[str, object]:
    sample_counts = {"fashion": 22398, "mmimdb": 10887, "n24news": 34333}
    return {
        "schema": {"name": "d2_alignment_protocol_resolution_proposal", "version": 2},
        "status": "UNAPPROVED_MANAGER_DECISION_REQUIRED",
        "task_optimizer": {
            "batch_size": 64,
            "drop_last": False,
            "update_budget": {
                dataset: math.ceil(count / 64) for dataset, count in sample_counts.items()
            },
            "preserved": [
                "architecture",
                "paired initialization",
                "ordered training membership",
                "task optimizer update count",
                "learning-rate schedule",
            ],
        },
        "contrastive_pool": {
            "loss": "real symmetric InfoNCE",
            "temperature": 0.07,
            "projection_dimension": 256,
            "full_batch_pairs": 64,
            "partial_batch_policy": "use every remaining paired sample; require at least two non-zero finite pairs",
            "tail_pairs": {dataset: count % 64 for dataset, count in sample_counts.items()},
        },
        "difference_from_packet054": {
            "packet054": "exactly 256 current-batch pairs with drop_last=true",
            "proposed_d2": "64 current-batch pairs; final partial batch retained",
            "consequence": "negative-pool size differs and must be approved as a D2-specific protocol",
        },
        "additional_production_verification": {
            "ordinary_runs_reusable": 6,
            "affected_run_count": 6,
            "affected_runs": "the six lambda-zero paths must be rerun with the real hook",
            "positive_lambda_runs": "not authorized in this correction",
            "reason": (
                "ordinary A/B optimization evidence is unchanged; actual hook execution is absent "
                "from all six prior comparison paths"
            ),
        },
    }


def real_symmetric_infonce(image_projection, text_projection, *, temperature: float = 0.07):
    """D2-only symmetric InfoNCE over the current task batch, including tails."""

    import torch
    import torch.nn.functional as functional

    if image_projection.ndim != 2 or text_projection.ndim != 2:
        raise ValueError("InfoNCE projections must be rank-2")
    if image_projection.shape != text_projection.shape:
        raise ValueError("InfoNCE paired projection shapes differ")
    if image_projection.shape[0] < 2:
        raise ValueError("InfoNCE requires at least two current-batch pairs")
    if image_projection.shape[1] != 256:
        raise ValueError("InfoNCE projection dimension must be 256")
    if image_projection.device != text_projection.device:
        raise ValueError("InfoNCE paired projections must share a device")
    if image_projection.dtype != text_projection.dtype:
        raise ValueError("InfoNCE paired projections must share a dtype")
    if not (math.isfinite(float(temperature)) and float(temperature) > 0):
        raise ValueError("InfoNCE temperature must be finite and positive")
    if not torch.isfinite(image_projection).all() or not torch.isfinite(text_projection).all():
        raise ValueError("InfoNCE projections must be finite")
    if (image_projection.norm(dim=1) == 0).any() or (text_projection.norm(dim=1) == 0).any():
        raise ValueError("InfoNCE projection rows must be non-zero")
    image = functional.normalize(image_projection, dim=1)
    text = functional.normalize(text_projection, dim=1)
    logits = image @ text.transpose(0, 1) / float(temperature)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        functional.cross_entropy(logits, labels)
        + functional.cross_entropy(logits.transpose(0, 1), labels)
    )


def combine_task_and_alignment(task_loss, auxiliary_loss, *, alignment_lambda: float):
    if not math.isfinite(float(alignment_lambda)) or float(alignment_lambda) < 0:
        raise ValueError("alignment lambda must be finite and non-negative")
    return task_loss + float(alignment_lambda) * auxiliary_loss


def _number(value: str) -> float | None:
    return None if value == "" else float(value)


def assess_history_export(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["recipe"], row["path"]), []).append(row)
    datasets: dict[str, dict[str, object]] = {}
    pair_checks: list[dict[str, object]] = []
    for dataset in ("fashion", "mmimdb", "n24news"):
        datasets[dataset] = {}
        for recipe in ("A", "B"):
            ordinary = grouped[(dataset, recipe, "ordinary")]
            comparison = grouped[(dataset, recipe, "lambda-zero")]
            if len(ordinary) != len(comparison):
                raise ValueError(f"history length mismatch: {dataset} recipe {recipe}")
            comparable_fields = (
                "completed_epoch",
                "training_loss",
                "validation_macro_f1",
                "validation_threshold",
                "learning_rate_after_epoch",
            )
            for left, right in zip(ordinary, comparison, strict=True):
                if any(left[field] != right[field] for field in comparable_fields):
                    raise ValueError(f"history pair mismatch: {dataset} recipe {recipe}")
            epochs = [int(row["completed_epoch"]) for row in ordinary]
            if epochs != list(range(epochs[-1] + 1)):
                raise ValueError(f"non-contiguous history: {dataset} recipe {recipe}")
            validation = [float(row["validation_macro_f1"]) for row in ordinary]
            losses = [float(row["training_loss"]) for row in ordinary[1:]]
            if not all(math.isfinite(value) for value in validation + losses):
                raise ValueError(f"non-finite history: {dataset} recipe {recipe}")
            best_value = max(validation)
            best_epoch = validation.index(best_value)
            trained_epochs = [(epoch, value) for epoch, value in zip(epochs, validation, strict=True) if epoch > 0]
            late_pairs = trained_epochs[-10:]
            late_epochs = [epoch for epoch, _ in late_pairs]
            late_window = [value for _, value in late_pairs]
            deterioration = best_value - validation[-1]
            assessment = {
                "epoch_0_validation_macro_f1": validation[0],
                "epoch_1_validation_macro_f1": validation[1],
                "best_epoch": best_epoch,
                "epoch_cap": epochs[-1],
                "best_validation_macro_f1": best_value,
                "last_validation_macro_f1": validation[-1],
                "selected_to_last_deterioration": deterioration,
                "first_training_loss": losses[0],
                "last_training_loss": losses[-1],
                "loss_decline_fraction": (losses[0] - losses[-1]) / losses[0],
                "late_validation_minimum": min(late_window) if late_window else validation[-1],
                "late_validation_maximum": max(late_window) if late_window else validation[-1],
                "late_validation_start_epoch": late_epochs[0] if late_epochs else None,
                "late_validation_end_epoch": late_epochs[-1] if late_epochs else None,
                "late_validation_epoch_count": len(late_epochs),
                "reached_epoch_cap": True,
                "overfitting_consistent": deterioration >= 0.02,
                "interpretation": (
                    "overfitting-consistent selected-to-last deterioration"
                    if deterioration >= 0.02
                    else "no material selected-to-last deterioration"
                ),
                "qualification": "learning sanity only; not convergence evidence",
            }
            datasets[dataset][recipe] = assessment
            pair_checks.append(
                {
                    "dataset": dataset,
                    "recipe": recipe,
                    "ordinary_and_placeholder_history_equal": True,
                    "epochs": len(ordinary),
                }
            )
    return {
        "schema": {"name": "d2_per_dataset_adequacy", "version": 2},
        "source": path.name,
        "source_rows": len(rows),
        "contexts": len(grouped),
        "datasets": datasets,
        "pair_history_checks": pair_checks,
        "cross_dataset_average": "descriptive_only_not_a_decision_rule",
    }
