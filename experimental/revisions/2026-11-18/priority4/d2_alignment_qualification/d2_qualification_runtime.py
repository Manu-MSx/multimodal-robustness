"""Bounded D2 validation-only A/B qualification runtime.

The module exposes small contract helpers without importing PyTorch. Heavy
runtime dependencies are loaded only by the production actions added below.
Held-out inputs are intentionally outside this runtime's API.
"""
from __future__ import annotations

import hashlib
import json
import math
import argparse
import os
import random
import socket
import sys
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence


DATASETS = ("fashion", "mmimdb", "n24news")
RECIPES = {
    "A": {"learning_rate": 3e-4, "epoch_cap": 50},
    "B": {"learning_rate": 1e-4, "epoch_cap": 100},
}
PATHS = ("ordinary", "lambda-zero")
PACKET046_SUMMARY_SHA256 = "257a8e544df016e62e48d9cb399dc8b3846ffff084b31804600d9e80a030f693"
PACKET046_SUMMARY_PATH = Path(
    "results/supervisor_revisions/2026-11-18/priority4/"
    "d2_alignment_qualification/frozen_inputs/packet046_production_summary.json"
)
MMIMDB_LABEL_IDENTITY = "400c1215146944d412fd5999f9b259788318dcdef3a462afdf6cc0dbbae024ec"
THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
TRAINING_SOURCE_RECORD_SHA256 = "1ffc42faa57f622f1b05f1a1118d3cb8256dc72981630d454f6db065521b42f2"
TRAINING_SOURCE_RECORD_PATH = Path(
    "results/supervisor_revisions/2026-11-18/priority4/"
    "d2_alignment_qualification/training_source_record.json"
)
EXPECTED_ROLE_COUNTS = {
    "fashion": {"head_fit": 22_398, "gate_fit": 6_399, "temperature_fit": 3_200},
    "mmimdb": {"head_fit": 10_887, "gate_fit": 3_110, "temperature_fit": 1_555},
    "n24news": {"head_fit": 34_333, "gate_fit": 9_809, "temperature_fit": 4_905},
}


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_context_inventory() -> dict[str, object]:
    contexts = []
    for dataset in DATASETS:
        for recipe, settings in RECIPES.items():
            for path in PATHS:
                contexts.append(
                    {
                        "context_id": f"d2q::{dataset}::seed-101::recipe-{recipe}::{path}",
                        "dataset": dataset,
                        "seed": 101,
                        "recipe": recipe,
                        "path": path,
                        "alignment_intervention": path == "lambda-zero",
                        "alignment_lambda": 0.0 if path == "lambda-zero" else None,
                        "learning_rate": settings["learning_rate"],
                        "epoch_cap": settings["epoch_cap"],
                        "batch_size": 64,
                        "drop_last": False,
                        "shuffle": False,
                        "fitting_role": "head_fit",
                    }
                )
    return {
        "schema": {"name": "d2_initial_qualification_context_inventory", "version": 1},
        "scope": "validation_only_seed101_A_B_ordinary_vs_lambda_zero",
        "expected_contexts": 12,
        "datasets": list(DATASETS),
        "seed": 101,
        "recipes": RECIPES,
        "shared_protocol": {
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "batch_size": 64,
            "drop_last": False,
            "shuffle": False,
            "scheduler": "cosine",
            "scheduler_t_max": "epoch_cap",
            "fitting_role": "head_fit",
            "selection_split": "outer_validation",
            "checkpoint_rule": "last_each_epoch_periodic_5_best_strict_validation_macro_f1",
            "epoch_zero_validation": "required_before_optimizer_step",
            "held_out_access": False,
        },
        "contexts": contexts,
        "mandatory_stop": "manager_review_before_recipe_freeze_fallback_or_sweep",
        "held_out_test_access": "forbidden",
    }


def assert_validation_only_paths(paths: Sequence[str]) -> None:
    for value in paths:
        parts = {
            part
            for part in str(value).replace("\\", "/").casefold().split("/")
            if part
        }
        if parts.intersection({"test", "held_out", "held-out"}):
            raise ValueError(f"held-out/test input is forbidden in D2 qualification: {value}")


def fixed_batches(sample_ids: Sequence[str], *, batch_size: int) -> tuple[tuple[str, ...], ...]:
    ids = tuple(sample_ids)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("sample IDs must be non-empty and unique")
    return tuple(ids[start : start + batch_size] for start in range(0, len(ids), batch_size))


def pair_identity(row: Mapping[str, object]) -> str:
    return _canonical_sha256(
        {
            "dataset": str(row["dataset"]),
            "recipe": str(row["recipe"]),
            "seed": int(row["seed"]),
            "learning_rate": float(row["learning_rate"]),
            "epoch_cap": int(row["epoch_cap"]),
            "batch_size": int(row["batch_size"]),
            "drop_last": bool(row["drop_last"]),
            "shuffle": bool(row["shuffle"]),
        }
    )


def audit_history(row: Mapping[str, object], history: Sequence[Mapping[str, object]]) -> None:
    cap = int(row["epoch_cap"])
    epochs = [int(item.get("completed_epoch", -1)) for item in history]
    if not epochs or epochs[0] != 0:
        raise ValueError("genuine epoch-0 validation record is required")
    if epochs != list(range(cap + 1)):
        raise ValueError("history must contain contiguous epoch-0 through the fixed cap")
    if history[0].get("training_loss") is not None:
        raise ValueError("epoch-0 must precede training and have no training loss")
    for item in history:
        if not math.isfinite(float(item["validation_macro_f1"])):
            raise ValueError("history contains non-finite validation Macro-F1")
    for item in history[1:]:
        if not math.isfinite(float(item["training_loss"])):
            raise ValueError("history contains non-finite training loss")


def _matrix_max_abs_error(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> float:
    if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right, strict=True)):
        raise ValueError("validation logit shapes differ")
    values = [
        abs(float(a) - float(b))
        for left_row, right_row in zip(left, right, strict=True)
        for a, b in zip(left_row, right_row, strict=True)
    ]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("validation logits must be finite and non-empty")
    return max(values)


def audit_pair_equivalence(
    ordinary: Mapping[str, object],
    lambda_zero: Mapping[str, object],
    *,
    ordinary_logits: Sequence[Sequence[float]],
    lambda_zero_logits: Sequence[Sequence[float]],
) -> dict[str, object]:
    if ordinary.get("validation_ids") != lambda_zero.get("validation_ids"):
        raise ValueError("ordered validation ID mismatch")
    if ordinary.get("validation_targets") != lambda_zero.get("validation_targets"):
        raise ValueError("validation target mismatch")
    selected_difference = abs(
        float(ordinary["best_validation_macro_f1"])
        - float(lambda_zero["best_validation_macro_f1"])
    )
    last_difference = abs(
        float(ordinary["last_validation_macro_f1"])
        - float(lambda_zero["last_validation_macro_f1"])
    )
    if selected_difference > 1e-6 or last_difference > 1e-6:
        raise ValueError("selected/last Macro-F1 equivalence tolerance exceeded")
    maximum_error = _matrix_max_abs_error(ordinary_logits, lambda_zero_logits)
    if maximum_error > 1e-5:
        raise ValueError("validation logit equivalence tolerance exceeded")
    return {
        "status": "PASS",
        "selected_macro_f1_abs_difference": selected_difference,
        "last_macro_f1_abs_difference": last_difference,
        "max_validation_logit_abs_error": maximum_error,
        "metric_tolerance": 1e-6,
        "logit_tolerance": 1e-5,
    }


def learning_sanity(history: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if len(history) < 3 or int(history[0].get("completed_epoch", -1)) != 0:
        raise ValueError("learning sanity requires epoch 0 and at least two trained epochs")
    losses = [float(item["training_loss"]) for item in history[1:]]
    metrics = [float(item["validation_macro_f1"]) for item in history]
    finite = losses + metrics
    if not all(math.isfinite(value) for value in finite):
        raise ValueError("learning history contains non-finite values")
    return {
        "status": "PASS" if losses[-1] <= 0.99 * losses[0] and max(metrics) >= metrics[0] + 0.002 else "ATTENTION",
        "loss_decline_fraction": (losses[0] - losses[-1]) / losses[0],
        "loss_decline_pass": losses[-1] <= 0.99 * losses[0],
        "validation_gain": max(metrics) - metrics[0],
        "validation_gain_pass": max(metrics) >= metrics[0] + 0.002,
        "finite_values_checked": finite,
        "interpretation": "basic_learning_sanity_only_not_convergence",
    }


# ---------------------------------------------------------------------------
# Production runtime.  Imports of torch/pyarrow/sklearn-backed project modules
# are intentionally deferred so the pure contract above remains unit-testable
# in a lightweight local interpreter.


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_text_sha256(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _json_ready(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _atomic_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)
    json.loads(path.read_text(encoding="utf-8"))
    return sha256_file(path)


def _runtime_imports(project_root: Path) -> dict[str, object]:
    root = str(project_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import numpy as np
    import pyarrow
    import pyarrow.parquet as pq
    import torch
    from robust_mm.encoders.cache import (
        EmbeddingCacheKey,
        concatenate_embedding_shards,
        validate_cache_metadata,
    )
    from robust_mm.evaluation.task_metrics import (
        MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        evaluate_fashion,
        evaluate_mmimdb,
        evaluate_n24news,
        select_global_multilabel_threshold,
    )
    from robust_mm.models.early_fusion import EarlyFusionClassifier, load_early_fusion_config
    from robust_mm.training.roles import load_training_role_manifest

    return {
        "np": np,
        "pyarrow": pyarrow,
        "pq": pq,
        "torch": torch,
        "EmbeddingCacheKey": EmbeddingCacheKey,
        "concatenate_embedding_shards": concatenate_embedding_shards,
        "validate_cache_metadata": validate_cache_metadata,
        "MMIMDB_MODELING_LABEL_SPACE_IDENTITY": MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        "evaluate_fashion": evaluate_fashion,
        "evaluate_mmimdb": evaluate_mmimdb,
        "evaluate_n24news": evaluate_n24news,
        "select_global_multilabel_threshold": select_global_multilabel_threshold,
        "EarlyFusionClassifier": EarlyFusionClassifier,
        "load_early_fusion_config": load_early_fusion_config,
        "load_training_role_manifest": load_training_role_manifest,
    }


def verify_training_source_record(project_root: Path) -> dict[str, object]:
    path = project_root / TRAINING_SOURCE_RECORD_PATH
    if sha256_file(path) != TRAINING_SOURCE_RECORD_SHA256:
        raise ValueError("D2 training-source record SHA-256 mismatch")
    record = json.loads(path.read_text(encoding="utf-8"))
    checked = []
    for group in ("source_files", "frozen_authorities"):
        for row in record[group]:
            source = project_root / str(row["path"])
            observed = sha256_file(source)
            if observed != row["sha256"]:
                raise ValueError(f"D2 bound source mismatch: {row['path']}")
            checked.append({"path": row["path"], "sha256": observed, "role": group})
    return {
        "record_path": str(TRAINING_SOURCE_RECORD_PATH).replace("\\", "/"),
        "record_sha256": TRAINING_SOURCE_RECORD_SHA256,
        "verified_files": checked,
    }


def runtime_probe(project_root: Path, *, require_cuda: bool) -> dict[str, object]:
    runtime = _runtime_imports(project_root)
    torch, np, pyarrow = runtime["torch"], runtime["np"], runtime["pyarrow"]
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"D2 requires Python 3.12; found {sys.version.split()[0]}")
    cuda = bool(torch.cuda.is_available())
    if require_cuda and not cuda:
        raise RuntimeError("D2 production requires CUDA")
    gpu = torch.cuda.get_device_name(0) if cuda else None
    if require_cuda and gpu != "Tesla T4":
        raise RuntimeError(f"D2 production requires Tesla T4; found {gpu!r}")
    versions = {
        "torch": str(torch.__version__).split("+")[0],
        "numpy": str(np.__version__),
        "pyarrow": str(pyarrow.__version__),
    }
    expected = {"torch": "2.11.0", "numpy": "2.5.4", "pyarrow": "23.0.1"}
    if versions != expected:
        raise RuntimeError(f"D2 environment mismatch: expected {expected}, found {versions}")
    memory = None
    try:
        memory = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        pass
    return {
        "status": "PASS",
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "gpu": gpu,
        "host_memory_bytes": memory,
        "verified_package_versions": versions,
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "default_dtype": str(torch.get_default_dtype()),
        "precision_contract": "unmodified accepted T4 PyTorch defaults",
    }


def _load_packet046_authority(project_root: Path, runtime: Mapping[str, object]) -> dict[str, object]:
    summary_path = project_root / PACKET046_SUMMARY_PATH
    if sha256_file(summary_path) != PACKET046_SUMMARY_SHA256:
        raise ValueError("frozen Packet 046 production summary SHA-256 mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, object]] = {}
    for dataset in DATASETS:
        matches = [
            row
            for row in summary["runs"]
            if row.get("dataset") == dataset
            and row.get("model") == "early_fusion"
            and int(row.get("seed", -1)) == 17
        ]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one Packet 046 authority row for {dataset}")
        row = dict(matches[0])
        if dict(row["role_counts"]) != EXPECTED_ROLE_COUNTS[dataset]:
            raise ValueError(f"Packet 046 role counts differ for {dataset}")
        role_path = project_root / f"results/runs/role_manifests/{dataset}_production_roles_v1.json"
        roles = runtime["load_training_role_manifest"](
            role_path, expected_sha256=str(row["role_manifest_sha256"])
        )
        rows[dataset] = {"summary_row": row, "roles": roles, "role_path": role_path}
    return {"summary_path": summary_path, "summary_sha256": PACKET046_SUMMARY_SHA256, "datasets": rows}


def _open_clean_cache(
    project_root: Path,
    dataset: str,
    modality: str,
    split: str,
    digest: str,
    runtime: Mapping[str, object],
):
    assert_validation_only_paths([split])
    cache_dir = project_root / "cache/embeddings" / dataset / digest
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = runtime["EmbeddingCacheKey"](**manifest["identity"])
    cache = runtime["validate_cache_metadata"](
        cache_dir, key, tuple(str(value) for value in manifest["ordered_sample_ids"])
    )
    complete = runtime["concatenate_embedding_shards"](cache)
    if not complete.availability_mask.all().item():
        raise ValueError(f"{dataset} clean {modality} {split} cache contains unavailable rows")
    return complete


def _load_targets(
    project_root: Path, dataset: str, runtime: Mapping[str, object]
) -> dict[str, dict[str, object]]:
    path = project_root / "data/processed" / dataset / "metadata.parquet"
    assert_validation_only_paths([path])
    columns = ["sample_id", "split"]
    target_column = "target_vector" if dataset == "mmimdb" else ("label_index" if dataset == "fashion" else "label_id")
    columns.append(target_column)
    table = runtime["pq"].read_table(
        path, columns=columns, filters=[("split", "in", ["train", "validation"])]
    )
    data = table.to_pydict()
    raw_indices = None
    if dataset == "mmimdb":
        label_map = json.loads(
            (project_root / "data/processed/mmimdb/label_map.json").read_text(encoding="utf-8")
        )
        raw_indices = tuple(label_map["historical_gmu_modeling_projection"]["raw_indices"])
    result: dict[str, dict[str, object]] = {"train": {}, "validation": {}}
    for index in range(table.num_rows):
        split = str(data["split"][index])
        if split not in result:
            raise ValueError("predicate-filtered target table returned forbidden split")
        sample_id = str(data["sample_id"][index])
        value = data[target_column][index]
        if dataset == "mmimdb":
            assert raw_indices is not None
            value = tuple(int(value[item]) for item in raw_indices)
        else:
            value = int(value)
        result[split][sample_id] = value
    return result


def load_validation_bundle(
    project_root: Path, dataset: str, authority: Mapping[str, object], runtime: Mapping[str, object]
) -> dict[str, object]:
    record = authority["datasets"][dataset]
    row = record["summary_row"]
    caches: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    for modality in caches:
        for split in ("train", "validation"):
            digest = str(row["cache_digests"][modality][split])
            caches[modality][split] = _open_clean_cache(
                project_root, dataset, modality, split, digest, runtime
            )
    for split in ("train", "validation"):
        if tuple(caches["image"][split].sample_ids) != tuple(caches["text"][split].sample_ids):
            raise ValueError(f"{dataset} image/text cache order differs for {split}")
    targets = _load_targets(project_root, dataset, runtime)
    for split in ("train", "validation"):
        cache_ids = tuple(str(value) for value in caches["image"][split].sample_ids)
        if set(cache_ids) != set(targets[split]):
            raise ValueError(f"{dataset} {split} cache/target membership differs")
    roles = record["roles"]
    if set(roles.assignment_map) != set(targets["train"]):
        raise ValueError(f"{dataset} training role membership differs from targets")
    head_ids = tuple(item.sample_id for item in roles.assignments if item.role == "head_fit")
    if len(head_ids) != EXPECTED_ROLE_COUNTS[dataset]["head_fit"]:
        raise ValueError(f"{dataset} head_fit count mismatch")
    return {
        "dataset": dataset,
        "roles": roles,
        "role_path": record["role_path"],
        "role_sha256": roles.sha256,
        "caches": caches,
        "targets": targets,
        "head_ids": head_ids,
        "validation_ids": tuple(str(value) for value in caches["image"]["validation"].sample_ids),
        "cache_digests": row["cache_digests"],
    }


def _model(project_root: Path, dataset: str, runtime: Mapping[str, object]):
    config = runtime["load_early_fusion_config"](
        project_root / "configs/models/early_fusion.yaml", dataset_id=dataset
    )
    return runtime["EarlyFusionClassifier"](config, seed=101)


def _batch(
    bundle: Mapping[str, object], sample_ids: Sequence[str], *, split: str, device, runtime: Mapping[str, object]
):
    torch = runtime["torch"]
    image_cache = bundle["caches"]["image"][split]
    text_cache = bundle["caches"]["text"][split]
    positions = {str(sample_id): index for index, sample_id in enumerate(image_cache.sample_ids)}
    indices = torch.tensor([positions[str(sample_id)] for sample_id in sample_ids], dtype=torch.int64)
    image = image_cache.embeddings.index_select(0, indices).to(device=device, dtype=torch.float32)
    text = text_cache.embeddings.index_select(0, indices).to(device=device, dtype=torch.float32)
    availability = torch.ones((len(sample_ids), 2), dtype=torch.bool, device=device)
    target_values = [bundle["targets"][split][str(sample_id)] for sample_id in sample_ids]
    target_dtype = torch.float32 if bundle["dataset"] == "mmimdb" else torch.int64
    targets = torch.tensor(target_values, dtype=target_dtype, device=device)
    return image, text, availability, targets


def _metric(
    dataset: str,
    logits,
    targets,
    sample_ids: Sequence[str],
    runtime: Mapping[str, object],
) -> tuple[float, float | None, object]:
    np_logits = logits.numpy()
    if dataset == "fashion":
        result = runtime["evaluate_fashion"](
            np_logits, targets, sample_ids=sample_ids, split="validation"
        )
        return float(result.metrics[result.primary_metric_name]), None, result
    if dataset == "n24news":
        result = runtime["evaluate_n24news"](
            np_logits, targets, sample_ids=sample_ids, split="validation"
        )
        return float(result.metrics[result.primary_metric_name]), None, result
    identity = runtime["MMIMDB_MODELING_LABEL_SPACE_IDENTITY"]
    selection = runtime["select_global_multilabel_threshold"](
        targets,
        np_logits,
        THRESHOLD_GRID,
        split="validation",
        label_space_identity=identity,
    )
    result = runtime["evaluate_mmimdb"](
        np_logits,
        targets,
        sample_ids=sample_ids,
        split="validation",
        label_space_identity=identity,
        threshold=selection.threshold,
    )
    return float(result.metrics[result.primary_metric_name]), float(selection.threshold), result


def _validate(model, bundle: Mapping[str, object], *, device, runtime: Mapping[str, object]):
    torch = runtime["torch"]
    ids = bundle["validation_ids"]
    logits = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids), 512):
            part = ids[start : start + 512]
            image, text, availability, _ = _batch(bundle, part, split="validation", device=device, runtime=runtime)
            logits.append(model(image, text, availability_mask=availability).logits.detach().cpu())
    joined = torch.cat(logits, dim=0)
    targets = [bundle["targets"]["validation"][sample_id] for sample_id in ids]
    metric, threshold, result = _metric(str(bundle["dataset"]), joined, targets, ids, runtime)
    return metric, threshold, joined, targets, result


def _rng_state(runtime: Mapping[str, object]) -> dict[str, object]:
    torch, np = runtime["torch"], runtime["np"]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: Mapping[str, object], runtime: Mapping[str, object]) -> None:
    torch, np = runtime["torch"], runtime["np"]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _atomic_torch_save(path: Path, payload: object, runtime: Mapping[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    runtime["torch"].save(payload, temporary)
    temporary.replace(path)
    return sha256_file(path)


def _run_dir(output_root: Path, context_id: str) -> Path:
    return output_root / "runs" / context_id.replace("::", "__")


def _pair_init_path(output_root: Path, row: Mapping[str, object]) -> Path:
    return output_root / "pair_initializations" / f"{row['dataset']}__recipe-{row['recipe']}__seed-101.pt"


def _ensure_pair_initialization(
    project_root: Path,
    output_root: Path,
    row: Mapping[str, object],
    runtime: Mapping[str, object],
) -> tuple[Path, str]:
    path = _pair_init_path(output_root, row)
    model = _model(project_root, str(row["dataset"]), runtime)
    expected = {
        "schema": {"name": "d2_paired_initialization", "version": 1},
        "pair_identity": pair_identity(row),
        "dataset": row["dataset"],
        "recipe": row["recipe"],
        "seed": 101,
        "model_state": model.state_dict(),
    }
    if path.is_file():
        actual = runtime["torch"].load(path, map_location="cpu", weights_only=False)
        for field in ("schema", "pair_identity", "dataset", "recipe", "seed"):
            if actual[field] != expected[field]:
                raise ValueError(f"paired initialization identity mismatch: {field}")
        expected_names = set(expected["model_state"])
        if set(actual["model_state"]) != expected_names:
            raise ValueError("paired initialization tensor inventory mismatch")
    else:
        _atomic_torch_save(path, expected, runtime)
    return path, sha256_file(path)


def _context_identity(
    row: Mapping[str, object], bundle: Mapping[str, object], *, runtime_sha256: str, inventory_sha256: str, pair_sha256: str
) -> dict[str, object]:
    return {
        "schema": {"name": "d2_qualification_context_identity", "version": 1},
        "context": dict(row),
        "pair_identity": pair_identity(row),
        "pair_initialization_sha256": pair_sha256,
        "runtime_source_sha256": runtime_sha256,
        "context_inventory_sha256": inventory_sha256,
        "packet046_summary_sha256": PACKET046_SUMMARY_SHA256,
        "training_source_record_sha256": TRAINING_SOURCE_RECORD_SHA256,
        "role_manifest_sha256": bundle["role_sha256"],
        "cache_digests": bundle["cache_digests"],
        "training_order_sha256": ordered_text_sha256(bundle["head_ids"]),
        "validation_order_sha256": ordered_text_sha256(bundle["validation_ids"]),
        "held_out_test_accessed": False,
    }


def _save_validation_payload(
    path: Path,
    *,
    context_id: str,
    completed_epoch: int,
    metric: float,
    threshold: float | None,
    ids: Sequence[str],
    targets: object,
    logits,
    runtime: Mapping[str, object],
) -> str:
    payload = {
        "schema": {"name": "d2_validation_logits", "version": 1},
        "context_id": context_id,
        "completed_epoch": completed_epoch,
        "validation_macro_f1": metric,
        "threshold": threshold,
        "sample_ids": tuple(ids),
        "targets": targets,
        "logits": logits,
        "held_out_test_accessed": False,
    }
    return _atomic_torch_save(path, payload, runtime)


def _run_context(
    project_root: Path,
    output_root: Path,
    row: Mapping[str, object],
    bundle: Mapping[str, object],
    *,
    inventory_sha256: str,
    runtime: Mapping[str, object],
) -> dict[str, object]:
    torch, np = runtime["torch"], runtime["np"]
    run_dir = _run_dir(output_root, str(row["context_id"]))
    result_path = run_dir / "result.json"
    history_path = run_dir / "training_history.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        audit_history(row, history)
        return result
    pair_path, pair_sha = _ensure_pair_initialization(project_root, output_root, row, runtime)
    identity = _context_identity(
        row,
        bundle,
        runtime_sha256=sha256_file(Path(__file__)),
        inventory_sha256=inventory_sha256,
        pair_sha256=pair_sha,
    )
    identity_path = run_dir / "context_identity.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("resume context identity mismatch")
    else:
        _atomic_json(identity_path, identity)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _model(project_root, str(row["dataset"]), runtime)
    initial = torch.load(pair_path, map_location="cpu", weights_only=False)
    model.load_state_dict(initial["model_state"], strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(row["learning_rate"]),
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        amsgrad=False,
    )
    cap = int(row["epoch_cap"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cap, eta_min=0.0)
    criterion = torch.nn.BCEWithLogitsLoss() if row["dataset"] == "mmimdb" else torch.nn.CrossEntropyLoss()
    checkpoints = run_dir / "checkpoints"
    last_path = checkpoints / "last.pt"
    history: list[dict[str, object]] = []
    completed = 0
    best_metric: float | None = None
    best_epoch: int | None = None
    best_threshold: float | None = None
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(101)
    if last_path.is_file():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["context_identity"] != identity:
            raise ValueError("checkpoint scientific identity mismatch")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        _restore_rng_state(saved["rng_state"], runtime)
        completed = int(saved["completed_epoch"])
        history = list(saved["history"])
        best_metric = saved["best_validation_macro_f1"]
        best_epoch = saved["best_epoch"]
        best_threshold = saved["best_threshold"]
        if json.loads(history_path.read_text(encoding="utf-8")) != history:
            raise ValueError("checkpoint/history continuity mismatch")
    else:
        metric0, threshold0, logits0, targets0, _ = _validate(
            model, bundle, device=device, runtime=runtime
        )
        best_metric, best_epoch, best_threshold = metric0, 0, threshold0
        history = [{
            "completed_epoch": 0,
            "training_loss": None,
            "validation_macro_f1": metric0,
            "validation_threshold": threshold0,
            "validation_improved": True,
            "learning_rate_after_epoch": float(row["learning_rate"]),
            "training_sample_count": len(bundle["head_ids"]),
            "validation_sample_count": len(bundle["validation_ids"]),
            "elapsed_seconds": 0.0,
        }]
        _save_validation_payload(
            run_dir / "validation_epoch0.pt",
            context_id=str(row["context_id"]),
            completed_epoch=0,
            metric=metric0,
            threshold=threshold0,
            ids=bundle["validation_ids"],
            targets=targets0,
            logits=logits0,
            runtime=runtime,
        )
        _save_validation_payload(
            run_dir / "validation_best.pt",
            context_id=str(row["context_id"]),
            completed_epoch=0,
            metric=metric0,
            threshold=threshold0,
            ids=bundle["validation_ids"],
            targets=targets0,
            logits=logits0,
            runtime=runtime,
        )
        _atomic_json(history_path, history)
        checkpoint0 = {
            "schema": {"name": "d2_qualification_checkpoint", "version": 1},
            "context_identity": identity,
            "completed_epoch": 0,
            "best_epoch": 0,
            "best_validation_macro_f1": metric0,
            "best_threshold": threshold0,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(runtime),
            "history": history,
            "held_out_test_accessed": False,
        }
        _atomic_torch_save(checkpoints / "best.pt", checkpoint0, runtime)

    started = time.time()
    train_ids = bundle["head_ids"]
    batches = fixed_batches(train_ids, batch_size=64)
    while completed < cap:
        epoch = completed + 1
        model.train(True)
        loss_sum = 0.0
        consumed = 0
        for ids in batches:
            image, text, availability, targets = _batch(
                bundle, ids, split="train", device=device, runtime=runtime
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(image, text, availability_mask=availability)
            task_loss = criterion(output.logits, targets)
            if row["path"] == "lambda-zero":
                # The intervention branch is executed, while lambda=0 keeps the
                # scientific objective exactly equal to the ordinary task loss.
                auxiliary_loss = output.z_image.sum() * 0.0 + output.z_text.sum() * 0.0
                loss = task_loss + float(row["alignment_lambda"]) * auxiliary_loss
            else:
                loss = task_loss
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(ids)
            consumed += len(ids)
        scheduler.step()
        metric, threshold, logits, validation_targets, _ = _validate(
            model, bundle, device=device, runtime=runtime
        )
        improved = metric > float(best_metric)
        if improved:
            best_metric, best_epoch, best_threshold = metric, epoch, threshold
        completed = epoch
        history.append({
            "completed_epoch": epoch,
            "training_loss": loss_sum / consumed,
            "validation_macro_f1": metric,
            "validation_threshold": threshold,
            "validation_improved": improved,
            "learning_rate_after_epoch": float(scheduler.get_last_lr()[0]),
            "training_sample_count": len(train_ids),
            "validation_sample_count": len(bundle["validation_ids"]),
            "elapsed_seconds": time.time() - started,
        })
        _save_validation_payload(
            run_dir / "validation_last.pt",
            context_id=str(row["context_id"]),
            completed_epoch=epoch,
            metric=metric,
            threshold=threshold,
            ids=bundle["validation_ids"],
            targets=validation_targets,
            logits=logits,
            runtime=runtime,
        )
        checkpoint = {
            "schema": {"name": "d2_qualification_checkpoint", "version": 1},
            "context_identity": identity,
            "completed_epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "best_threshold": best_threshold,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(runtime),
            "history": history,
            "held_out_test_accessed": False,
        }
        _atomic_torch_save(last_path, checkpoint, runtime)
        if improved:
            _atomic_torch_save(checkpoints / "best.pt", checkpoint, runtime)
            _save_validation_payload(
                run_dir / "validation_best.pt",
                context_id=str(row["context_id"]),
                completed_epoch=epoch,
                metric=metric,
                threshold=threshold,
                ids=bundle["validation_ids"],
                targets=validation_targets,
                logits=logits,
                runtime=runtime,
            )
        if epoch % 5 == 0:
            _atomic_torch_save(checkpoints / "periodic" / f"epoch_{epoch:03d}.pt", checkpoint, runtime)
        _atomic_json(history_path, history)
        _atomic_json(run_dir / "run_state.json", {
            "status": "complete" if completed == cap else "running",
            "context_id": row["context_id"],
            "completed_epoch": completed,
            "epoch_cap": cap,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "held_out_test_accessed": False,
        })
    audit_history(row, history)
    last_validation = torch.load(run_dir / "validation_last.pt", map_location="cpu", weights_only=False)
    best_validation = torch.load(run_dir / "validation_best.pt", map_location="cpu", weights_only=False)
    result = {
        "schema": {"name": "d2_qualification_context_result", "version": 1},
        "context_id": row["context_id"],
        "dataset": row["dataset"],
        "recipe": row["recipe"],
        "path": row["path"],
        "state": "complete",
        "completed_epoch": completed,
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_metric),
        "last_validation_macro_f1": float(last_validation["validation_macro_f1"]),
        "selected_threshold": best_threshold,
        "last_threshold": last_validation["threshold"],
        "validation_ids": list(bundle["validation_ids"]),
        "validation_targets": _json_ready(best_validation["targets"]),
        "best_checkpoint_sha256": sha256_file(checkpoints / "best.pt"),
        "last_checkpoint_sha256": sha256_file(last_path),
        "history_sha256": sha256_file(history_path),
        "validation_best_sha256": sha256_file(run_dir / "validation_best.pt"),
        "validation_last_sha256": sha256_file(run_dir / "validation_last.pt"),
        "learning_sanity": learning_sanity(history),
        "held_out_test_accessed": False,
    }
    _atomic_json(result_path, result)
    return result


class SingleWriterLock(AbstractContextManager):
    def __init__(self, path: Path, *, owner: str):
        self.path = path
        self.owner = owner

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "owner": self.owner})
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(f"D2 writer lock already exists: {self.path}") from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        return False


def _pair_audit(output_root: Path, ordinary: Mapping[str, object], aligned: Mapping[str, object], runtime: Mapping[str, object]) -> dict[str, object]:
    torch = runtime["torch"]
    ordinary_dir = _run_dir(output_root, str(ordinary["context_id"]))
    aligned_dir = _run_dir(output_root, str(aligned["context_id"]))
    ordinary_result = json.loads((ordinary_dir / "result.json").read_text(encoding="utf-8"))
    aligned_result = json.loads((aligned_dir / "result.json").read_text(encoding="utf-8"))
    ordinary_best = torch.load(ordinary_dir / "validation_best.pt", map_location="cpu", weights_only=False)
    aligned_best = torch.load(aligned_dir / "validation_best.pt", map_location="cpu", weights_only=False)
    ordinary_last = torch.load(ordinary_dir / "validation_last.pt", map_location="cpu", weights_only=False)
    aligned_last = torch.load(aligned_dir / "validation_last.pt", map_location="cpu", weights_only=False)
    check = audit_pair_equivalence(
        ordinary_result,
        aligned_result,
        ordinary_logits=ordinary_best["logits"].tolist(),
        lambda_zero_logits=aligned_best["logits"].tolist(),
    )
    check["last_validation_logit_max_abs_error"] = _matrix_max_abs_error(
        ordinary_last["logits"].tolist(), aligned_last["logits"].tolist()
    )
    check["ordinary_context_id"] = ordinary["context_id"]
    check["lambda_zero_context_id"] = aligned["context_id"]
    check["paired_initialization_sha256"] = sha256_file(_pair_init_path(output_root, ordinary))
    check["held_out_test_accessed"] = False
    path = output_root / "pair_audits" / f"{ordinary['dataset']}__recipe-{ordinary['recipe']}.json"
    _atomic_json(path, check)
    return check


def _live_writers() -> list[dict[str, object]]:
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    matches = []
    for item in proc.iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            command = (item / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "d2_qualification_runtime.py" in command and "run-all" in command:
            matches.append({"pid": int(item.name), "command": command})
    return matches


def production_preflight(project_root: Path, output_root: Path) -> dict[str, object]:
    inventory_path = output_root / "context_inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory != build_context_inventory():
        raise ValueError("published D2 inventory differs from current source contract")
    if (output_root / "d2_qualification.writer.lock").exists():
        raise RuntimeError("D2 writer lock already exists")
    live = _live_writers()
    if live:
        raise RuntimeError(f"D2 writer already active: {live}")
    runtime = _runtime_imports(project_root)
    probe = runtime_probe(project_root, require_cuda=True)
    source_record = verify_training_source_record(project_root)
    authority = _load_packet046_authority(project_root, runtime)
    datasets = {}
    for dataset in DATASETS:
        bundle = load_validation_bundle(project_root, dataset, authority, runtime)
        datasets[dataset] = {
            "head_fit_count": len(bundle["head_ids"]),
            "validation_count": len(bundle["validation_ids"]),
            "role_manifest_sha256": bundle["role_sha256"],
            "training_order_sha256": ordered_text_sha256(bundle["head_ids"]),
            "validation_order_sha256": ordered_text_sha256(bundle["validation_ids"]),
            "cache_digests": bundle["cache_digests"],
        }
    return {
        "schema": {"name": "d2_qualification_preflight", "version": 1},
        "status": "PASS",
        "runtime": probe,
        "training_source_record": source_record,
        "packet046_summary_sha256": authority["summary_sha256"],
        "datasets": datasets,
        "context_inventory_sha256": sha256_file(inventory_path),
        "writer_count": 0,
        "held_out_test_accessed": False,
    }


def run_all(project_root: Path, output_root: Path) -> dict[str, object]:
    inventory_path = output_root / "context_inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory != build_context_inventory():
        raise ValueError("published D2 inventory differs from current source contract")
    inventory_sha = sha256_file(inventory_path)
    runtime = _runtime_imports(project_root)
    authority = _load_packet046_authority(project_root, runtime)
    bundles: dict[str, object] = {}
    with SingleWriterLock(output_root / "d2_qualification.writer.lock", owner="run-all"):
        for pair_index, dataset in enumerate(DATASETS):
            if dataset not in bundles:
                bundles[dataset] = load_validation_bundle(project_root, dataset, authority, runtime)
            for recipe_index, recipe in enumerate(RECIPES):
                pair = [
                    row for row in inventory["contexts"]
                    if row["dataset"] == dataset and row["recipe"] == recipe
                ]
                ordinary = next(row for row in pair if row["path"] == "ordinary")
                aligned = next(row for row in pair if row["path"] == "lambda-zero")
                for mode_index, row in enumerate((ordinary, aligned), start=1):
                    _atomic_json(output_root / "queue_state.json", {
                        "status": "running",
                        "pair_position": pair_index * 2 + recipe_index + 1,
                        "total_pairs": 6,
                        "context_in_pair": mode_index,
                        "context_id": row["context_id"],
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "held_out_test_accessed": False,
                    })
                    _run_context(
                        project_root,
                        output_root,
                        row,
                        bundles[dataset],
                        inventory_sha256=inventory_sha,
                        runtime=runtime,
                    )
                audit = _pair_audit(output_root, ordinary, aligned, runtime)
                if audit["status"] != "PASS":
                    raise RuntimeError(f"paired equivalence failed for {dataset} recipe {recipe}")
        _atomic_json(output_root / "queue_state.json", {
            "status": "complete",
            "completed_contexts": 12,
            "completed_pairs": 6,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "held_out_test_accessed": False,
        })
    return {"status": "complete", "completed_contexts": 12, "completed_pairs": 6, "held_out_test_accessed": False}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run-all", "status"):
        item = sub.add_parser(name)
        item.add_argument("--project-root", type=Path, required=True)
        item.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    if args.command == "preflight":
        report = production_preflight(project_root, output_root)
        _atomic_json(output_root / "production_preflight.json", report)
    elif args.command == "run-all":
        report = run_all(project_root, output_root)
    else:
        queue = output_root / "queue_state.json"
        report = json.loads(queue.read_text(encoding="utf-8")) if queue.is_file() else {"status": "not_started"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
