"""Runtime for the bounded Priority 4 D1 Fashion validation-only study.

All heavyweight imports are deferred so contract tests remain runnable without
PyTorch.  Production reads only the frozen Fashion training and outer-
validation memberships; held-out payloads are outside this runtime's API.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import d1_validation_training as contract


def assert_validation_only_paths(paths: Sequence[str | Path]) -> None:
    for value in paths:
        normalized = str(value).replace("\\", "/").casefold()
        parts = {part for part in normalized.split("/") if part}
        if "test" in parts or "held_out" in parts or "held-out" in parts:
            raise ValueError(f"held-out/test input is forbidden in D1: {value}")


class SingleWriterLock(AbstractContextManager["SingleWriterLock"]):
    def __init__(self, path: Path, *, owner: str) -> None:
        self.path = Path(path)
        self.owner = owner
        self.acquired = False

    def __enter__(self) -> "SingleWriterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = contract.canonical_json_bytes(
            {
                "schema": {"name": "priority4_d1_writer_lock", "version": 1},
                "owner": self.owner,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(f"D1 writer lock already exists: {self.path}") from error
        try:
            os.write(descriptor, payload)
        finally:
            os.close(descriptor)
        self.acquired = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False


def _require_sha256(value: object, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def build_context_identity(
    row: Mapping[str, object],
    *,
    inventory_sha256: str,
    execution_contract_sha256: str,
    runtime_source_sha256: str,
) -> dict[str, object]:
    family = str(row["family"])
    payload: dict[str, object] = {
        "schema": {"name": "priority4_d1_context_identity", "version": 1},
        "context": dict(row),
        "fitting_role": contract.ROLE_BY_FAMILY[family],
        "model_implementation": contract.MODEL_BY_FAMILY[family],
        "inventory_sha256": _require_sha256(inventory_sha256, "inventory SHA-256"),
        "execution_contract_sha256": _require_sha256(execution_contract_sha256, "execution-contract SHA-256"),
        "runtime_source_sha256": _require_sha256(runtime_source_sha256, "runtime-source SHA-256"),
        "role_manifest_sha256": contract.ROLE_MANIFEST_SHA256,
        "split_manifest_sha256": contract.SPLIT_MANIFEST_SHA256,
        "cache_keys": dict(contract.CACHE_KEYS),
        "held_out_test_access": "forbidden",
    }
    payload["identity_sha256"] = contract.ordered_text_sha256(
        [contract.canonical_json_bytes(payload).decode("utf-8").rstrip("\n")]
    )
    return payload


def audit_completed_run(
    row: Mapping[str, object], result: Mapping[str, object], history: Sequence[Mapping[str, object]]
) -> None:
    cap = int(row["epoch_cap"])
    if result.get("context_id") != row.get("context_id") or result.get("state") != "complete":
        raise ValueError("completed-run identity/state mismatch")
    if result.get("held_out_test_accessed") is not False:
        raise ValueError("completed run reports held-out access")
    if int(result.get("completed_epoch", -1)) != cap:
        raise ValueError("completed run stopped before its fixed epoch cap")
    epochs = [int(item.get("completed_epoch", -1)) for item in history]
    if epochs != list(range(1, cap + 1)):
        raise ValueError("completed-run epoch history is incomplete or noncontiguous")
    for item in history:
        for field in ("training_loss", "validation_macro_f1"):
            if not math.isfinite(float(item[field])):
                raise ValueError(f"completed-run history contains non-finite {field}")
    best = max(float(item["validation_macro_f1"]) for item in history)
    best_epoch = next(
        int(item["completed_epoch"])
        for item in history
        if float(item["validation_macro_f1"]) == best
    )
    if int(result.get("best_epoch", -1)) != best_epoch or float(result.get("best_validation_macro_f1", float("nan"))) != best:
        raise ValueError("completed-run best checkpoint selection disagrees with history")


def _atomic_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(contract.canonical_json_bytes(payload))
    temporary.replace(path)
    reopened = json.loads(path.read_text(encoding="utf-8"))
    if reopened != payload:
        raise RuntimeError(f"JSON reopen verification failed: {path}")
    return contract.sha256_file(path)


def _runtime_imports(project_root: Path) -> dict[str, object]:
    root = str(project_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import numpy as np
    import pyarrow
    import pyarrow.parquet as pq
    import torch
    from robust_mm.evaluation.task_metrics import evaluate_fashion
    from robust_mm.models.early_fusion import EarlyFusionClassifier, load_early_fusion_config
    from robust_mm.models.unimodal import UnimodalProjectionClassifier, load_unimodal_head_config
    from robust_mm.training.roles import load_training_role_manifest
    from results.adaptive_fusion import packet057_production as packet057
    from results.final_h1_h3.packet062b import packet062b_training as packet062b

    return {
        "np": np,
        "pq": pq,
        "pyarrow": pyarrow,
        "torch": torch,
        "evaluate_fashion": evaluate_fashion,
        "EarlyFusionClassifier": EarlyFusionClassifier,
        "load_early_fusion_config": load_early_fusion_config,
        "UnimodalProjectionClassifier": UnimodalProjectionClassifier,
        "load_unimodal_head_config": load_unimodal_head_config,
        "load_training_role_manifest": load_training_role_manifest,
        "packet057": packet057,
        "packet062b": packet062b,
    }


def runtime_probe(project_root: Path, *, require_cuda: bool = True) -> dict[str, object]:
    runtime = _runtime_imports(project_root)
    torch, np, pyarrow = runtime["torch"], runtime["np"], runtime["pyarrow"]
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"D1 requires Python 3.12; found {sys.version.split()[0]}")
    cuda = bool(torch.cuda.is_available())
    if require_cuda and not cuda:
        raise RuntimeError("D1 production requires a CUDA Tesla T4 runtime")
    gpu = torch.cuda.get_device_name(0) if cuda else None
    if require_cuda and gpu != "Tesla T4":
        raise RuntimeError(f"D1 production requires Tesla T4; found {gpu!r}")
    versions = {
        "torch": str(torch.__version__).split("+")[0],
        "numpy": str(np.__version__),
        "pyarrow": str(pyarrow.__version__),
    }
    expected_versions = {"torch": "2.11.0", "numpy": "2.5.4", "pyarrow": "23.0.1"}
    if versions != expected_versions:
        raise RuntimeError(f"D1 verified environment mismatch: expected {expected_versions}, found {versions}")
    return {
        "status": "PASS",
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "gpu": gpu,
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "default_dtype": str(torch.get_default_dtype()),
        "verified_package_versions": versions,
        "precision_configuration": "unmodified PyTorch defaults; D1 sets no precision or determinism override",
    }


def _live_run_all_processes() -> list[dict[str, object]]:
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    matches: list[dict[str, object]] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except (OSError, PermissionError):
            continue
        if "d1_training_runtime.py" in command and "run-all" in command:
            matches.append({"pid": int(entry.name), "command": command})
    return matches


def _load_targets_validation_only(project_root: Path, runtime: Mapping[str, object]) -> dict[str, dict[str, int]]:
    pq = runtime["pq"]
    path = project_root / "data/processed/fashion/metadata.parquet"
    assert_validation_only_paths([path])
    table = pq.read_table(path, filters=[("split", "in", ["train", "validation"])])
    data = table.to_pydict()
    result: dict[str, dict[str, int]] = {"train": {}, "validation": {}}
    for index in range(table.num_rows):
        split = str(data["split"][index])
        if split not in result:
            raise ValueError("predicate-filtered target table returned a forbidden split")
        result[split][str(data["sample_id"][index])] = int(data["label_index"][index])
    if len(result["train"]) != 31_997 or len(result["validation"]) != 8_889:
        raise ValueError("Fashion train/validation target counts mismatch")
    return result


def load_validation_only_bundle(project_root: Path, *, seed: int) -> dict[str, object]:
    if seed not in (17, 23, 42):
        raise ValueError("D1 supports only development seeds 17, 23, and 42")
    runtime = _runtime_imports(project_root)
    packet062b = runtime["packet062b"]
    roles_path = project_root / "results/runs/role_manifests/fashion_production_roles_v1.json"
    roles = runtime["load_training_role_manifest"](roles_path, expected_sha256=contract.ROLE_MANIFEST_SHA256)
    if dict(roles.role_counts) != contract.EXPECTED_ROLE_COUNTS:
        raise ValueError("Fashion role counts mismatch")
    targets = _load_targets_validation_only(project_root, runtime)
    if set(roles.assignment_map) != set(targets["train"]):
        raise ValueError("Fashion role membership differs from filtered training targets")
    caches: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    for split in ("train", "validation"):
        ids = tuple(targets[split])
        for modality, width in (("image", 2048), ("text", 768)):
            key = contract.CACHE_KEYS[f"{split}_{modality}"]
            cache_path = project_root / "cache/embeddings/fashion" / key
            assert_validation_only_paths([cache_path])
            caches[modality][split] = packet062b.load_verified_cache(
                cache_path,
                expected_cache_key=key,
                expected_sample_ids=ids,
                expected_dimension=width,
            )
    producer_path = project_root / contract.PRODUCER_REGISTRY_PATH
    producer_payload = json.loads(producer_path.read_text(encoding="utf-8"))
    head_ids = tuple(item.sample_id for item in roles.assignments if item.role == "head_fit")
    gate_ids = tuple(item.sample_id for item in roles.assignments if item.role == "gate_fit")
    return {
        "dataset": "fashion",
        "seed": seed,
        "roles": roles,
        "targets": targets,
        "caches": caches,
        "clean": caches,
        "producer_payload": producer_payload,
        "head_ids": head_ids,
        "gate_ids": gate_ids,
        "corrupted": {"image": {}, "text": {}},
        "cache_keys": tuple(sorted(contract.CACHE_KEYS.values())),
    }


def _build_model(project_root: Path, row: Mapping[str, object], bundle: Mapping[str, object], runtime: Mapping[str, object]):
    family, seed = str(row["family"]), int(row["seed"])
    if family in ("image_unimodal", "text_unimodal"):
        modality = family.removesuffix("_unimodal")
        config = runtime["load_unimodal_head_config"](
            project_root / "configs/models/unimodal.yaml", dataset_id="fashion", modality=modality
        )
        return runtime["UnimodalProjectionClassifier"](config, seed=seed)
    if family == "early_fusion":
        config = runtime["load_early_fusion_config"](
            project_root / "configs/models/early_fusion.yaml", dataset_id="fashion"
        )
        return runtime["EarlyFusionClassifier"](config, seed=seed)
    if family == "adaptive_fusion":
        packet057 = runtime["packet057"]
        context057 = packet057.Context("fashion", "clean", seed, "full")
        model, _ = packet057._build_model(project_root, context057, bundle)
        return model
    raise ValueError(f"unsupported D1 family: {family}")


def _role_ids(row: Mapping[str, object], bundle: Mapping[str, object]) -> tuple[str, ...]:
    role = contract.ROLE_BY_FAMILY[str(row["family"])]
    ids = tuple(item.sample_id for item in bundle["roles"].assignments if item.role == role)
    expected = contract.EXPECTED_ROLE_COUNTS[role]
    if len(ids) != expected:
        raise ValueError(f"{role} membership count mismatch")
    return ids


def _forward_logits(model, family: str, image, text, availability):
    if family == "image_unimodal":
        return model(image, availability_mask=availability).logits
    if family == "text_unimodal":
        return model(text, availability_mask=availability).logits
    if family == "early_fusion":
        return model(image, text, availability_mask=availability).logits
    if family == "adaptive_fusion":
        return model(image, text, availability_mask=availability).logits
    raise ValueError(f"unsupported D1 family: {family}")


def _batch(bundle: Mapping[str, object], sample_ids: Sequence[str], *, split: str, device, runtime: Mapping[str, object]):
    torch = runtime["torch"]
    image_cache = bundle["caches"]["image"][split]
    text_cache = bundle["caches"]["text"][split]
    positions = {sample_id: index for index, sample_id in enumerate(image_cache.sample_ids)}
    indices = [positions[sample_id] for sample_id in sample_ids]
    image = image_cache.embeddings[indices].to(device=device, dtype=torch.float32)
    text = text_cache.embeddings[indices].to(device=device, dtype=torch.float32)
    availability = torch.ones((len(indices), 2), dtype=torch.bool, device=device)
    targets = torch.tensor(
        [bundle["targets"][split][sample_id] for sample_id in sample_ids],
        dtype=torch.int64,
        device=device,
    )
    return image, text, availability, targets


def _validation(model, row: Mapping[str, object], bundle: Mapping[str, object], *, device, runtime: Mapping[str, object]):
    torch = runtime["torch"]
    ids = tuple(bundle["caches"]["image"]["validation"].sample_ids)
    logits = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids), 256):
            batch_ids = ids[start : start + 256]
            image, text, availability, _ = _batch(bundle, batch_ids, split="validation", device=device, runtime=runtime)
            logits.append(_forward_logits(model, str(row["family"]), image, text, availability).detach().cpu())
    joined = torch.cat(logits, dim=0)
    targets = [bundle["targets"]["validation"][sample_id] for sample_id in ids]
    result = runtime["evaluate_fashion"](joined.numpy(), targets, sample_ids=ids, split="validation")
    return float(result.metrics[result.primary_metric_name]), joined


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
    return contract.sha256_file(path)


def _context_dir(output_root: Path, context_id: str) -> Path:
    return output_root / "runs" / context_id.replace("::", "__")


def run_context(
    *,
    project_root: Path,
    output_root: Path,
    row: Mapping[str, object],
    inventory_sha256: str,
    execution_contract_sha256: str,
    max_epochs: int | None = None,
) -> dict[str, object]:
    runtime = _runtime_imports(project_root)
    torch, np = runtime["torch"], runtime["np"]
    cap = int(row["epoch_cap"])
    target_epoch = cap if max_epochs is None else min(int(max_epochs), cap)
    if target_epoch < 1:
        raise ValueError("target epoch must be positive")
    runtime_source_sha = contract.sha256_file(Path(__file__))
    identity = build_context_identity(
        row,
        inventory_sha256=inventory_sha256,
        execution_contract_sha256=execution_contract_sha256,
        runtime_source_sha256=runtime_source_sha,
    )
    run_dir = _context_dir(output_root, str(row["context_id"]))
    checkpoints = run_dir / "checkpoints"
    periodic = checkpoints / "periodic"
    identity_path = run_dir / "context_identity.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("resume context identity mismatch")
    else:
        _atomic_json(identity_path, identity)

    result_path, history_path = run_dir / "result.json", run_dir / "training_history.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        audit_completed_run(row, result, history)
        return result

    bundle = load_validation_only_bundle(project_root, seed=int(row["seed"]))
    model = _build_model(project_root, row, bundle, runtime)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    parameters = (
        [parameter for _, parameter in model.named_trainable_parameters()]
        if str(row["family"]) == "adaptive_fusion"
        else list(model.parameters())
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(row["learning_rate"]),
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        amsgrad=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cap, eta_min=0.0)
    criterion = torch.nn.CrossEntropyLoss()
    completed, best_metric, best_epoch = 0, None, None
    history: list[dict[str, object]] = []
    last_path = checkpoints / "last.pt"
    if last_path.is_file():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved.get("context_identity") != identity:
            raise ValueError("checkpoint scientific identity mismatch")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        _restore_rng_state(saved["rng_state"], runtime)
        completed = int(saved["completed_epoch"])
        best_metric = saved["best_validation_macro_f1"]
        best_epoch = saved["best_epoch"]
        history = list(saved["history"])
        if history_path.is_file() and json.loads(history_path.read_text(encoding="utf-8")) != history:
            raise ValueError("checkpoint/history continuity mismatch")
        _atomic_json(history_path, history)
    else:
        seed = int(row["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    train_ids = _role_ids(row, bundle)
    family = str(row["family"])
    started = time.time()
    while completed < target_epoch:
        epoch = completed + 1
        model.train(True)
        loss_sum, consumed = 0.0, 0
        for start in range(0, len(train_ids), 64):
            ids = train_ids[start : start + 64]
            image, text, availability, targets = _batch(bundle, ids, split="train", device=device, runtime=runtime)
            optimizer.zero_grad(set_to_none=True)
            logits = _forward_logits(model, family, image, text, availability)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(ids)
            consumed += len(ids)
        scheduler.step()
        metric, validation_logits = _validation(model, row, bundle, device=device, runtime=runtime)
        improved = best_metric is None or metric > float(best_metric)
        if improved:
            best_metric, best_epoch = metric, epoch
        completed = epoch
        history.append(
            {
                "completed_epoch": epoch,
                "training_loss": loss_sum / consumed,
                "validation_macro_f1": metric,
                "validation_improved": improved,
                "learning_rate_after_epoch": float(scheduler.get_last_lr()[0]),
                "training_sample_count": len(train_ids),
                "validation_sample_count": len(bundle["targets"]["validation"]),
                "elapsed_seconds": time.time() - started,
            }
        )
        checkpoint = {
            "schema": {"name": "priority4_d1_checkpoint", "version": 1},
            "context_identity": identity,
            "completed_epoch": completed,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(runtime),
            "history": history,
            "batch_order_sha256": contract.ordered_text_sha256(train_ids),
            "held_out_test_accessed": False,
        }
        _atomic_torch_save(last_path, checkpoint, runtime)
        if improved:
            _atomic_torch_save(checkpoints / "best.pt", checkpoint, runtime)
        if epoch % 5 == 0:
            _atomic_torch_save(periodic / f"epoch_{epoch:03d}.pt", checkpoint, runtime)
        _atomic_json(history_path, history)
        _atomic_json(
            run_dir / "run_state.json",
            {
                "status": "complete" if completed == cap else "running",
                "context_id": row["context_id"],
                "completed_epoch": completed,
                "target_epoch": cap,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_metric,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "held_out_test_accessed": False,
            },
        )
    if completed < cap:
        return {
            "context_id": row["context_id"],
            "state": "partial",
            "completed_epoch": completed,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "held_out_test_accessed": False,
        }
    result = {
        "schema": {"name": "priority4_d1_context_result", "version": 1},
        "context_id": row["context_id"],
        "family": family,
        "seed": int(row["seed"]),
        "learning_rate": float(row["learning_rate"]),
        "epoch_cap": cap,
        "fitting_role": contract.ROLE_BY_FAMILY[family],
        "state": "complete",
        "completed_epoch": completed,
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_metric),
        "best_checkpoint_path": str((checkpoints / "best.pt").relative_to(project_root)),
        "best_checkpoint_sha256": contract.sha256_file(checkpoints / "best.pt"),
        "last_checkpoint_sha256": contract.sha256_file(last_path),
        "history_sha256": contract.sha256_file(history_path),
        "training_sample_count": len(train_ids),
        "validation_sample_count": len(bundle["targets"]["validation"]),
        "training_order_sha256": contract.ordered_text_sha256(train_ids),
        "validation_order_sha256": contract.ordered_text_sha256(tuple(bundle["targets"]["validation"])),
        "held_out_test_accessed": False,
    }
    audit_completed_run(row, result, history)
    _atomic_json(result_path, result)
    return result


def _screen_results(output_root: Path, inventory: Mapping[str, object]) -> list[dict[str, object]]:
    rows = []
    for context_row in inventory["contexts"]:
        if context_row["phase"] != "screen":
            continue
        path = _context_dir(output_root, str(context_row["context_id"])) / "result.json"
        if not path.is_file():
            raise FileNotFoundError(f"seed-17 screen result missing: {path}")
        result = json.loads(path.read_text(encoding="utf-8"))
        history = json.loads(path.with_name("training_history.json").read_text(encoding="utf-8"))
        audit_completed_run(context_row, result, history)
        rows.append(result)
    return rows


def run_all(project_root: Path, output_root: Path) -> dict[str, object]:
    inventory_path, execution_path = output_root / "context_inventory.json", output_root / "execution_contract.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if inventory != contract.build_context_inventory():
        raise ValueError("published D1 context inventory differs from source contract")
    reference = output_root / "reference_validation"
    if execution != contract.build_execution_contract(project_root, reference):
        raise ValueError("published D1 execution contract differs from source contract")
    inventory_sha, execution_sha = contract.sha256_file(inventory_path), contract.sha256_file(execution_path)
    lock = output_root / "d1_validation_training.writer.lock"
    with SingleWriterLock(lock, owner="run-all"):
        screen_contexts = [row for row in inventory["contexts"] if row["phase"] == "screen"]
        for index, row in enumerate(screen_contexts, start=1):
            _atomic_json(output_root / "queue_state.json", {"status": "running", "phase": "screen", "position": index, "total": 24, "context_id": row["context_id"], "held_out_test_accessed": False})
            run_context(project_root=project_root, output_root=output_root, row=row, inventory_sha256=inventory_sha, execution_contract_sha256=execution_sha)
        screens = _screen_results(output_root, inventory)
        resolved = contract.resolve_confirmation_contexts(inventory, screens)
        resolved_sha = _atomic_json(output_root / "resolved_context_inventory.json", resolved)
        _atomic_json(output_root / "selected_recipes.json", {"schema": {"name": "priority4_d1_selected_recipes", "version": 1}, "resolved_inventory_sha256": resolved_sha, "selected_recipes": resolved["selected_recipes"]})
        confirmations = [row for row in resolved["contexts"] if row["phase"] == "confirmation"]
        for index, row in enumerate(confirmations, start=1):
            _atomic_json(output_root / "queue_state.json", {"status": "running", "phase": "confirmation", "position": index, "total": 8, "context_id": row["context_id"], "held_out_test_accessed": False})
            run_context(project_root=project_root, output_root=output_root, row=row, inventory_sha256=resolved_sha, execution_contract_sha256=execution_sha)
        _atomic_json(output_root / "queue_state.json", {"status": "complete", "completed_contexts": 32, "held_out_test_accessed": False})
    return {"status": "complete", "completed_contexts": 32, "held_out_test_accessed": False}


def run_resume_smoke(project_root: Path, output_root: Path) -> dict[str, object]:
    """Exercise actual Early Fusion save/reload/resume in disposable storage."""
    runtime = _runtime_imports(project_root)
    torch = runtime["torch"]
    smoke_root = output_root / "smoke"
    config = runtime["load_early_fusion_config"](
        project_root / "configs/models/early_fusion.yaml", dataset_id="fashion"
    )
    generator = torch.Generator(device="cpu").manual_seed(20261118)
    image = torch.randn((16, 2048), generator=generator)
    text = torch.randn((16, 768), generator=generator)
    targets = torch.arange(16, dtype=torch.int64) % 8
    availability = torch.ones((16, 2), dtype=torch.bool)

    def construct():
        model = runtime["EarlyFusionClassifier"](config, seed=17)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
        return model, optimizer, scheduler

    def epoch(model, optimizer, scheduler) -> float:
        model.train(True)
        loss_sum = 0.0
        for start in range(0, 16, 4):
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                image[start : start + 4],
                text[start : start + 4],
                availability_mask=availability[start : start + 4],
            ).logits
            loss = torch.nn.functional.cross_entropy(logits, targets[start : start + 4])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        scheduler.step()
        return loss_sum / 4

    control_model, control_optimizer, control_scheduler = construct()
    control_history = [epoch(control_model, control_optimizer, control_scheduler) for _ in range(3)]

    resumed_model, resumed_optimizer, resumed_scheduler = construct()
    resumed_history = [epoch(resumed_model, resumed_optimizer, resumed_scheduler)]
    checkpoint_path = smoke_root / "interrupted/checkpoints/last.pt"
    payload = {
        "model_state": resumed_model.state_dict(),
        "optimizer_state": resumed_optimizer.state_dict(),
        "scheduler_state": resumed_scheduler.state_dict(),
        "rng_state": _rng_state(runtime),
        "completed_epoch": 1,
        "history": resumed_history,
    }
    _atomic_torch_save(checkpoint_path, payload, runtime)
    fresh_model, fresh_optimizer, fresh_scheduler = construct()
    reopened = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    fresh_model.load_state_dict(reopened["model_state"], strict=True)
    fresh_optimizer.load_state_dict(reopened["optimizer_state"])
    fresh_scheduler.load_state_dict(reopened["scheduler_state"])
    _restore_rng_state(reopened["rng_state"], runtime)
    resumed_history = list(reopened["history"])
    resumed_history.extend(epoch(fresh_model, fresh_optimizer, fresh_scheduler) for _ in range(2))
    unequal = [
        name
        for name, value in control_model.state_dict().items()
        if not torch.equal(value, fresh_model.state_dict()[name])
    ]
    if unequal or control_history != resumed_history:
        raise RuntimeError(f"D1 save/resume smoke diverged: tensors={unequal}, histories_equal={control_history == resumed_history}")
    report = {
        "schema": {"name": "priority4_d1_resume_smoke", "version": 1},
        "status": "PASS",
        "model": "robust_mm.models.early_fusion.EarlyFusionClassifier",
        "completed_epochs": 3,
        "interruption_after_epoch": 1,
        "fresh_model_instance_used_for_resume": True,
        "history_exact": True,
        "model_state_exact": True,
        "checkpoint_sha256": contract.sha256_file(checkpoint_path),
        "held_out_test_accessed": False,
    }
    _atomic_json(smoke_root / "resume_smoke_report.json", report)
    return report


def production_preflight(project_root: Path, output_root: Path) -> dict[str, object]:
    lock_path = output_root / "d1_validation_training.writer.lock"
    if lock_path.exists():
        raise RuntimeError(f"D1 writer lock already exists: {lock_path}")
    live_writers = _live_run_all_processes()
    if live_writers:
        raise RuntimeError(f"D1 run-all writer already active: {live_writers}")
    inventory_path = output_root / "context_inventory.json"
    execution_path = output_root / "execution_contract.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if inventory != contract.build_context_inventory():
        raise ValueError("published D1 inventory differs from current verified source")
    if execution != contract.build_execution_contract(project_root, output_root / "reference_validation"):
        raise ValueError("published D1 execution contract differs from current verified source")
    probe = runtime_probe(project_root, require_cuda=True)
    bindings = contract.verify_fashion_bindings(project_root, output_root / "reference_validation")
    producers = contract.verify_adaptive_producer_bindings(project_root)
    for seed in (17, 23, 42):
        bundle = load_validation_only_bundle(project_root, seed=seed)
        row = next(item for item in contract.build_context_inventory()["contexts"] if item["phase"] == "screen" and item["family"] == "adaptive_fusion")
        resolved = dict(row, seed=seed)
        _build_model(project_root, resolved, bundle, _runtime_imports(project_root))
    return {
        "schema": {"name": "priority4_d1_production_preflight", "version": 1},
        "status": "PASS",
        "runtime": probe,
        "bindings": bindings,
        "adaptive_producers": producers,
        "adaptive_models_constructed": 3,
        "context_inventory_sha256": contract.sha256_file(inventory_path),
        "execution_contract_sha256": contract.sha256_file(execution_path),
        "existing_writer_count": 0,
        "held_out_test_accessed": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "smoke", "run-all", "status"):
        item = sub.add_parser(name)
        item.add_argument("--project-root", type=Path, required=True)
        item.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root, output_root = args.project_root.resolve(), args.output_root.resolve()
    if args.command == "preflight":
        report = production_preflight(project_root, output_root)
        _atomic_json(output_root / "production_preflight.json", report)
    elif args.command == "smoke":
        report = run_resume_smoke(project_root, output_root)
    elif args.command == "run-all":
        report = run_all(project_root, output_root)
    else:
        state = output_root / "queue_state.json"
        report = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {"status": "not_started"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
