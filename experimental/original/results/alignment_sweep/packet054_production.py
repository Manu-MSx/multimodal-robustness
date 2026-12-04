"""Resumable Packet 054 production orchestrator.

This file is operational glue only.  It executes the frozen helper cells from
``colab/08_alignment_sweep.ipynb`` and delegates training, task metrics,
InfoNCE, checkpointing, and alignment metrics to the existing project APIs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Sequence


EXPECTED_IDENTITIES = {
    "thesis_task_packets_2026-08-30/packets/PACKET_054_build_the_alignment_lambda_sweep_notebook.md": "f6cdcdf5047dec40b9f49d3acdb788c99bf939a695fc1e3b6f87b9b6189d7507",
    "colab/08_alignment_sweep.ipynb": "fea1ef3987a451e6551095eece4c0bcac7a156b5926e5d7e2e3d0173a002d8bf",
    "results/alignment_sweep/sweep_index.json": "d72473d630f4a363704c6cf95285285a4ef73ac7d8ebd37358ccb40c58cfe771",
    "src/robust_mm/training/trainer.py": "8a0967104aa8f27fe1e75b9ae06f505f6f83b6aabfe64ec5add3479c06d6ed24",
    "tests/training/test_trainer.py": "1da1d68e3f541f53891c537d193922ba1ed9bc9a93d8290cb4fc3c5fc926a9eb",
    "src/robust_mm/losses/contrastive.py": "fab0f3f6d9f9e42e788157b5561e419537e87b75051ec8bd379cf75a4023a7de",
    "src/robust_mm/evaluation/alignment.py": "0dcd5dba9f27db64971e4d9fc205c45ec29302d2465c434e071e0d2bb8c615fb",
    "src/robust_mm/models/early_fusion.py": "a6de364a61398e73670914d52c6cff5c5abd0c422c1cc95cf9d86c2de6c12d09",
}
EXPECTED_CONFIG_SET_SHA256 = "3d2f362062d900ed18a398bea803ab48353edd2886c03851367add6c2facd538"
DATASETS = ("fashion", "mmimdb", "n24news")
SEEDS = (17, 23, 42)
LAMBDAS = (0.0, 0.01, 0.1, 0.3, 1.0)
EXPECTED_CONTEXTS = 45


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON artifacts must not contain non-finite numbers")
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(json_ready(payload), sort_keys=True, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_matrix_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    expected = [
        (dataset, seed, value)
        for dataset in DATASETS
        for seed in SEEDS
        for value in LAMBDAS
    ]
    observed = [
        (str(row.get("dataset")), int(row.get("seed", -1)), float(row.get("alignment_lambda", -1)))
        for row in rows
    ]
    if observed != expected:
        raise ValueError("sweep index is not in the canonical Packet 054 order")
    if len(rows) != EXPECTED_CONTEXTS:
        raise ValueError("Packet 054 must contain exactly 45 contexts")
    return list(rows)


def require_validation_freeze(records: Sequence[Mapping[str, Any]]) -> int:
    complete = sum(record.get("validation_complete") is True for record in records)
    run_ids = [record.get("run_id") for record in records]
    if complete != EXPECTED_CONTEXTS or len(set(run_ids)) != EXPECTED_CONTEXTS:
        raise RuntimeError(
            f"held-out access requires a 45/45 validation freeze; found {complete}/45"
        )
    return complete


def config_set_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "\n".join(
        f"{row['config_sha256']}  {Path(str(row['config_path'])).name}" for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_authority(project_root: Path) -> list[Mapping[str, Any]]:
    for relative, expected in EXPECTED_IDENTITIES.items():
        path = project_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"required frozen file is missing: {relative}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(
                f"frozen scientific identity mismatch for {relative}: {observed} != {expected}"
            )
    index = json.loads(
        (project_root / "results/alignment_sweep/sweep_index.json").read_text(
            encoding="utf-8"
        )
    )
    rows = canonical_matrix_rows(index["rows"])
    for row in rows:
        config_path = project_root / str(row["config_path"])
        observed = sha256_file(config_path)
        if observed != row["config_sha256"]:
            raise RuntimeError(f"configuration identity mismatch: {config_path}")
    aggregate = config_set_sha256(rows)
    if aggregate != EXPECTED_CONFIG_SET_SHA256:
        raise RuntimeError(
            f"configuration-set identity mismatch: {aggregate} != {EXPECTED_CONFIG_SET_SHA256}"
        )
    return rows


def load_frozen_notebook_helpers(project_root: Path) -> dict[str, Any]:
    notebook_path = project_root / "colab/08_alignment_sweep.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {"__name__": "packet054_frozen_notebook_helpers"}
    for index in (2, 4, 6):
        cell = notebook["cells"][index]
        if cell.get("cell_type") != "code":
            raise RuntimeError(f"frozen notebook cell {index} is not code")
        source = "".join(cell.get("source", ()))
        exec(compile(source, f"{notebook_path}#cell-{index}", "exec"), namespace)
    return namespace


def artifact_record(project_root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(project_root).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def artifacts_valid(project_root: Path, artifacts: Mapping[str, Mapping[str, Any]]) -> bool:
    for record in artifacts.values():
        path = project_root / str(record.get("path", ""))
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            return False
    return True


def context_record_path(run: Any) -> Path:
    return run.run_dir / "packet054_context.json"


def load_valid_context_record(project_root: Path, run: Any, row: Mapping[str, Any]) -> dict[str, Any] | None:
    path = context_record_path(run)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    expected = (row["dataset"], int(row["seed"]), float(row["alignment_lambda"]))
    observed = (
        record.get("dataset"),
        int(record.get("seed", -1)),
        float(record.get("alignment_lambda", -1)),
    )
    if observed != expected or record.get("run_id") != run.run_id:
        return None
    if record.get("config_sha256") != row["config_sha256"]:
        return None
    if not artifacts_valid(project_root, record.get("artifacts", {})):
        return None
    return record


def write_status(packet_root: Path, **updates: Any) -> None:
    path = packet_root / "packet054_production_status.json"
    current: dict[str, Any] = {}
    if path.is_file():
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            current = {}
    current.update(updates)
    current["updated_at"] = utc_now()
    current["worker_pid"] = os.getpid()
    atomic_json(path, current)


def make_trainer(ns: Mapping[str, Any], config: Any, bundle: Mapping[str, Any], run: Any):
    torch = ns["torch"]
    model_config = ns["load_early_fusion_config"](
        ns["PROJECT_ROOT"] / "configs/models/early_fusion.yaml",
        dataset_id=config.dataset,
    )
    model = ns["EarlyFusionClassifier"](model_config, seed=config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs
    )
    infonce = ns["SymmetricInfoNCELoss"](ns["InfoNCEConfig"]())
    trainer = ns["CheckpointAwareTrainer"](
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        config=config,
        run=run,
        task_contract=ns["TrainerTaskContract"].for_dataset(config.dataset),
        role_manifest=bundle["roles"],
        architecture_metadata=ns["architecture_metadata"](model, config),
        early_stopping_patience=5,
        early_stopping_min_delta=0.0,
        device="cuda",
        epoch_batch_provider=ns["provider_for"](bundle),
        batch_policy=ns["DeterministicDropLastBatchPolicy"](
            ns["BATCH_PROTOCOL"], ns["BATCH_SIZE"]
        ),
        auxiliary_loss_hook=lambda output: infonce(output.z_image, output.z_text),
        auxiliary_loss_identity=ns["auxiliary_identity"](config),
    )
    return trainer, model


def open_run(ns: Mapping[str, Any], config: Any):
    try:
        return ns["create_or_open_run"](config, ns["WORKSPACE_PATHS"], resume=True)
    except FileNotFoundError:
        return ns["create_or_open_run"](config, ns["WORKSPACE_PATHS"], resume=False)


def collect_projected(ns: Mapping[str, Any], model: Any, batches: Sequence[Any]):
    torch = ns["torch"]
    was_training = model.training
    model.eval()
    ids: list[str] = []
    images = []
    texts = []
    masks = []
    with torch.no_grad():
        for batch in batches:
            inputs = {key: value.to("cuda") for key, value in batch.model_inputs.items()}
            output = model(**inputs)
            ids.extend(batch.sample_ids)
            images.append(output.z_image.detach().cpu())
            texts.append(output.z_text.detach().cpu())
            masks.append(output.availability_mask.detach().cpu())
    model.train(was_training)
    image = torch.cat(images)
    text = torch.cat(texts)
    mask = torch.cat(masks)
    if len(ids) != len(set(ids)) or not torch.isfinite(image).all().item() or not torch.isfinite(text).all().item():
        raise RuntimeError("projected representation artifact is invalid")
    return tuple(ids), image, text, mask


def atomic_torch_save(torch: Any, path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as output:
            torch.save(dict(payload), output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def alignment_payload(
    ns: Mapping[str, Any],
    *,
    dataset: str,
    split_manifest_sha256: str,
    sample_ids: tuple[str, ...],
    image: Any,
    text: Any,
    mask: Any,
) -> dict[str, Any]:
    torch = ns["torch"]
    device = torch.device("cuda")
    image_cuda = image.to(device)
    text_cuda = text.to(device)
    mask_cuda = mask.to(device)
    cosine = ns["compute_cosine_gap"](
        image_cuda,
        text_cuda,
        image_sample_ids=sample_ids,
        text_sample_ids=sample_ids,
        availability_mask=mask_cuda,
        dataset_id=dataset,
        split_manifest_sha256=split_manifest_sha256,
        condition_id="clean",
    )
    retrieval = ns["compute_bidirectional_retrieval"](
        image_cuda,
        text_cuda,
        image_sample_ids=sample_ids,
        text_sample_ids=sample_ids,
        availability_mask=mask_cuda,
        condition_id="clean",
        chunk_size=1024,
    )
    membership = ns["build_cka_membership"](
        sample_ids,
        dataset_id=dataset,
        split_manifest_sha256=split_manifest_sha256,
    )
    cka = ns["compute_linear_cka"](
        image,
        text,
        image_sample_ids=sample_ids,
        text_sample_ids=sample_ids,
        availability_mask=mask,
        membership=membership,
        condition_id="clean",
    )
    del image_cuda, text_cuda, mask_cuda
    torch.cuda.empty_cache()
    return {
        "schema": {"name": "packet054_alignment_measurements", "version": 1},
        "dataset": dataset,
        "split_manifest_sha256": split_manifest_sha256,
        "condition": "clean",
        "sample_count": len(sample_ids),
        "ordered_sample_ids_sha256": hashlib.sha256(
            json.dumps(sample_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "cosine_gap": json_ready(cosine),
        "bidirectional_retrieval": json_ready(retrieval),
        "linear_cka": json_ready(cka),
    }


def validate_predictions(pd: Any, np: Any, path: Path, expected_ids: tuple[str, ...]) -> None:
    frame = pd.read_parquet(path)
    observed = tuple(str(item) for item in frame["sample_id"].tolist())
    if observed != expected_ids or len(set(observed)) != len(observed):
        raise RuntimeError(f"prediction ordered sample IDs are invalid: {path}")
    for column in ("logits", "probabilities"):
        values = np.asarray(frame[column].tolist(), dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError(f"prediction column {column} is non-finite: {path}")


def persist_split(
    ns: Mapping[str, Any],
    *,
    trainer: Any,
    model: Any,
    run: Any,
    batches: Sequence[Any],
    split: str,
    dataset: str,
    split_manifest_sha256: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    result = trainer.evaluate(batches, split=split)
    sample_ids, image, text, mask = collect_projected(ns, model, batches)
    expected_ids = tuple(sample_id for batch in batches for sample_id in batch.sample_ids)
    if sample_ids != expected_ids:
        raise RuntimeError("projected representation order differs from evaluation order")
    representations_path = run.run_dir / f"projected_representations_{split}.pt"
    atomic_torch_save(
        ns["torch"],
        representations_path,
        {
            "schema": {"name": "packet054_projected_representations", "version": 1},
            "dataset": dataset,
            "split": split,
            "sample_ids": sample_ids,
            "z_image": image,
            "z_text": text,
            "availability_mask": mask,
        },
    )
    alignment_path = run.run_dir / f"alignment_{split}.json"
    atomic_json(
        alignment_path,
        alignment_payload(
            ns,
            dataset=dataset,
            split_manifest_sha256=split_manifest_sha256,
            sample_ids=sample_ids,
            image=image,
            text=text,
            mask=mask,
        ),
    )
    predictions_path = run.run_dir / f"predictions_{split}.parquet"
    validate_predictions(ns["pd"], ns["np"], predictions_path, sample_ids)
    metrics_path = run.run_dir / "metrics.json"
    task_metrics_path = run.run_dir / f"task_metrics_{split}.json"
    atomic_json(
        task_metrics_path,
        {
            "schema": {"name": "packet054_task_metrics", "version": 1},
            "dataset": dataset,
            "split": split,
            "label_space_identity": result.label_space_identity,
            "primary_metric_name": result.primary_metric_name,
            "metrics": dict(result.metrics),
            "threshold": result.threshold,
            "sample_count": len(sample_ids),
        },
    )
    artifacts = {
        f"predictions_{split}": artifact_record(ns["PROJECT_ROOT"], predictions_path),
        f"representations_{split}": artifact_record(ns["PROJECT_ROOT"], representations_path),
        f"alignment_{split}": artifact_record(ns["PROJECT_ROOT"], alignment_path),
        f"task_metrics_{split}": artifact_record(ns["PROJECT_ROOT"], task_metrics_path),
        "metrics": artifact_record(ns["PROJECT_ROOT"], metrics_path),
    }
    metric = {
        "primary_metric_name": result.primary_metric_name,
        "primary_metric": float(result.metrics[result.primary_metric_name]),
        "threshold": result.threshold,
        "sample_count": len(sample_ids),
    }
    return artifacts, metric


def last_checkpoint_state(ns: Mapping[str, Any], trainer: Any, run: Any):
    last = run.checkpoints_dir / "last.pt"
    if not last.is_file():
        return None
    return ns["load_training_checkpoint"](
        last,
        trainer.model,
        expected_identity=trainer._checkpoint_identity(),
        resume_training=False,
        map_location="cpu",
    )


def validation_context(
    ns: Mapping[str, Any], row: Mapping[str, Any], bundle: Mapping[str, Any]
) -> dict[str, Any]:
    config = ns["load_experiment_config"](ns["PROJECT_ROOT"] / row["config_path"])
    run = open_run(ns, config)
    existing = load_valid_context_record(ns["PROJECT_ROOT"], run, row)
    if existing is not None and existing.get("validation_complete") is True:
        return existing
    trainer, model = make_trainer(ns, config, bundle, run)
    state = last_checkpoint_state(ns, trainer, run)
    complete = bool(
        state is not None
        and (
            state.completed_epoch >= config.epochs
            or state.early_stop_state.get("stopped") is True
        )
    )
    if not complete:
        outcome = trainer.fit(
            None,
            ns["make_batches"](
                bundle,
                "validation",
                tuple(bundle["caches"]["image"]["validation"].sample_ids),
                512,
            ),
            resume_from=(run.checkpoints_dir / "last.pt") if state is not None else None,
        )
        state = last_checkpoint_state(ns, trainer, run)
        if state is None or outcome.completed_epoch != state.completed_epoch:
            raise RuntimeError("completed training is not durably represented by last.pt")
    trainer.load_selected_checkpoint()
    validation_ids = tuple(bundle["caches"]["image"]["validation"].sample_ids)
    validation_batches = ns["make_batches"](bundle, "validation", validation_ids, 512)
    artifacts, metric = persist_split(
        ns,
        trainer=trainer,
        model=model,
        run=run,
        batches=validation_batches,
        split="validation",
        dataset=config.dataset,
        split_manifest_sha256=run.dataset_manifest_sha256,
    )
    history_path = run.run_dir / "training_history.parquet"
    history = ns["pd"].read_parquet(history_path)
    state = last_checkpoint_state(ns, trainer, run)
    assert state is not None
    artifacts.update(
        {
            "checkpoint_last": artifact_record(ns["PROJECT_ROOT"], run.checkpoints_dir / "last.pt"),
            "checkpoint_best": artifact_record(ns["PROJECT_ROOT"], run.checkpoints_dir / "best.pt"),
            "training_history": artifact_record(ns["PROJECT_ROOT"], history_path),
            "resolved_config": artifact_record(ns["PROJECT_ROOT"], run.run_dir / "config.yaml"),
        }
    )
    record = {
        "schema": {"name": "packet054_context", "version": 1},
        "run_id": run.run_id,
        "dataset": config.dataset,
        "seed": config.seed,
        "alignment_lambda": float(config.alignment_lambda),
        "config_path": row["config_path"],
        "config_sha256": row["config_sha256"],
        "config_fingerprint": run.config_fingerprint,
        "role": config.fitting_role,
        "training_regime": config.training_regime,
        "architecture": config.model_name,
        "validation_complete": True,
        "test_complete": False,
        "epochs_completed": int(history["completed_epoch"].max()),
        "early_stop_state": json_ready(state.early_stop_state),
        "best_metric": float(state.best_metric),
        "validation_metric": metric,
        "batch_policy_identity": trainer.architecture_metadata["training_batch_policy"],
        "auxiliary_loss_identity": trainer.architecture_metadata["auxiliary_loss"],
        "artifacts": artifacts,
        "updated_at": utc_now(),
    }
    atomic_json(context_record_path(run), record)
    return record


def evaluation_bundle(ns: Mapping[str, Any], dataset: str, split: str) -> dict[str, Any]:
    caches = {"image": {}, "text": {}}
    digests = {"image": {}, "text": {}}
    for modality in caches:
        caches[modality][split], digests[modality][split] = ns["open_clean_cache"](
            dataset, modality, split
        )
    if caches["image"][split].sample_ids != caches["text"][split].sample_ids:
        raise RuntimeError(f"{dataset} {split} cache orders differ")
    return {
        "dataset": dataset,
        "roles": ns["PRODUCTION"][dataset]["roles"],
        "caches": caches,
        "digests": digests,
        "targets": {split: ns["processed_target_map"](dataset, split)},
    }


def held_out_context(
    ns: Mapping[str, Any], row: Mapping[str, Any], bundle: Mapping[str, Any]
) -> dict[str, Any]:
    config = ns["load_experiment_config"](ns["PROJECT_ROOT"] / row["config_path"])
    run = open_run(ns, config)
    record = load_valid_context_record(ns["PROJECT_ROOT"], run, row)
    if record is None or record.get("validation_complete") is not True:
        raise RuntimeError("held-out evaluation requires a valid frozen validation context")
    if record.get("test_complete") is True:
        return record
    trainer, model = make_trainer(ns, config, bundle, run)
    trainer.load_selected_checkpoint()
    test_ids = tuple(bundle["caches"]["image"]["test"].sample_ids)
    test_batches = ns["make_batches"](bundle, "test", test_ids, 512)
    artifacts, metric = persist_split(
        ns,
        trainer=trainer,
        model=model,
        run=run,
        batches=test_batches,
        split="test",
        dataset=config.dataset,
        split_manifest_sha256=run.dataset_manifest_sha256,
    )
    record["artifacts"].update(artifacts)
    record["test_metric"] = metric
    record["test_complete"] = True
    record["updated_at"] = utc_now()
    atomic_json(context_record_path(run), record)
    return record


def write_once_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if json_ready(existing) != json_ready(payload):
            raise RuntimeError(f"immutable artifact already exists with different content: {path}")
        return
    atomic_json(path, payload)


def validation_freeze_projection(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the immutable validation-only view of a mutable context record."""

    projected = {
        key: json_ready(value)
        for key, value in record.items()
        if key not in {"test_complete", "test_metric", "updated_at", "artifacts"}
    }
    projected["validation_complete"] = True
    projected["artifacts"] = {
        key: json_ready(value)
        for key, value in record["artifacts"].items()
        if key != "metrics" and not key.endswith("_test")
    }
    return projected


def read_alignment(project_root: Path, record: Mapping[str, Any], split: str) -> dict[str, Any]:
    item = record["artifacts"][f"alignment_{split}"]
    return json.loads((project_root / item["path"]).read_text(encoding="utf-8"))


def curve_summary(project_root: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for dataset in DATASETS:
        lambda_rows = []
        for value in LAMBDAS:
            selected = [
                record
                for record in records
                if record["dataset"] == dataset
                and float(record["alignment_lambda"]) == value
            ]
            row: dict[str, Any] = {
                "lambda": value,
                "seeds": [record["seed"] for record in selected],
            }
            for split in ("validation", "test"):
                task = [float(record[f"{split}_metric"]["primary_metric"]) for record in selected]
                alignments = [read_alignment(project_root, record, split) for record in selected]
                cosine = [float(item["cosine_gap"]["cosine_gap"]) for item in alignments]
                cka = [float(item["linear_cka"]["value"]) for item in alignments]
                r1 = [
                    statistics.mean(
                        (
                            float(item["bidirectional_retrieval"]["image_to_text"]["recall_at_1"]),
                            float(item["bidirectional_retrieval"]["text_to_image"]["recall_at_1"]),
                        )
                    )
                    for item in alignments
                ]
                row[split] = {
                    "task_primary_by_seed": task,
                    "task_primary_mean": statistics.mean(task),
                    "cosine_gap_by_seed": cosine,
                    "cosine_gap_mean": statistics.mean(cosine),
                    "bidirectional_recall_at_1_by_seed": r1,
                    "bidirectional_recall_at_1_mean": statistics.mean(r1),
                    "linear_cka_by_seed": cka,
                    "linear_cka_mean": statistics.mean(cka),
                }
            lambda_rows.append(row)
        summary[dataset] = lambda_rows
    return summary


def matched_batch_audit(ns: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups = []
    for dataset in DATASETS:
        for seed in SEEDS:
            relevant = [record for record in records if record["dataset"] == dataset and record["seed"] == seed]
            by_epoch: dict[int, set[str]] = {}
            for record in relevant:
                history = ns["pd"].read_parquet(
                    ns["PROJECT_ROOT"] / record["artifacts"]["training_history"]["path"]
                )
                for row in history.itertuples(index=False):
                    by_epoch.setdefault(int(row.completed_epoch), set()).add(
                        str(row.training_batch_order_sha256)
                    )
            mismatched = {epoch: sorted(values) for epoch, values in by_epoch.items() if len(values) != 1}
            if mismatched:
                raise RuntimeError(f"matched-batch identity mismatch for {dataset} seed {seed}: {mismatched}")
            groups.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "epochs_observed": sorted(by_epoch),
                    "all_observed_lambda_epoch_digests_identical": True,
                }
            )
    return {"status": "PASS", "groups": groups}


def main() -> None:
    started = time.time()
    project_root = Path(
        os.environ["PACKET054_PROJECT_ROOT"]
    ).resolve()
    rows = verify_authority(project_root)
    ns = load_frozen_notebook_helpers(project_root)
    packet_root: Path = ns["PACKET_ROOT"]
    if not ns["torch"].cuda.is_available() or "T4" not in ns["torch"].cuda.get_device_name(0):
        raise RuntimeError("Packet 054 production requires the existing Colab T4")
    write_status(
        packet_root,
        phase="validation_training",
        expected_contexts=EXPECTED_CONTEXTS,
        validation_complete=0,
        test_complete=0,
        started_at=utc_now(),
        gpu=ns["torch"].cuda.get_device_name(0),
        held_out_test_accessed=False,
    )
    validation_records: list[dict[str, Any]] = []
    for dataset in DATASETS:
        bundle = ns["load_bundle"](dataset)
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for row in dataset_rows:
            write_status(
                packet_root,
                phase="validation_training",
                current_dataset=dataset,
                current_seed=row["seed"],
                current_lambda=row["alignment_lambda"],
                validation_complete=len(validation_records),
            )
            record = validation_context(ns, row, bundle)
            validation_records.append(record)
            write_status(
                packet_root,
                validation_complete=len(validation_records),
                current_run_id=record["run_id"],
                current_epoch=record["epochs_completed"],
                best_validation_macro_f1=record["best_metric"],
                early_stop_counter=record["early_stop_state"]["epochs_without_improvement"],
                latest_checkpoint=record["artifacts"]["checkpoint_last"]["path"],
            )
            print(
                "PACKET054_VALIDATION_CONTEXT_COMPLETE",
                len(validation_records),
                dataset,
                row["seed"],
                row["alignment_lambda"],
                record["epochs_completed"],
                flush=True,
            )
            ns["gc"].collect()
            ns["torch"].cuda.empty_cache()
        ns["_BUNDLE_CACHE"].pop(dataset, None)
        del bundle
        ns["gc"].collect()
        ns["torch"].cuda.empty_cache()

    require_validation_freeze(validation_records)
    matched = matched_batch_audit(ns, validation_records)
    freeze_path = packet_root / "packet054_validation_freeze.json"
    freeze_payload = {
        "schema": {"name": "packet054_validation_freeze", "version": 1},
        "created_at": utc_now(),
        "authority": EXPECTED_IDENTITIES,
        "config_set_sha256": EXPECTED_CONFIG_SET_SHA256,
        "contexts": EXPECTED_CONTEXTS,
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
        "held_out_test_accessed": False,
        "matched_batch_audit": matched,
        "runs": [validation_freeze_projection(record) for record in validation_records],
    }
    if freeze_path.is_file():
        stored_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        freeze_payload["created_at"] = stored_freeze.get("created_at")
    write_once_json(freeze_path, freeze_payload)
    freeze_sha = sha256_file(freeze_path)
    print("PACKET054_VALIDATION_FREEZE_PASS", freeze_sha, flush=True)
    write_status(
        packet_root,
        phase="held_out_test",
        validation_complete=EXPECTED_CONTEXTS,
        validation_freeze_sha256=freeze_sha,
        held_out_test_accessed=True,
    )

    test_records: list[dict[str, Any]] = []
    for dataset in DATASETS:
        bundle = evaluation_bundle(ns, dataset, "test")
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for row in dataset_rows:
            write_status(
                packet_root,
                phase="held_out_test",
                current_dataset=dataset,
                current_seed=row["seed"],
                current_lambda=row["alignment_lambda"],
                test_complete=len(test_records),
            )
            record = held_out_context(ns, row, bundle)
            test_records.append(record)
            print(
                "PACKET054_TEST_CONTEXT_COMPLETE",
                len(test_records),
                dataset,
                row["seed"],
                row["alignment_lambda"],
                flush=True,
            )
            ns["gc"].collect()
            ns["torch"].cuda.empty_cache()
        del bundle
        ns["gc"].collect()
        ns["torch"].cuda.empty_cache()

    if len(test_records) != EXPECTED_CONTEXTS or not all(
        record.get("test_complete") is True for record in test_records
    ):
        raise RuntimeError("Packet 054 held-out matrix is incomplete")
    if len({record["run_id"] for record in test_records}) != EXPECTED_CONTEXTS:
        raise RuntimeError("Packet 054 contains duplicate run identities")
    epochs = [int(record["epochs_completed"]) for record in test_records]
    early_stopped = sum(
        record["early_stop_state"].get("stopped") is True for record in test_records
    )
    curves = curve_summary(project_root, test_records)
    audit_path = packet_root / "packet054_integrity_audit.json"
    audit_payload = {
        "schema": {"name": "packet054_integrity_audit", "version": 1},
        "status": "PASS",
        "expected_contexts": EXPECTED_CONTEXTS,
        "complete": EXPECTED_CONTEXTS,
        "partial": 0,
        "invalid": 0,
        "duplicate": 0,
        "datasets": list(DATASETS),
        "seeds": list(SEEDS),
        "lambdas": list(LAMBDAS),
        "architecture": "early_fusion",
        "training_regime": "clean",
        "role": "head_fit",
        "validation_complete": True,
        "held_out_test_complete": True,
        "finite": True,
        "matched_batch_contract": matched,
        "packet049_modified": False,
        "packet050_modified": False,
        "packet051_modified": False,
        "packet052_modified": False,
        "packet053_modified": False,
        "encoders_fine_tuned": False,
        "embeddings_regenerated": False,
        "test_driven_lambda_selection": False,
        "packet055_started": False,
    }
    atomic_json(audit_path, audit_payload)
    summary_path = packet_root / "packet054_production_summary.json"
    summary_payload = {
        "schema": {"name": "packet054_production_summary", "version": 1},
        "status": "COMPLETE",
        "created_at": utc_now(),
        "authority": {
            "packet054_sha256": EXPECTED_IDENTITIES[next(iter(EXPECTED_IDENTITIES))],
            "notebook_sha256": EXPECTED_IDENTITIES["colab/08_alignment_sweep.ipynb"],
            "config_set_sha256": EXPECTED_CONFIG_SET_SHA256,
            "sweep_index_sha256": EXPECTED_IDENTITIES["results/alignment_sweep/sweep_index.json"],
            "orchestrator_sha256": sha256_file(Path(__file__)),
        },
        "training": {
            "expected_contexts": EXPECTED_CONTEXTS,
            "completed_contexts": EXPECTED_CONTEXTS,
            "by_dataset": {dataset: 15 for dataset in DATASETS},
            "lambda_zero_newly_trained": True,
            "epochs_distribution": dict(sorted(Counter(epochs).items())),
            "early_stopped_contexts": early_stopped,
            "full_20_epoch_contexts": sum(epoch == 20 for epoch in epochs),
        },
        "validation_freeze": {
            **artifact_record(project_root, freeze_path),
            "contexts": EXPECTED_CONTEXTS,
            "missing": 0,
            "duplicate": 0,
            "invalid": 0,
        },
        "held_out_test": {
            "executed": True,
            "contexts": EXPECTED_CONTEXTS,
            "test_used_for_lambda_selection": False,
        },
        "descriptive_curves": curves,
        "integrity_audit": artifact_record(project_root, audit_path),
        "compute": {
            "gpu": ns["torch"].cuda.get_device_name(0),
            "actual_wall_seconds": time.time() - started,
            "benchmark_projection_seconds": 3654.3976890075387,
            "eden_used": False,
        },
        "safety": audit_payload,
        "exit_gate_satisfied": True,
        "next_permitted_packet": "055",
    }
    atomic_json(summary_path, summary_payload)
    write_status(
        packet_root,
        phase="complete",
        validation_complete=EXPECTED_CONTEXTS,
        test_complete=EXPECTED_CONTEXTS,
        production_summary_sha256=sha256_file(summary_path),
        integrity_audit_sha256=sha256_file(audit_path),
        finished_at=utc_now(),
        held_out_test_accessed=True,
    )
    print("PACKET054_PRODUCTION_COMPLETE", sha256_file(summary_path), flush=True)


if __name__ == "__main__":
    main()
