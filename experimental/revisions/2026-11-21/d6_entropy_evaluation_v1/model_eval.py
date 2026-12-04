"""Frozen joint Late branches and original parameter-free Entropy rule. No shard I/O."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import hashlib
import importlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch


PREFLIGHT = Path("results/supervisor_revisions/2026-11-21/d6_entropy_preflight")
PREFLIGHT_SHA = "27ad1072faacbd2da9fcbdc23589fbc4f82e63c3f63e328d2102d4ec23c074ad"
MODALITIES = ("image", "text")
BATCH = 64
GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
DRIVE_PREFIX = "<PRIVATE_ARCHIVE_PREFIX>/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def ordered_hash(values):
    return digest(json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def verified(path, expected, size=None):
    raw = path.read_bytes()
    require(digest(raw) == expected and (size is None or len(raw) == size),
            f"Invalid dependency bytes: {path}")
    return raw


def unique(records, **keys):
    matches = [r for r in records if all(str(r[k]) == str(v) for k, v in keys.items())]
    require(len(matches) == 1, f"Expected unique accepted inventory match for {keys}")
    return matches[0]


def dependency_path(root, canonical, local):
    # Conflicting canonical bytes fail verification; fallback only for an absent canonical file.
    path = root / canonical
    return path if path.exists() else root / local


@lru_cache(maxsize=2)
def inventory(root):
    stage = root / PREFLIGHT
    manifest = json.loads(verified(stage / "artifact_manifest.json", PREFLIGHT_SHA))
    entries = {e["path"]: e for e in manifest["entries"]}

    def accepted(name):
        e = entries[name]
        return verified(stage / name, e["sha256"], e["bytes"])

    def records(name):
        return list(csv.DictReader(io.StringIO(accepted(name).decode())))

    sources = json.loads(accepted("protocol/executed_source/module_comparison.json"))
    source_modules = {}
    for r in sources:
        p = r["path"]
        # The superseded trainer revision is not needed to instantiate or forward these models.
        if p == "src/robust_mm/training/trainer.py":
            continue
        require(r["bytes_equal"] and r["drive_sha256_now"] == r["local_sha256_now"],
                f"Unverified source record: {p}")
        verified(root / p, r["local_sha256_now"])
        if p.startswith("src/"):
            name = p[4:-3].replace("/", ".")
            source_modules[name] = r["local_sha256_now"]
    sys.path.insert(0, str(root / "src"))
    for name, sha in source_modules.items():
        imported = importlib.import_module(name)
        verified(Path(imported.__file__), sha)
    return dict(roster=records("compatibility_roster.csv"),
                temperatures=records("calibration/temperature_roster.csv"),
                membership=json.loads(accepted("calibration/membership_and_resources.json")),
                producers=json.loads(accepted("producers/producer_evidence.json")),
                resources=json.loads(accepted("outputs/resource_bindings.json"))["datasets"],
                cache=json.loads(accepted("protocol/source_inventory.json"))["cache_bindings"])


@dataclass
class Prepared:
    root: Path
    roster: dict
    model: object
    fusion: object
    kwargs: dict
    resources: dict
    caches: dict
    receipt: dict


def verify_roster_row(row, accepted):
    # Allow verified controller metadata to accompany the row; all frozen scientific values must match.
    for key, value in accepted.items():
        if key in ("seed", "dataset", "producer_run", "label_identity", "checkpoint_sha256") or (
            key.startswith(("image_", "text_"))
        ):
            require(str(row[key]) == str(value), f"Context roster mismatch: {key}")


def validate_membership(artifact, context, ordered_members, reference):
    artifact.assert_compatible(context)
    require(artifact.fit_role == reference["fit_role"] == "temperature_fit" and
            artifact.implementation_version == reference["implementation"] and
            artifact.sample_ids == tuple(sorted(ordered_members)) and
            len(artifact.sample_ids) == int(reference["fit_count"]) and
            artifact.membership_sha256 == reference["membership_sha256"],
            "Temperature fitting role or membership mismatch")


def load_checkpoint(raw):
    allowed = [np.ndarray, np.dtype, np._core.multiarray._reconstruct, type(np.dtype(np.uint32))]
    expected = {"numpy.ndarray", "numpy.dtype", "numpy._core.multiarray._reconstruct"}
    require(set(torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(raw))) == expected,
            "Unexpected checkpoint pickle globals")
    with torch.serialization.safe_globals(allowed):
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def label_names(ds, source):
    if ds == "mmimdb":
        projected = source["historical_gmu_modeling_projection"]
        labels, mapping = projected["labels"], projected["model_label_to_index"]
        require([source["raw_label_space"]["labels"][i] for i in projected["raw_indices"]] == labels,
                "MM-IMDb raw projection mismatch")
    elif ds == "fashion":
        labels, mapping = source["labels"], source["label_to_index"]
    else:
        labels, mapping = source["categories_by_id"], source["category_to_id"]
    require(mapping == {label: idx for idx, label in enumerate(labels)}, "Invalid label order")
    return labels


def prepare_context(row, root):
    """Verify metadata and actual branch tensors on CPU. This function never forwards a model."""
    root = Path(root).resolve()
    inv = inventory(root)
    from robust_mm.config.loader import load_experiment_config, config_fingerprint
    from robust_mm.evaluation.calibration import CalibrationContext, load_temperature_artifact
    from robust_mm.models.entropy_weighted import EntropyWeightedLateFusion, load_entropy_weighted_config
    from robust_mm.models.late_fusion import AvailabilityAwareLateFusion, load_late_fusion_config
    from robust_mm.training.roles import load_training_role_manifest

    ds, seed = row["dataset"], int(row["seed"])
    accepted = unique(inv["roster"], dataset=ds, seed=seed)
    verify_roster_row(row, accepted)
    audit = inv["producers"]
    prod = unique(audit["contexts"], dataset=ds, seed=seed)
    ds_prod, ds_roles, res = audit["dataset_resources"][ds], inv["membership"][ds], inv["resources"][ds]
    checkpoint_sha = prod["fresh_sha256"]
    require(checkpoint_sha == accepted["checkpoint_sha256"] == prod["historical_sha256"] and
            prod["run_id"] == accepted["producer_run"] and
            prod["canonical_drive_path"] == DRIVE_PREFIX + prod["checkpoint_path"], "Producer provenance mismatch")
    parent_path = dependency_path(root, prod["checkpoint_path"], prod["local_staging"])
    c = load_checkpoint(verified(parent_path, checkpoint_sha, prod["bytes"]))
    ident = c["identity"]
    arch = ident["architecture_metadata"]
    require(arch == prod["embedded_architecture"] and ident["run_id"] == prod["run_id"] and
            ident["seed"] == seed and ident["corruption_id"] is None and
            c["format_name"] == "robust_mm.training_checkpoint" and c["format_version"] == 1 and
            c["completed_epoch"] == prod["selected_epoch"] and c["early_stop_state"] == prod["embedded_selection"] and
            c["best_metric"] == prod["plain_late_best_validation_macro_f1"], "Selected parent identity mismatch")
    role_path = ds_prod["role_manifest"]
    role_sha = prod["role_manifest_sha256"]
    role = load_training_role_manifest(root / role_path, expected_sha256=role_sha)
    require(role_sha == ds_roles["role_manifest_sha256"] == ds_prod["role_manifest_sha256"] ==
            arch["packet059b"]["role_manifest_sha256"] == c["early_stop_state"]["role_manifest_sha256"] and
            c["early_stop_state"]["fitting_role"] == "head_fit" and
            role.split_manifest_sha256 == ident["dataset_split_id"] == prod["embedded_dataset_split_id"] ==
            ds_roles["split_manifest_sha256"] == res["split_manifest"]["sha256"], "Producer role/split mismatch")
    role_ids = {k: [a.sample_id for a in role.assignments if a.role == k]
                for k in ("head_fit", "temperature_fit", "gate_fit")}
    require({k: ordered_hash(v) for k, v in role_ids.items()} == ds_prod["role_order_sha256"] ==
            ds_roles["assignment_order_sha256"], "Role order mismatch")
    experiment = f"configs/experiments/clean_fusion_{ds}_late_fusion.yaml"
    late_yaml = "configs/models/late_fusion.yaml"
    for p in (experiment, late_yaml):
        verified(root / p, audit["sources"][p]["fresh_sha256"])
    config = load_experiment_config(root / experiment, overrides=dict(
        seed=seed, fitting_role="head_fit", role_manifest=role_path, role_manifest_sha256=role_sha))
    require(asdict(config) == ident["experiment_config"] and
            config_fingerprint(config) == ident["config_fingerprint"] == prod["config_fingerprint"] and
            (config.batch_size, config.training_regime, config.model_name) == (BATCH, "clean", "late_fusion"),
            "Producer experiment mismatch")
    label = res["label_map"]
    labels = label_names(ds, json.loads(verified(root / label["path"], label["sha256"], label["bytes"])))
    require(labels == res["ordered_labels"] and ordered_hash(labels) == ds_prod["ordered_label_names_sha256"] and
            len(labels) == role.label_count == res["output_width"] == arch["class_count"] and
            arch["label_space_identity"] == accepted["label_identity"] == res["label_identity"],
            "Frozen label order/identity mismatch")
    model = AvailabilityAwareLateFusion(load_late_fusion_config(root / late_yaml, dataset_id=ds), seed=seed)
    require(model.checkpoint_metadata() == {k: v for k, v in arch.items() if k != "packet059b"},
            "Fresh joint model architecture mismatch")
    for tensor in c["model_state"].values():
        require(tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item(), "Invalid branch parameter")
    model.load_state_dict(c["model_state"], strict=True)
    model.eval()
    fusion = EntropyWeightedLateFusion(load_entropy_weighted_config(
        root / "configs/models/entropy_weighted.yaml", dataset_id=ds)).eval()
    require(fusion.config.label_space_identity == accepted["label_identity"] and
            fusion.config.output_dimension == len(labels), "Frozen fusion config differs")
    kwargs, temp_paths = {}, {}
    cache = {(x["modality"], x["split"]): x for x in inv["cache"] if x["dataset"] == ds}
    for modality in MODALITIES:
        head = getattr(model, modality + "_head").freeze()
        context = CalibrationContext.from_frozen_head(head, training_regime="clean", run_seed=seed, role_manifest=role)
        fingerprint = context.head_checkpoint_fingerprint
        t = unique(inv["temperatures"], dataset=ds, seed=seed, modality=modality)
        require(fingerprint == prod["actual_branch_state"][modality]["fresh_head_fingerprint"] ==
                accepted[modality + "_fingerprint"] == t["branch_fingerprint"] and
                t["selected_joint_checkpoint_sha256"] == checkpoint_sha and t["clean_late_context_id"] ==
                prod["context_id"] and t["role_manifest_sha256"] == role_sha and
                t["label_space_identity"] == accepted["label_identity"] and
                int(t["selected_epoch"]) == prod["selected_epoch"], "Branch/parent/temperature binding mismatch")
        for split in ("train", "validation"):
            require(cache[modality, split]["key"] == t[split + "_cache"] ==
                    arch["packet059b"]["cache_identity"][modality][split] ==
                    ds_roles["cache"][modality][split]["cache_key"], "Producer cache identity mismatch")
        sha = accepted[modality + "_temperature_sha256"]
        require(sha == t["observed_sha256"] == t["historical_sha256"] and
                t["drive_path"].startswith(DRIVE_PREFIX), "Invalid temperature source identity")
        temp_path = dependency_path(root, t["drive_path"][len(DRIVE_PREFIX):], t["local_path"])
        artifact = load_temperature_artifact(temp_path, expected_context=context, expected_sha256=sha)
        validate_membership(artifact, context, role_ids["temperature_fit"], t)
        require(artifact.membership_sha256 == ds_roles["calibration_membership_sha256"] and
                artifact.temperature == float(t["temperature"]) == float(accepted[modality + "_temperature"]),
                "Frozen temperature mismatch")
        kwargs.update({modality + "_context": context, modality + "_temperature": artifact})
        temp_paths[modality] = dict(path=t["drive_path"][len(DRIVE_PREFIX):], sha256=sha,
                                    membership_sha256=artifact.membership_sha256, context=context.to_payload())
    receipt = dict(dataset=ds, seed=seed, run_id=prod["run_id"], context_id=prod["context_id"],
                   checkpoint_sha256=checkpoint_sha, checkpoint_path=prod["checkpoint_path"],
                   config_fingerprint=prod["config_fingerprint"], selected_epoch=prod["selected_epoch"],
                   role_manifest_sha256=role_sha, ordered_labels_sha256=ordered_hash(labels), temperatures=temp_paths)
    return Prepared(root, accepted, model, fusion, kwargs, res, cache, receipt)


def t4_runtime():
    require(torch.cuda.is_available(), "Tesla T4 CUDA inference unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    name = torch.cuda.get_device_name(device)
    require(name == "Tesla T4" and torch.cuda.get_device_capability(device) == (7, 5),
            f"Expected Tesla T4, observed {name}")
    require(torch.get_default_dtype() == torch.float32 and not torch.is_autocast_enabled("cuda"),
            "FP32 inference requires default FP32 and CUDA autocast disabled")
    torch.set_float32_matmul_precision("highest")
    return device, dict(device=name, compute_capability=[7, 5], cuda=torch.version.cuda,
                        cudnn=torch.backends.cudnn.version(), torch=str(torch.__version__), python=platform.python_version(),
                        numpy=np.__version__, batch_size=BATCH, branch_dtype="torch.float32", fusion_dtype="torch.float64",
                        matmul_precision=torch.get_float32_matmul_precision(), autocast=False)


def check_data(prepared, data, split):
    require(split in ("validation", "test"), "Invalid evaluation split")
    ids, targets, mask = data["ids"], data["targets"], data["mask"]
    n, width = len(ids), prepared.resources["output_width"]
    require(n == len(set(ids)) == prepared.resources[split + "_count"] and
            list(data["ordered_labels"]) == prepared.resources["ordered_labels"], "Input IDs/count/label order mismatch")
    order = ordered_hash(list(ids))
    for modality, dimension in zip(MODALITIES, (2048, 768)):
        ref = prepared.caches[modality, split]
        require(order == ref["ordered_ids_sha256"] and n == ref["rows"] and
                data["cache_keys"][modality] == ref["key"], "Input cache key or sample order mismatch")
        x = data[modality]
        require(x.device.type == "cpu" and x.shape == (n, dimension) and x.dtype == torch.float32 and
                torch.isfinite(x).all().item(), f"Invalid {modality} feature tensor")
    require(mask.device.type == targets.device.type == "cpu" and mask.dtype == torch.bool and
            mask.shape == (n, 2) and mask.any(dim=1).all().item(), "Invalid availability mask or all-missing row")
    if prepared.roster["dataset"] == "mmimdb":
        require(targets.dtype == torch.float32 and targets.shape == (n, width) and
                ((targets == 0) | (targets == 1)).all().item(), "Invalid multilabel targets")
    else:
        require(targets.dtype == torch.int64 and targets.shape == (n,) and
                ((targets >= 0) & (targets < width)).all().item(), "Invalid multiclass targets")
    require(ordered_hash(targets.long().tolist()) == data["ordered_targets_sha256"], "Target order mismatch")


def fusion_batch(prepared, image, text, mask):
    require(image.dtype == text.dtype == torch.float32 and torch.isfinite(image).all().item() and
            torch.isfinite(text).all().item(), "Invalid raw branch logits")
    result = prepared.fusion(image, text, availability_mask=mask, **prepared.kwargs)
    values = {f.name: getattr(result, f.name) for f in fields(result) if f.name != "availability_mask"}
    require(all(v.dtype == torch.float64 and torch.isfinite(v).all().item() for v in values.values()),
            "Non-finite or unexpected dtype in fusion output")
    return values


def _append(batch, chunks):
    for key, value in batch.items():
        chunks.setdefault(key, []).append(value.detach().cpu())


@torch.inference_mode()
def evaluate_context(row, root, data, split, frozen_threshold=None, *, prepared=None):
    """One paired FP32 forward per batch, two branches of the same selected parent."""
    p = prepared if prepared is not None else prepare_context(row, root)
    require(Path(root).resolve() == p.root, "Prepared dependency root mismatch")
    verify_roster_row(row, p.roster)
    needs_threshold = split == "test" and row["dataset"] == "mmimdb"
    require(frozen_threshold in GRID if needs_threshold else frozen_threshold is None,
            "Frozen threshold incompatible with evaluation split/task")
    check_data(p, data, split)
    device, _ = t4_runtime()
    p.model.to(device)
    chunks = {}
    for start in range(0, len(data["ids"]), BATCH):
        rows = slice(start, start + BATCH)
        mask = data["mask"][rows].to(device)
        image = p.model.image_head(data["image"][rows].to(device), availability_mask=mask).logits
        text = p.model.text_head(data["text"][rows].to(device), availability_mask=mask).logits
        _append(dict(image_logits=image, text_logits=text, **fusion_batch(p, image, text, mask)), chunks)
    result = {k: torch.cat(v) for k, v in chunks.items()}
    from robust_mm.evaluation.task_metrics import _sigmoid, _softmax
    link = _sigmoid if row["dataset"] == "mmimdb" else _softmax
    result.update(ids=list(data["ids"]), targets=data["targets"], availability_mask=data["mask"],
                  decision_probabilities=torch.from_numpy(link(result["logits"].numpy())))
    return result


@torch.inference_mode()
def replay_source(prepared, saved):
    """Replay only the source fusion from serialized raw branches in the same T4 batch shapes."""
    device, _ = t4_runtime()
    chunks = {}
    for start in range(0, len(saved["ids"]), BATCH):
        rows = slice(start, start + BATCH)
        image, text, mask = (torch.as_tensor(saved[k][rows]).to(device)
                             for k in ("image_logits", "text_logits", "availability_mask"))
        _append(fusion_batch(prepared, image, text, mask), chunks)
    return {k: torch.cat(v) for k, v in chunks.items()}
