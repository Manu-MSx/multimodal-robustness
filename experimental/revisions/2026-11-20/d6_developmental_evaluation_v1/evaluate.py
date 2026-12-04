"""Clean-test inference for frozen Packet040 and C5 development unimodal checkpoints.

The controller admits the roster, preflights resources and owns the single writer.
No CLI or file-discovery entry point is exposed here.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "src"))
from robust_mm.evaluation.task_metrics import FASHION_TEST_PRIMARY_LABELS, _sigmoid
from robust_mm.models.unimodal import UnimodalProjectionClassifier, load_unimodal_head_config


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordered_sha(values):
    raw = json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B")).hexdigest()


def identity_from(row, binding):
    dataset, modality, seed = row["dataset"], row["modality"], int(row["seed"])
    require(dataset in ("fashion", "mmimdb", "n24news") and modality in ("image", "text")
            and seed in (17, 23, 42), "context outside developmental panel")
    require(row["context_id"] == f"{dataset}__{modality}__seed-{seed}", "context identity differs")
    require((row["evaluation_split"],row["evaluation_condition"],row["evaluation_device"],int(row["batch_size"]))
            == ("test","clean","CPU FP32",64), "evaluation conditions differ")
    epoch = int(row["selected_epoch"])
    require(1 <= epoch <= 20, "invalid selected epoch")
    threshold = None if row["threshold"] in (None, "") else float(row["threshold"])
    require(threshold in (.3,.4,.5,.6,.7) if dataset == "mmimdb" else threshold is None,
            "invalid selected threshold")
    ident = {key: row[key] for key in ("context_id", "run_id", "dataset", "modality", "config_fingerprint",
                                         "checkpoint_sha256", "label_identity")}
    return dict(ident, seed=seed, binding=binding, selected_epoch=epoch, threshold=threshold)


def load_selected(row, identity, config):
    """Verify serialized bytes before loading even the historical NumPy RNG pickle."""
    relative = Path(row["checkpoint_path"])
    require(not relative.is_absolute() and ".." not in relative.parts, "expected project-relative checkpoint")
    path = PROJECT / relative
    require(config.label_space_identity == identity["label_identity"], "checkpoint label contract differs")
    seed = identity["seed"]
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == identity["checkpoint_sha256"],
                "checkpoint file digest differs")
        stream.seek(0)
        ck = torch.load(stream, map_location="cpu", weights_only=seed != 17)
    ident = ck["identity"]
    require(all(ident[k] == identity[k] for k in ("seed", "run_id", "config_fingerprint")),
            "checkpoint run identity differs")
    expected_epoch, threshold = identity["selected_epoch"], identity["threshold"]
    expected_score = float(row["selected_validation_f1"])
    if seed == 17:
        early = ck["early_stop_state"]
        cfg = ident["experiment_config"]
        require(ident["architecture_metadata"] == config.checkpoint_metadata() and ident["corruption_id"] is None
                and cfg["model_name"] == "unimodal_" + identity["modality"] and cfg["dataset"] == identity["dataset"]
                and cfg["seed"] == seed and cfg["training_regime"] == "clean" and cfg["fitting_role"] == "head_fit",
                "historical independent model identity differs")
        require(early["best_completed_epoch"] == ck["completed_epoch"] == expected_epoch
                and early["selected_threshold"] == threshold and ck["best_metric"] == expected_score,
                "historical checkpoint selection differs")
    else:
        require(all(ident[k] == identity[k] for k in ("dataset", "modality", "context_id"))
                and ident["binding"] == row["training_contract_sha256"], "training contract identity differs")
        m = ck["metrics"]
        require(ck["epoch"] == m["epoch"] == m["best_epoch"] == expected_epoch and m["validation_improved"] is True
                and threshold == m["selected_threshold"] == m["best_threshold"]
                and expected_score == m["validation_macro_f1"] == m["best_macro_f1"], "checkpoint selection differs")
    state = ck["model_state"]
    expected = json.loads(row["tensor_sha256"])
    shapes = {"projection.weight": (256,config.input_dimension), "projection.bias": (256,),
              "classifier.weight": (config.output_dimension,256), "classifier.bias": (config.output_dimension,)}
    require(set(state) == set(expected) == set(shapes), "unexpected independent model parameters")
    for key, tensor in state.items():
        require(tensor.device.type == "cpu" and tensor.dtype == torch.float32 and tensor.shape == shapes[key]
                and torch.isfinite(tensor).all().item() and tensor_sha(tensor) == expected[key],
                "model parameter shape, dtype or digest differs: " + key)
    if seed != 17:
        require(expected == ck["model_tensor_sha256"], "embedded model parameter digest differs")
    return state


def verify_inputs(row, data, config):
    require(set(data) == {"ids", "targets", "x", "mask"}, "expected exactly the clean-test input stream")
    ids, y, x, mask = [data[k] for k in ("ids","targets","x","mask")]
    n = int(row["test_n"])
    require(len(set(ids)) == len(ids) == n > 0 and all(isinstance(i,str) and i for i in ids)
            and ordered_sha(list(ids)) == row["test_order_sha256"], "test membership or order differs")
    require(all(v.device.type == "cpu" and not v.requires_grad for v in (y,x,mask)), "CPU detached inputs required")
    require(x.dtype == torch.float32 and x.shape == (n,config.input_dimension) and torch.isfinite(x).all().item(),
            "test feature dtype, shape or values differ")
    unused_column = 1 if config.modality == "image" else 0
    require(mask.dtype == torch.bool and mask.shape == (n,2) and mask[:,unused_column].all().item(),
            "invalid cached modality availability mask")
    if config.dataset_id == "mmimdb":
        require(y.dtype == torch.float32 and y.shape == (n,23) and ((y == 0) | (y == 1)).all().item(),
                "invalid MM-IMDb modeled targets")
    else:
        require(y.dtype == torch.int64 and y.shape == (n,) and y.min().item() >= 0
                and y.max().item() < config.output_dimension, "invalid multiclass test targets")
        if config.dataset_id == "fashion":
            require(set(y.tolist()) == set(FASHION_TEST_PRIMARY_LABELS), "Fashion test support differs")
    require(ordered_sha(y.to(torch.int64).tolist()) == row["test_targets_sha256"], "test target order differs")


def score_test(dataset, logits, targets, threshold):
    """Original primary task metric and the exact decisions it received."""
    if dataset == "mmimdb":
        require(threshold in (.3,.4,.5,.6,.7), "missing frozen MM-IMDb threshold")
        decisions = _sigmoid(logits.numpy().astype(np.float64)) >= threshold
        score = f1_score(targets.numpy(), decisions, average="macro", zero_division=0)
        labels = list(range(23))
    else:
        require(threshold is None and dataset in ("fashion","n24news"), "invalid multiclass decision rule")
        labels = list(FASHION_TEST_PRIMARY_LABELS if dataset == "fashion" else range(24))
        decisions = np.argmax(logits.numpy(), axis=1).astype(np.int64)
        score = f1_score(targets.numpy(), decisions, labels=labels, average="macro", zero_division=0)
    return torch.from_numpy(decisions), float(score), labels


@torch.inference_mode()
def infer(config, identity, state, data):
    model = UnimodalProjectionClassifier(config, seed=identity["seed"]).to("cpu")
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    require(all(p.dtype == torch.float32 for p in model.parameters()) and not torch.is_autocast_enabled("cpu"),
            "FP32 CPU forward required")
    outputs = []
    for start in range(0,len(data["ids"]),64):
        ix = slice(start,start+64)
        outputs.append(model(data["x"][ix], availability_mask=data["mask"][ix]).logits)
    return torch.cat(outputs)


def durable_file(path, writer):
    # Only the controller's lock owner can write here. Retry may replace its
    # previous unpublished temp file after an interrupt.
    scratch = path.with_name(path.name + ".tmp")
    require(not path.exists(), "immutable cell artifact already exists: " + path.name)
    with scratch.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(scratch,path)


def verify_prediction_record(bundle, identity, data, config):
    require(bundle["identity"] == identity and bundle["ids"] == list(data["ids"]), "prediction record identity differs")
    targets, logits, decisions = [bundle[k] for k in ("targets","logits","decisions")]
    require(targets.dtype == data["targets"].dtype and torch.equal(targets,data["targets"]), "saved targets differ")
    require(logits.dtype == torch.float32 and logits.shape == (len(bundle["ids"]),config.output_dimension)
            and torch.isfinite(logits).all().item(), "invalid saved logits")
    actual, score, labels = score_test(config.dataset_id, logits, targets, identity["threshold"])
    require(decisions.dtype == actual.dtype and torch.equal(decisions,actual), "saved decisions differ")
    return score, labels


def evaluate_cell(row, data, dest, binding):
    """Publish or verify a complete immutable result for one controller-admitted cell."""
    identity = identity_from(row,binding)
    config = load_unimodal_head_config(PROJECT / "configs/models/unimodal.yaml",
                                       dataset_id=row["dataset"], modality=row["modality"])
    require((row["architecture"],int(row["input_dimension"]),int(row["projection_dimension"]),int(row["output_dimension"]))
            == (config.model_family,config.input_dimension,config.projection_dimension,config.output_dimension),
            "registered head architecture differs")
    require(int(row["primary_classes"]) == (len(FASHION_TEST_PRIMARY_LABELS) if config.dataset_id == "fashion"
                                            else config.output_dimension), "primary label basis differs")
    state = load_selected(row,identity,config)
    verify_inputs(row,data,config)
    dest = Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Directory publication makes the predictions and manifest visible together.
    # A complete staged prediction survives a crash before its manifest is published.
    if dest.exists() and not any(dest.iterdir()):
        dest.rmdir()
    committed = dest.exists()
    work = dest if committed else dest.with_name("." + dest.name + ".staging")
    work.mkdir(exist_ok=True)
    predictions, marker = work / "predictions.pt", work / "manifest.json"
    stored = json.loads(marker.read_bytes()) if marker.exists() else None
    require(not committed or stored is not None, "missing committed cell manifest")
    if predictions.exists():
        with predictions.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(stored is None or stored["predictions_sha256"] == digest, "prediction file digest differs")
            if stored is None:
                with zipfile.ZipFile(stream) as archive:
                    require(archive.testzip() is None, "incomplete staged predictions")
            stream.seek(0)
            bundle = torch.load(stream, weights_only=True, map_location="cpu")
    else:
        require(stored is None and not committed, "missing committed predictions")
        logits = infer(config,identity,state,data)
        require(torch.isfinite(logits).all().item(), "nonfinite clean-test logits")
        decisions, _, _ = score_test(row["dataset"], logits, data["targets"], identity["threshold"])
        bundle = dict(identity=identity, ids=list(data["ids"]), targets=data["targets"], logits=logits, decisions=decisions)
        durable_file(predictions,lambda stream: torch.save(bundle,stream))
        digest = file_sha(predictions)
    score, labels = verify_prediction_record(bundle,identity,data,config)
    manifest = dict(identity=identity, roster_row=dict(row), count=len(data["ids"]), primary_macro_f1=score,
                    primary_labels=labels, predictions_sha256=digest, ordered_ids_sha256=row["test_order_sha256"],
                    targets_sha256=tensor_sha(bundle["targets"]), logits_sha256=tensor_sha(bundle["logits"]),
                    decisions_sha256=tensor_sha(bundle["decisions"]), model_tensor_sha256=json.loads(row["tensor_sha256"]),
                    features_sha256=tensor_sha(data["x"]), availability_sha256=tensor_sha(data["mask"]))
    if stored is not None:
        require(stored == manifest, "cell manifest does not match bound inputs, predictions or score")
    else:
        encoded = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        durable_file(marker,lambda stream: stream.write(encoded))
    require({p.name for p in work.iterdir()} == {"predictions.pt","manifest.json"}, "unexpected files in cell")
    if not committed:
        work.rename(dest)
    return manifest
