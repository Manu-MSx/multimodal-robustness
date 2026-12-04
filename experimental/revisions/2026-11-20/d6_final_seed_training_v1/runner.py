"""Isolated CPU fitting adapter for the frozen D6 final-seed roster.

The controller admits the production roster and verified shard tensors, binds the
effective configuration/runtime in the contract, and owns each context's writer.
This module opens only its context's artifacts and the shared model configuration.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import zipfile

import numpy as np
import torch
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "src"))
from robust_mm.evaluation.task_metrics import (
    FASHION_VALIDATION_PRIMARY_LABELS,
    _sigmoid,
    select_global_multilabel_threshold,
)
from robust_mm.models.unimodal import UnimodalProjectionClassifier, load_unimodal_head_config
from robust_mm.training.trainer import TrainerTaskContract

BATCH = 64
EPOCHS = 20
LR = 0.0001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def order_sha(ids):
    raw = json.dumps(list(ids), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_hashes(model_state):
    return {k: hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest()
            for k, v in model_state.items()}


def components(row):
    ds, mod = row["dataset"], row["modality"]
    config = load_unimodal_head_config(PROJECT / "configs/models/unimodal.yaml", dataset_id=ds, modality=mod)
    model = UnimodalProjectionClassifier(config, seed=int(row["seed"])).to("cpu")
    require(all(p.dtype == torch.float32 for p in model.parameters()), "model must initialize in FP32")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    return TrainerTaskContract.for_dataset(ds), model, opt, sch


def check_inputs(row, data, config):
    require(row["panel"] == "final" and int(row["seed"]) in (101, 211, 307, 401, 503), "unadmitted panel or seed")
    require(row["fitting_role"] == "head_fit", "unadmitted fitting role")
    require(int(row["batch"]) == BATCH and int(row["epochs"]) == 20, "batch policy or horizon differs")
    require(not torch.is_autocast_enabled("cpu") and torch.is_grad_enabled(), "CPU FP32 gradients required")
    require(set(data) == {s + "_" + k for s in ("train", "val") for k in ("x", "y", "mask", "ids")},
            "unexpected input partitions or missing data")
    for split, size_key, order_key in (("train", "fit_n", "head_fit_order_sha256"), ("val", "validation_n", "validation_order_sha256")):
        n = int(row[size_key])
        ids, x, y, mask = [data[split + "_" + k] for k in ("ids", "x", "y", "mask")]
        require(len(set(ids)) == len(ids) == n > 0 and order_sha(ids) == row[order_key],
                split + " membership/order differs")
        require(all(v.device.type == "cpu" and not v.requires_grad for v in (x,y,mask)), "CPU detached inputs required")
        require(x.shape == (n, config.input_dimension) and x.dtype == torch.float32, "feature dimensions or dtype")
        require(mask.dtype == torch.bool and tuple(mask.shape) in ((n,), (n,2)), "mask shape or dtype")
        if config.dataset_id == "mmimdb":
            require(y.shape == (n,23) and y.dtype == torch.float32 and ((y == 0) | (y == 1)).all().item(),
                    "unprojected or invalid multilabel targets")
        else:
            require(y.shape == (n,) and y.dtype == torch.int64 and y.min().item() >= 0
                    and y.max().item() < config.output_dimension, "invalid multiclass targets")
    require(set(data["train_ids"]).isdisjoint(data["val_ids"]), "training/validation overlap")
    steps = math.ceil(len(data["train_ids"]) / BATCH)
    require(steps == int(row["updates_per_epoch"]) and 20 * steps == int(row["updates_per_full_fit"]),
            "update schedule differs")


def masks_for(data, modality):
    masks = {}
    column = 0 if modality == "image" else 1
    for split in ("train", "val"):
        stream = data[split + "_mask"]
        if stream.ndim == 1:
            mask = torch.ones(len(stream), 2, dtype=torch.bool)
            mask[:, column] = stream
        else:
            mask = stream
            require(mask[:, 1-column].all().item(), "Packet040 unused mask column must be true")
        masks[split] = mask
    return masks


def validation_score(task, logits, targets):
    if task.dataset_id == "mmimdb":
        selection = select_global_multilabel_threshold(
            targets, logits, task.threshold_grid, split="validation", label_space_identity=task.label_space_identity)
        return selection.validation_macro_f1, selection.threshold, [
            [entry.threshold, entry.macro_f1] for entry in selection.validation_trace]
    labels = FASHION_VALIDATION_PRIMARY_LABELS if task.dataset_id == "fashion" else tuple(range(24))
    predictions = np.argmax(logits.numpy(), axis=1)
    return float(f1_score(targets.numpy(), predictions, labels=list(labels), average="macro", zero_division=0)), None, []


def training_score(task, logits, targets, threshold):
    """Diagnostic on original, pre-update minibatch logits using the epoch's validation rule."""
    if task.dataset_id == "mmimdb":
        pred = _sigmoid(logits.numpy().astype(np.float64)) >= threshold
        truth = targets.numpy().astype(bool)
        tp, predicted, actual = (arr.sum(axis=0) for arr in (pred & truth, pred, truth))
    else:
        pred = logits.numpy().argmax(axis=1)
        truth = targets.numpy()
        tp, predicted, actual = (np.bincount(x, minlength=task.output_dimension) for x in (pred[pred == truth], pred, truth))
    denominator = actual + predicted
    per_class = np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    counts = dict(tp=tp.tolist(), predicted=predicted.tolist(), actual=actual.tolist())
    return float(per_class.mean()), counts


def select_epoch(history, epoch, score, threshold):
    if not history or score > history[-1]["best_macro_f1"]:
        return True, epoch, score, threshold
    prev = history[-1]
    return False, prev["best_epoch"], prev["best_macro_f1"], prev["best_threshold"]


def batch_weighted(losses, n):
    return sum(loss * min(BATCH, n - j*BATCH) for j,loss in enumerate(losses)) / n


def step_count(opt):
    steps = [param["step"].item() for param in opt.state.values()]
    require(len(steps) == 4 and len(set(steps)) == 1 and steps[0].is_integer(), "independent AdamW parameter steps differ")
    return int(steps[0])


def fit_epoch(epoch, history, model, opt, sch, task, data, masks):
    lr = opt.param_groups[0]["lr"]
    n = len(data["train_ids"])
    train_logits, train_losses = [], []
    model.train()
    for start in range(0, n, BATCH):
        ix = slice(start, start + BATCH)
        opt.zero_grad(set_to_none=True)
        logits = model(data["train_x"][ix], availability_mask=masks["train"][ix]).logits
        loss = task.loss(logits, data["train_y"][ix])
        value = float(loss.detach())
        require(math.isfinite(value), "nonfinite training loss")
        loss.backward()
        opt.step()
        train_losses.append(value)
        train_logits.append(logits.detach())
    sch.step()
    val_logits, val_losses = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(data["val_ids"]), BATCH):
            ix = slice(start, start + BATCH)
            logits = model(data["val_x"][ix], availability_mask=masks["val"][ix]).logits
            val_losses.append(float(task.loss(logits, data["val_y"][ix])))
            val_logits.append(logits)
    model.train()
    logits = torch.cat(val_logits)
    require(torch.isfinite(logits).all().item() and all(map(math.isfinite, val_losses)), "nonfinite validation result")
    score, threshold, grid = validation_score(task, logits, data["val_y"])
    training_f1, confusion = training_score(task, torch.cat(train_logits), data["train_y"], threshold)
    improved, best_epoch, best_score, best_threshold = select_epoch(history, epoch, score, threshold)
    steps = step_count(opt)
    require(steps == epoch * len(train_losses), "unexpected optimizer update count")
    metrics = dict(epoch=epoch, training_loss=batch_weighted(train_losses,n), training_macro_f1=training_f1,
                   validation_loss=batch_weighted(val_losses,len(data["val_ids"])), validation_macro_f1=score,
                   selected_threshold=threshold, threshold_scores=grid, validation_improved=improved,
                   best_epoch=best_epoch, best_macro_f1=best_score, best_threshold=best_threshold,
                   learning_rate=lr, learning_rate_next=opt.param_groups[0]["lr"],
                   optimizer_steps=steps, epoch_updates=len(train_losses))
    return metrics, logits, train_losses, confusion


def capture_rng():
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=(name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached))


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    name, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, gauss, cached))


def atomic_write(path, writer):
    # Context lock is held by the controller. The temp file is on the same volume.
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + "-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_summary(path, summary):
    raw = (json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(raw))


def save_bundle(path, bundle):
    require(not path.exists(), "immutable checkpoint already exists")
    atomic_write(path, lambda stream: torch.save(bundle, stream))
    return dict(file=path.name, sha256=file_sha(path))


def checkpoint(epoch, identity, model, opt, sch, previous_sha):
    state = model.state_dict()
    require(all(torch.isfinite(t).all().item() for t in state.values()), "nonfinite model parameters")
    for group in opt.state.values():
        require(all(torch.isfinite(t).all().item() for t in group.values()), "nonfinite optimizer state")
    return dict(identity=identity, epoch=epoch, model_state=state, model_tensor_sha256=tensor_hashes(state),
                optimizer_state=opt.state_dict(), scheduler_state=sch.state_dict(), rng_state=capture_rng(),
                previous_sha256=previous_sha)


def summary_for(identity, initial, history):
    refs = [{"file": r["file"], "sha256": r["sha256"]} for r in history]
    return dict(identity=identity, initial=initial, history=history, completed_epochs=len(history),
                selected=refs[history[-1]["best_epoch"]-1] if history else None,
                last=refs[-1] if refs else initial, periodic=refs[4::5],
                optimizer_steps=history[-1]["optimizer_steps"] if history else 0)


def read_bundle(out, epoch, identity, previous_sha, indexed):
    filename = "initial.pt" if epoch == 0 else f"epoch_{epoch:02d}.pt"
    path = out / filename
    digest = file_sha(path)
    ref = dict(file=filename, sha256=digest)
    if indexed is not None:
        require(all(indexed[k] == v for k,v in ref.items()), "checkpoint digest differs: " + filename)
    else:
        # A crash can leave a complete atomic bundle one commit ahead of the
        # SHA-index. Check all serialized storage CRCs before recovering it.
        with zipfile.ZipFile(path) as archive:
            require(archive.testzip() is None, "unindexed bundle integrity differs: " + filename)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require((ck["identity"], ck["epoch"], ck["previous_sha256"]) == (identity, epoch, previous_sha),
            "checkpoint identity, epoch or predecessor differs")
    require(tensor_hashes(ck["model_state"]) == ck["model_tensor_sha256"], "model tensor digest differs")
    return ck, ref


def run_context(row, data, out, binding):
    """Run/resume one single-writer admitted context, returning its durable index."""
    task, model, opt, sch = components(row)
    check_inputs(row, data, model.config)
    masks = masks_for(data, row["modality"])
    identity = {k: row[k] for k in ("context_id","run_id","config_fingerprint","dataset","modality")}
    identity.update(binding=binding, seed=int(row["seed"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = out / "summary.json"
    stored = json.loads(index.read_bytes()) if index.exists() else None
    files = sorted(p.name for p in out.glob("epoch_*.pt"))
    require(len(files) <= EPOCHS and files == [f"epoch_{n:02d}.pt" for n in range(1,len(files)+1)],
            "checkpoint sequence has gaps or excess epochs")
    if stored is not None:
        require(stored["identity"] == identity, "summary identity differs")
        require(stored["completed_epochs"] == len(stored["history"]) <= len(files), "indexed epochs missing")
    history = []
    if (out / "initial.pt").exists():
        ck, initial = read_bundle(out, 0, identity, None, stored["initial"] if stored else None)
        require(ck["model_tensor_sha256"] == tensor_hashes(model.state_dict()), "seeded initialization differs")
        previous_sha = initial["sha256"]
        for epoch in range(1,len(files)+1):
            indexed = stored["history"][epoch-1] if stored and epoch <= len(stored["history"]) else None
            ck, ref = read_bundle(out, epoch, identity, previous_sha, indexed)
            metrics = ck["metrics"]
            expected = select_epoch(history,epoch,metrics["validation_macro_f1"],metrics["selected_threshold"])
            require(tuple(metrics[k] for k in ("validation_improved","best_epoch","best_macro_f1","best_threshold")) == expected
                    and metrics["epoch"] == epoch and metrics["optimizer_steps"] == epoch*int(row["updates_per_epoch"]),
                    "checkpoint selection or optimizer count differs")
            item = {**metrics, **ref}
            require(indexed is None or indexed == item, "persisted epoch history differs")
            history.append(item)
            previous_sha = ref["sha256"]
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sch.load_state_dict(ck["scheduler_state"])
        require(sch.last_epoch == len(history) and (not history or step_count(opt) == history[-1]["optimizer_steps"]),
                "restored optimizer or scheduler boundary differs")
        restore_rng(ck["rng_state"])
    else:
        require(stored is None and not files, "missing epoch-zero checkpoint")
        seed = identity["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        initial = save_bundle(out / "initial.pt", checkpoint(0, identity, model, opt, sch, None))
    if stored is not None:
        require(stored == summary_for(identity, initial, history[:stored["completed_epochs"]]), "persisted summary differs")
    summary = summary_for(identity, initial, history)
    if summary != stored:
        write_summary(index, summary)
    for epoch in range(len(history)+1, EPOCHS+1):
        metrics, logits, losses, confusion = fit_epoch(epoch, history, model, opt, sch, task, data, masks)
        ck = checkpoint(epoch, identity, model, opt, sch, summary["last"]["sha256"])
        ck.update(metrics=metrics, val_logits=logits, training_batch_losses=losses, training_confusion=confusion)
        ref = save_bundle(out / f"epoch_{epoch:02d}.pt", ck)
        history.append({**metrics, **ref})
        summary = summary_for(identity, initial, history)
        write_summary(index, summary)
    return summary
