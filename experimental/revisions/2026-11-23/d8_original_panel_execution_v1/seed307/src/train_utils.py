"""Seed-101 Fashion only. All sample-level files live in the private run directory."""
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fusion import Adaptive, Early, Joint, reliability

SEED = 307
ARMS = ("early_clean", "early_robust", "late_clean", "late_robust", "adaptive_dropout")
CONTROL = "matched_late"
ROLE_SHA = "753197b41fe7fe059377d75d3fb89f7087f9f231c71e3a4f3749b5840692805f"
VAL_CLASSES = sorted(set(range(142)) - {10, 26, 36, 46, 54, 61, 79, 93, 106, 123})
COUNTS = {"head_fit": 22398, "temp_fit": 3200, "gate_fit": 6399, "validation": 8889}
CONDITIONS = ["clean", "missing_image", "missing_text"] + [
    family + "_" + level for family in ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
    for level in ("mild", "medium", "severe")] + ["wrong_image", "wrong_text", "combined_medium"]
OUT = Path("qualification")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def identity(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    require(not path.exists(), "refusing to replace committed " + str(path))
    with temp.open("xb") as f:
        if path.suffix == ".pt":
            torch.save(value, f)
        else:
            f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode("utf8") + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_saved(ref):
    require(sha(ref["path"]) == ref["sha256"], "file hash differs " + ref["path"])
    return torch.load(ref["path"], map_location="cpu", weights_only=False)


def progress(stage, **fields):
    with (OUT / "progress.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"time_unix": time.time(), "stage": stage, **fields}, sort_keys=True) + "\n")


def deadline():
    if time.time() >= float(os.environ["D8_DEADLINE_EPOCH"]):
        raise TimeoutError("time reserved to flush and exit; no retry")


def configure():
    require(Path.cwd().name == f"seed{SEED}" and read("data/dataset.json")["run_seed"] == SEED, "runner/data/seed namespace mismatch")
    os.umask(0o077)
    os.environ["ROBUST_MM_PROJECT_ROOT"] = str(Path("benchmark/vendor").resolve())
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "qualification requires one allocated CUDA device")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") in {":4096:8", ":16:8"}, "deterministic cuBLAS configuration absent")
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def make_model(arm):
    require(arm in ARMS, "unexpected model arm")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        if arm.startswith("early"):
            return Early()
        if arm.startswith("late"):
            return Joint(SEED)
        return Adaptive()


def state_digest(model):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(canonical([key, str(array.dtype), list(array.shape)]))
        h.update(array.tobytes())
    return h.hexdigest()


def member_bindings(store):
    require(list(store.conditions) == CONDITIONS, "ordered 21-condition roster")
    require(set(store.ids) == set(COUNTS), "forbidden or missing role")
    seen = set()
    result = {}
    for role, count in COUNTS.items():
        ids = list(store.ids[role])
        targets = list(map(int, store.targets[role]))
        require(len(set(ids)) == len(ids) == len(targets) == count, role + " size/duplicates")
        require(not seen.intersection(ids), "overlapping roles")
        require(all(0 <= t < 142 for t in targets), "invalid class index")
        seen.update(ids)
        result[role] = {"ordered_ids": ids, "targets": targets, "ids_sha256": identity(ids),
                        "targets_sha256": identity(targets), "count": count}
    require(sorted(set(result["validation"]["targets"])) == VAL_CLASSES == list(store.val_classes),
            "validation class identities differ from frozen 132-class basis")
    return result


def gate_order(ids, epoch):
    def key(sid):
        data = {"protocol": "packet057-gate-fit-batches-v1", "dataset_id": "fashion",
                "role_manifest_sha256": ROLE_SHA, "training_regime": "modality_dropout",
                "run_seed": SEED, "epoch": epoch, "sample_id": sid}
        return hashlib.sha256(canonical(data)).digest(), sid.encode("utf8")
    return sorted(ids, key=key)


def decision_view(d):
    if d.image_corruption == "gaussian_noise":
        return "gaussian_noise_" + d.image_severity
    if d.text_corruption == "token_deletion":
        return "token_deletion_" + d.text_severity
    return "clean"


class Data:
    def __init__(self, store):
        self.store = store
        self.ids = {k: list(v) for k, v in store.ids.items()}
        self.targets = {k: dict(zip(v, map(int, store.targets[k]))) for k, v in self.ids.items()}
        self.positions = {r: {s: i for i, s in enumerate(ids)} for r, ids in self.ids.items()}
        self.banks = {}

    def bank(self, role, name):
        key = role, name
        if key not in self.banks:
            if role == "validation" and name != "clean":
                for old in [k for k in self.banks if k[0] == role and k[1] != "clean"]:
                    del self.banks[old]
            ids = self.ids[role]
            blocks = []
            for i in range(0, len(ids), 512):
                deadline()
                blocks.append(self.store.batch(role, ids[i:i+512], name))
            self.banks[key] = tuple(torch.cat(columns) for columns in zip(*blocks))
            if role == "head_fit" and name != "clean":
                x, t, m, y = self.banks[key]
                cx, ct, cm, cy = self.bank(role, "clean")
                require(torch.equal(cm, m) and torch.equal(cy, y), "training bank target/mask differs")
                if name.startswith("gaussian_noise_"):
                    require(torch.equal(ct, t), "noise resource changed text")
                    self.banks[key] = x, ct, cm, cy
                else:
                    require(name.startswith("token_deletion_") and torch.equal(cx, x), "deletion resource changed image")
                    self.banks[key] = cx, t, cm, cy
        return self.banks[key]

    def batch(self, role, ids, conditions="clean", training_masks=None):
        positions = torch.tensor([self.positions[role][s] for s in ids], dtype=torch.long)
        if isinstance(conditions, str):
            x, t, mask, y = (col.index_select(0, positions) for col in self.bank(role, conditions))
        else:
            x, t, mask, y = (col.index_select(0, positions) for col in self.bank(role, "clean"))
            for name in set(conditions) - {"clean"}:
                where = torch.tensor([i for i, c in enumerate(conditions) if c == name])
                src = positions[where]
                bank = self.bank(role, name)
                x[where] = bank[0][src]
                t[where] = bank[1][src]
                require(torch.equal(mask[where], bank[2][src]) and torch.equal(y[where], bank[3][src]),
                        "perturbed view changed mask or target")
        require(x.shape == (len(ids), 2048) and t.shape == (len(ids), 768) and
                x.dtype == t.dtype == torch.float32 and mask.shape == (len(ids), 2)
                and mask.dtype == torch.bool and y.dtype == torch.long, "feature batch shape or dtype")
        expected = [self.targets[role][s] for s in ids]
        require(y.tolist() == expected and bool(mask.any(1).all()), "batch target/order/mask")
        if training_masks is not None:
            require(mask.all().item(), "training bank returned unexpected availability")
            mask = torch.tensor(training_masks, dtype=torch.bool)
            require(mask.any(1).all().item(), "training decision removed both inputs")
        x = torch.where(mask[:, :1], x, 0.)
        t = torch.where(mask[:, 1:], t, 0.)
        return tuple(a.cuda() for a in (x, t, mask, y))


def forward(arm, model, producer, temperatures, x, t, mask):
    if arm.startswith("late_"):
        _, raw = model.branches(x, t, mask)
        weights = mask.float() / mask.float().sum(1, keepdim=True)
        components = torch.stack([F.log_softmax(raw[:, i], dim=1) for i in range(2)], dim=1)
        log_weights = torch.where(weights > 0, weights.log(), -torch.inf)
        return torch.logsumexp(components + log_weights.unsqueeze(2), 1)
    if arm in ("adaptive_dropout", CONTROL):
        require(not producer.training and not any(p.requires_grad for p in producer.parameters()),
                "producer must be frozen in evaluation mode")
        with torch.no_grad():
            z, raw = producer.branches(x, t, mask)
        if arm == CONTROL:
            # Packet 059A _late_logits, distinct from joint Late's log-sum-exp training path.
            weights = mask.float() / mask.sum(1, keepdim=True)
            p = weights[:, :1] * raw[:, 0].softmax(1) + weights[:, 1:] * raw[:, 1].softmax(1)
            return p.clamp_min(1e-15).log()
        features = reliability(raw, temperatures, mask)
        weights = model.gate(features).masked_fill(~mask, -torch.inf).softmax(1) * mask.float()
        # Historical gate explicitly renormalizes after the softmax and re-applies exact zeros.
        weights = torch.where(mask, weights / weights.sum(1, keepdim=True), 0.)
        return model.classifier((z * weights.unsqueeze(2)).flatten(1))
    return model(x, t, mask)


def summary_cm(cm, basis):
    cm = np.asarray(cm, dtype=np.int64)
    actual, predicted, diagonal = cm.sum(1), cm.sum(0), cm.diagonal()
    denom = actual + predicted
    f1 = np.divide(2. * diagonal, denom, out=np.zeros(142), where=denom > 0)
    return {"macro_f1": float(f1[basis].mean()), "accuracy": float(diagonal.sum() / actual.sum()),
            "predicted_distinct_all142": int(np.count_nonzero(predicted)),
            "predicted_distinct_on_basis": int(np.count_nonzero(predicted[basis])),
            "correct_distinct_on_basis": int(np.count_nonzero(diagonal[basis])),
            "target_classes": int(np.count_nonzero(actual)), "n": int(actual.sum())}


def score(logits, targets):
    require(logits.dtype == torch.float32 and list(logits.shape) == [len(targets), 142]
            and torch.isfinite(logits).all().item(), "invalid saved logits")
    preds = logits.argmax(1).numpy()
    y = np.asarray(targets)
    cm = np.bincount(142 * y + preds, minlength=142 ** 2).reshape(142, 142)
    result = summary_cm(cm, VAL_CLASSES)
    require(result["target_classes"] == 132, "non-full validation scoring")
    result["ce"] = float(F.cross_entropy(logits.double(), torch.as_tensor(y, dtype=torch.long)))
    return result


def batch_size(arm):
    return 256 if arm in ("adaptive_dropout", CONTROL) else 64


@torch.no_grad()
def evaluate(arm, model, producer, temperatures, data, condition, width=None):
    if model is not None:
        model.eval()
    result = []
    ids = data.ids["validation"]
    width = width or batch_size(arm)
    for i in range(0, len(ids), width):
        deadline()
        x, t, mask, _ = data.batch("validation", ids[i:i+width], condition)
        result.append(forward(arm, model, producer, temperatures, x, t, mask).cpu())
    return torch.cat(result)


def load_checkpoint(ref, arm, bindings):
    payload = load_saved(ref)
    require(payload["arm"] == arm and payload["seed"] == SEED and payload["bindings"] == bindings,
            "checkpoint context/binding mismatch")
    model = make_model(arm)
    model.load_state_dict(payload["model"], strict=True)
    require(state_digest(model) == payload["model_state_sha256"], "checkpoint state hash")
    return model.cuda().eval(), payload


def rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all()}

