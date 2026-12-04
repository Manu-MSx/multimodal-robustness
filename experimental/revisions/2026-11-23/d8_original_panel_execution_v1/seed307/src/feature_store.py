"""Immutable seed-PANEL_SEED D8 feature banks and ordered, role-constrained batch access.

Run once from the offline allocation root after independent input readback.
Physical banks follow the original split order. Missingness, swapping and
combined-medium views reference existing rows; an encoder never sees a mask.
"""
from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np


ROLE_COUNTS = {"head_fit": 22398, "temp_fit": 3200, "gate_fit": 6399, "validation": 8889}
FAMILIES = {"image": ("gaussian_noise", "gaussian_blur", "jpeg"),
            "text": ("token_deletion", "truncation")}
CORRUPTIONS = {f for families in FAMILIES.values() for f in families}
LEVELS = ("mild", "medium", "severe")
CONDITIONS = ["clean", "missing_image", "missing_text",
              *(f"{f}_{level}" for fs in FAMILIES.values() for f in fs for level in LEVELS),
              "wrong_image", "wrong_text", "combined_medium"]
TRAIN_VARIANTS = [f"{f}_{level}" for f in ("gaussian_noise", "token_deletion") for level in LEVELS]
WIDTH = {"image": 2048, "text": 768}
BLOCK = {"image": 32, "text": 16}
SHARD = 512
LABEL_HASH = "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sample_seed(sid, family, severity, global_seed):
    identity = {"protocol": "corruption-seed-v1", "sample_id": sid, "corruption_family": family,
                "severity": severity, "global_seed": global_seed}
    return int(digest(identity)[:16], 16) & ((1 << 63) - 1)


def persist(path, writer, exclusive=True):
    if exclusive:
        check(not path.exists(), "refusing to replace feature artifact")
    temp = path.with_name(path.name + ".partial")
    with temp.open("xb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_json(path, record, exclusive=True):
    blob = json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False).encode() + b"\n"
    persist(path, lambda f: f.write(blob), exclusive)


def load_json(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def slot(condition, mod):
    if condition == "combined_medium":
        return "gaussian_noise_medium" if mod == "image" else "token_deletion_medium"
    if condition.rsplit("_", 1)[0] in FAMILIES[mod]:
        return condition
    return "clean"


def check_access(role, condition):
    permitted = CONDITIONS if role == "validation" else (
        ["clean", "missing_image", "missing_text", *TRAIN_VARIANTS] if role == "head_fit" else ["clean"])
    check(role in ROLE_COUNTS and condition in permitted, "condition unavailable for consumer role")


PANEL_SEED = 307


class InputPlan:
    def __init__(self, data):
        self.meta = load_json(data / "dataset.json")
        self.data = data
        check(self.meta["version"] == "d8-seed307-panel-input-v1" and
              self.meta["heldout_ids_in_payload"] == 0 and self.meta["qualification_authorized"] is False and self.meta["train_validation_execution_authorized"] is True and self.meta["run_seed"] == PANEL_SEED and
              self.meta["production_authorized"] is False, "unexpected dataset edition or authority")
        for filename, identity in (("rows.jsonl", "rows_sha256"), ("train_order.json", "train_order_sha256"),
                                   ("conditions.jsonl", "conditions_sha256")):
            check(hash_file(data / filename) == self.meta[identity], "input file digest differs from sealed dataset")
        self.rows, self.roles = {}, defaultdict(list)
        for r in lines(data / "rows.jsonl"):
            sid, role = r["sample_id"], r["role"]
            check(role in ROLE_COUNTS and r["split"] == ("validation" if role == "validation" else "train")
                  and type(r["target"]) is int and 0 <= r["target"] < 142
                  and sid not in self.rows, "invalid row identity, target or split")
            self.rows[sid] = r
            self.roles[role].append(sid)
        check({r: len(ids) for r, ids in self.roles.items()} == ROLE_COUNTS, "unexpected role counts")
        check({r: digest(ids) for r, ids in self.roles.items()} == self.meta["role_order_sha256"],
              "fitting-role order differs from sealed dataset")
        check(self.meta["label_order_sha256"] == LABEL_HASH, "unexpected class mapping")
        self.orders = {"train": load_json(data / "train_order.json"), "validation": self.roles["validation"]}
        check(len(self.orders["train"]) == len(set(self.orders["train"])) == 31997 and
              set(self.orders["train"]) == set(self.rows) - set(self.orders["validation"]),
              "training bank order is not the disjoint union of training roles")
        self.pos = {s: {sid: i for i, sid in enumerate(ids)} for s, ids in self.orders.items()}
        self.seeds, self.donors = {}, {}
        self._read_conditions()

    def _read_conditions(self):
        seen, combined, counts = {}, {}, defaultdict(int)
        for r in lines(self.data / "conditions.jsonl"):
            split, sid, name = r["base_split"], r["sample_id"], r["condition"]
            check(split in self.pos and sid in self.pos[split], "condition recipient split")
            n, i = len(self.orders[split]), self.pos[split][sid]
            allowed = TRAIN_VARIANTS + ["clean", "missing_image", "missing_text"] if split == "train" else CONDITIONS
            check(name in allowed, "unknown condition or bank")
            check(r["availability"] == {"image": name != "missing_image", "text": name != "missing_text"},
                  "unexpected availability")
            key = split, name
            if key not in seen:
                seen[key] = np.zeros(n, dtype=bool)
            check(i == counts[key], "condition row order differs from original split order")
            counts[key] += 1
            check(not seen[key][i], "duplicate condition member")
            seen[key][i] = True
            donor = r["source_sample_id_if_swapped"]
            if name in ("wrong_image", "wrong_text"):
                check(donor in self.pos["validation"] and donor != sid and
                      self.rows[donor]["target"] != self.rows[sid]["target"], "misbound donor")
                if name not in self.donors:
                    self.donors[name] = np.full(n, -1, dtype=np.int32)
                self.donors[name][i] = self.pos[split][donor]
            else:
                check(donor is None, "unexpected donor")
            pieces = r["components"] if name == "combined_medium" else [r]
            if name == "combined_medium":
                check(len(pieces) == 2 and {p["affected_modality"] for p in pieces} == set(WIDTH),
                      "combined resource components")
            for piece in pieces:
                mod, family = piece["affected_modality"], piece["corruption_type"]
                if family not in CORRUPTIONS:
                    check(name in ("clean", "missing_image", "missing_text", "wrong_image", "wrong_text"),
                          "unexpected corruption kernel")
                    continue
                level = piece["severity"]
                variant = family + "_" + level
                check(mod in FAMILIES and family in FAMILIES[mod] and level in LEVELS and
                      slot(name, mod) == variant, "incorrect family/level/modality")
                seed = piece["random_seed"]
                check(type(seed) is int and seed == sample_seed(sid, family, level, PANEL_SEED if split == "train" else 42),
                      "incorrect seed-specific raw transformation")
                key = split, variant
                dest = combined if name == "combined_medium" else self.seeds
                if key not in dest:
                    dest[key] = np.zeros(n, dtype=np.uint64)
                dest[key][i] = seed
        for name in CONDITIONS:
            check(("validation", name) in seen, "incomplete validation resource roster")
        for name in TRAIN_VARIANTS:
            check(("train", name) in seen, "incomplete training bank")
        check(all(v.all() for v in seen.values()), "incomplete condition membership")
        check(set(combined) == {("validation", "gaussian_noise_medium"), ("validation", "token_deletion_medium")}
              and all(np.array_equal(v, self.seeds[k]) for k, v in combined.items()),
              "combined realization differs from component banks")
        check(all((d >= 0).all() for d in self.donors.values()), "missing donor mapping")

    def index(self):
        return {"orders": self.orders, "roles": self.roles, "donors": {k: v.tolist() for k, v in self.donors.items()},
                "targets": {sid: r["target"] for sid, r in self.rows.items()}}

    def banks(self):
        for split in self.orders:
            for mod, families in FAMILIES.items():
                variants = [f + "_" + l for f in families for l in LEVELS]
                yield from ((split, mod, v) for v in ["clean", *variants]
                            if split == "validation" or v == "clean" or v in TRAIN_VARIANTS)


class Measurements:
    """One append-only timing record per completed shard; no unbounded event list."""
    def __init__(self, directory, deadline):
        self.dir, self.deadline = directory, deadline
        self.details = {}
        self.pending = []
        self.started = time.monotonic()
        self.shards = 0

    def guard(self):
        if time.time() >= self.deadline:
            raise TimeoutError("feature extraction reached allocation flush deadline")

    def measure(self, name, function, n, **meta):
        import torch
        self.guard()
        torch.cuda.synchronize()
        begin = time.monotonic()
        result = function()
        torch.cuda.synchronize()
        self.pending.append(dict(stage=name, n=n, seconds=time.monotonic()-begin, **meta))
        return result

    def completed(self, shard):
        import torch
        self.shards += 1
        entry = {"shard": shard, "blocks": self.pending, "elapsed_s": time.monotonic() - self.started,
                 "cuda_peak_allocated": torch.cuda.max_memory_allocated()}
        with (self.dir / "timings.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.pending.clear()
        write_json(self.dir / "progress.json", {"completed_shards": self.shards, "latest": shard,
                   "elapsed_s": entry["elapsed_s"], "status": "extracting"}, exclusive=False)


def encode_image(cache, rows, blob, requests, name):
    """Stage-1 image block, reading the identical bound JPEG bytes from a seekable archive."""
    import torch
    from PIL import Image
    from robust_mm.data.image_corruptions import corrupt_image

    def prepare():
        batch = []
        for sid, family, level, seed in requests:
            row = rows[sid]
            blob.seek(row["image_offset"])
            image = blob.read(row["image_bytes"])
            check(len(image) == row["image_bytes"] and hashlib.sha256(image).hexdigest() == row["image_sha256"],
                  "JPEG offset/length/digest mismatch")
            with Image.open(io.BytesIO(image)) as im:
                rgb = im.convert("RGB")
            if family != "clean":
                rgb = corrupt_image(rgb, family, level, seed)
            batch.append(cache.transform(rgb))
        return torch.stack(batch)

    n, ev = len(requests), cache.evidence
    x = ev.measure("image_decode_perturb_preprocess", prepare, n, path=name)
    with torch.no_grad():
        def forward():
            return cache.visual(x.cuda()).cpu()
        result = ev.measure("image_encode_transfer", forward, n, path=name)
        check(result.dtype == torch.float32 and result.shape == (n, WIDTH["image"]) and torch.isfinite(result).all(),
              "nonfinite/wrong-shape image features")
        if "image" not in cache.checked:
            replay = ev.measure("image_repeat_fixed_batch", forward, n, path=name)
            torch.testing.assert_close(result, replay, atol=1e-6, rtol=1e-5)
            ev.details["image_repeat_max_abs"] = (replay - result).abs().max().item()
            cache.checked.add("image")
    return result


def verify_shard(path, record, full=True):
    check(path.stat().st_size == record["bytes"] and (not full or hash_file(path) == record["sha256"]),
          "feature shard size or SHA mismatch")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    check(matrix.shape == (record["count"], WIDTH[record["modality"]]) and matrix.dtype == np.float32
          and (not full or np.isfinite(matrix).all()), "invalid feature matrix")
    return matrix


def verify_manifest(directory, manifest, full, guard=lambda: None):
    expected, known = set(), set()
    for key, count in manifest["bank_counts"].items():
        split, mod, name = key.split("/")
        check(split in ("train", "validation") and count == (31997 if split == "train" else 8889),
              "bank membership size mismatch")
        for offset in range(0, count, SHARD):
            path = key + "/" + str(offset) + ".npy"
            rec = manifest["shards"][path]
            check(rec["start"] == offset and rec["count"] == min(SHARD, count-offset) and rec["modality"] == mod,
                  "shard roster or extent mismatch")
            guard()
            if full:
                verify_shard(directory / path, rec, full=True)
            expected.add(path)
        known.add((split, mod, name))
    physical = {(s, m, v) for s in ("train", "validation") for m, families in FAMILIES.items()
                for v in ["clean", *(f + "_" + l for f in families for l in LEVELS)]
                if s == "validation" or v == "clean" or v in TRAIN_VARIANTS}
    check(known == physical and expected == set(manifest["shards"]), "bank materialization roster mismatch")


class FeatureStore:
    @classmethod
    def open(cls, run_root=Path(".")):
        directory = Path(run_root) / "feature_store"
        marker = load_json(directory / "COMPLETE.json")
        check(marker["manifest_sha256"] == hash_file(directory / "MANIFEST.json")
              and marker["full_readback"] is True, "incomplete feature store")
        manifest = load_json(directory / "MANIFEST.json")
        check(manifest["index_sha256"] == hash_file(directory / "index.json") and
              manifest["data_sha256"] == hash_file(Path(run_root) / "data" / "dataset.json") and
              manifest["model_pins_sha256"] == hash_file(Path(run_root) / "model_pins.json"),
              "misbound feature store")
        check(manifest["run_seed"] == PANEL_SEED, "feature namespace seed mismatch")
        verify_manifest(directory, manifest, full=False)
        return cls(directory, manifest, load_json(directory / "index.json"))

    def __init__(self, directory, manifest, idx):
        self.directory, self.manifest = directory, manifest
        self.ids = idx["roles"]
        self.targets = {r: [idx["targets"][sid] for sid in ids] for r, ids in self.ids.items()}
        self._targets = idx["targets"]
        self._members = {r: set(ids) for r, ids in self.ids.items()}
        self._positions = {s: {sid: i for i, sid in enumerate(ids)} for s, ids in idx["orders"].items()}
        self._donors = idx["donors"]
        self.val_classes = sorted(set(self.targets["validation"]))
        check(len(self.val_classes) == 132, "incorrect represented validation class basis")
        self.conditions = CONDITIONS.copy()
        self._read = lru_cache(maxsize=96)(self._read_shard)

    def _read_shard(self, rel):
        return verify_shard(self.directory / rel, self.manifest["shards"][rel], full=False)

    def gather(self, role, members, conditions=None):
        check(role in self.ids and len(members) > 0, "invalid role or empty feature batch")
        split = "validation" if role == "validation" else "train"
        if conditions is None:
            names = ["clean"] * len(members)
        elif isinstance(conditions, str):
            names = [conditions] * len(members)
        else:
            names = conditions
        check(len(names) == len(members), "condition/batch size mismatch")
        indices, mask = {m: defaultdict(list) for m in WIDTH}, []
        for j, (sid, name) in enumerate(zip(members, names, strict=True)):
            check(sid in self._members[role], "ordered member outside consumer role")
            check_access(role, name)
            pos = self._positions[split][sid]
            for mod in WIDTH:
                i = self._donors[name][pos] if name == "wrong_" + mod else pos
                start = (i // SHARD) * SHARD
                path = f"{split}/{mod}/{slot(name, mod)}/{start}.npy"
                indices[mod][path].append((j, i - start))
            mask.append([name != "missing_image", name != "missing_text"])
        mats = {}
        for mod, groups in indices.items():
            mats[mod] = np.empty((len(members), WIDTH[mod]), dtype=np.float32)
            for rel, pairs in groups.items():
                dest, source = zip(*pairs)
                mats[mod][list(dest)] = self._read(rel)[list(source)]
        return (mats["image"], mats["text"], np.array(mask, dtype=bool),
                np.array([self._targets[sid] for sid in members], dtype=np.int64))

    def batch(self, role, members, conditions=None):
        import torch
        return tuple(torch.from_numpy(a) for a in self.gather(role, members, conditions))


def main():
    import random
    import torch
    from encoding import EncoderCache, load_models

    root = Path.cwd()
    check(os.getenv("SLURM_JOB_ID") and os.getenv("HF_HUB_OFFLINE") == "1" and
          os.getenv("TRANSFORMERS_OFFLINE") == "1" and torch.cuda.device_count() == 1,
          "offline single-GPU allocation required")
    os.environ["ROBUST_MM_PROJECT_ROOT"] = str(root / "benchmark" / "vendor")
    check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "CUBLAS determinism mismatch")
    random.seed(PANEL_SEED)
    np.random.seed(PANEL_SEED)
    torch.manual_seed(PANEL_SEED)
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    data = root / "data"
    store = root / "feature_store"
    store.mkdir(exist_ok=False)
    ev = Measurements(store, float(os.environ["D8_DEADLINE_EPOCH"]))
    ev.guard()
    check(root.name == f"seed{PANEL_SEED}", "wrong seed namespace")
    plan = InputPlan(data)
    parent = Path(os.environ["D8_SHARED"]) / "feature_store"
    check(hash_file(parent / "MANIFEST.json") == "e808d823e696007e247d87e99c937c1c5b1b4c821f409a0207703ff29382af3a", "shared manifest changed")
    check(hash_file(parent / "index.json") == "7aac6bfabd5b6e882439cf0721065e6cf7d735a2f0075d5bc9671b723e1873a5" and
          load_json(parent / "index.json") == plan.index(), "shared role/target/order/donor binding differs")
    previous = load_json(parent / "MANIFEST.json")
    check(previous["model_pins_sha256"] == hash_file(root / "model_pins.json") and
          previous["stage1_encoder_sha256"] == hash_file(root / "benchmark/encoding.py"), "shared encoder differs")
    pins = load_json(root / "model_pins.json")
    for rel, meta in pins["files"].items():
        check(hash_file(root / rel) == meta["sha256"], "BERT pinned byte mismatch")
    check(hash_file(root / "models/resnext.pth") == pins["image"]["observed_sha256"], "ResNeXt pinned byte mismatch")
    cache = EncoderCache(plan.rows, load_models(), ev)
    write_json(store / "index.json", plan.index())
    manifest = {"schema": "d8-s2-feature-store-v1", "job_id": os.environ["SLURM_JOB_ID"],
                "model_pins_sha256": hash_file(root / "model_pins.json"),
                "data_sha256": hash_file(data / "dataset.json"),
                "input_digests": {name: hash_file(data / name) for name in ("rows.jsonl","conditions.jsonl","train_order.json")},
                "reader_writer_sha256": hash_file(Path(__file__)), "stage1_encoder_sha256": hash_file(root/"benchmark/encoding.py"),
                "index_sha256": hash_file(store / "index.json"), "bank_counts": {}, "shards": {},
                "shard_size": SHARD, "encoder_batches": BLOCK, "stage1_feature_reuse": False}
    with (data / "images.bin").open("rb") as blob:
        for split, mod, variant in plan.banks():
            ids = plan.orders[split]
            bank = f"{split}/{mod}/{variant}"
            if split == "validation" or variant == "clean":
                check(previous["bank_counts"][bank] == len(ids), "shared bank size mismatch")
                (store / bank).parent.mkdir(parents=True, exist_ok=True)
                (store / bank).symlink_to(parent / bank, target_is_directory=True)
                manifest["bank_counts"][bank] = len(ids)
                for offset in range(0, len(ids), SHARD):
                    rel = f"{bank}/{offset}.npy"
                    manifest["shards"][rel] = previous["shards"][rel]
                continue
            check(split == "train" and variant in TRAIN_VARIANTS, "unregistered new feature bank")
            (store / bank).mkdir(parents=True)
            manifest["bank_counts"][bank] = len(ids)
            for offset in range(0, len(ids), SHARD):
                ev.guard()
                members = ids[offset:offset+SHARD]
                if variant == "clean":
                    reqs = [(sid, "clean", "clean", 0) for sid in members]
                else:
                    family, level = variant.rsplit("_", 1)
                    seeds = plan.seeds[split, variant][offset:offset+len(members)]
                    reqs = [(sid, family, level, int(seed)) for sid, seed in zip(members, seeds, strict=True)]
                features = np.empty((len(members), WIDTH[mod]), dtype=np.float32)
                for start in range(0, len(members), BLOCK[mod]):
                    block = reqs[start:start+BLOCK[mod]]
                    matrix = (encode_image(cache, plan.rows, blob, block, bank) if mod == "image"
                              else cache.block("text", block, bank))
                    features[start:start+len(block)] = matrix.numpy()
                rel = bank + "/" + str(offset) + ".npy"
                path = store / rel
                persist(path, lambda f: np.save(f, features, allow_pickle=False))
                rec = {"start": offset, "count": len(members), "modality": mod, "bytes": path.stat().st_size,
                       "sha256": hash_file(path), "requests_sha256": digest(reqs),
                       "ordered_member_target_sha256": digest([(s, plan.rows[s]["target"]) for s in members])}
                readback = verify_shard(path, rec)
                check(np.array_equal(readback, features), "saved FP32 feature matrix differs")
                manifest["shards"][rel] = rec
                ev.completed({"file": rel, **rec})
    check(cache.checked == {"image", "text"}, "missing fixed-block encoder replay")
    check(ev.shards == 378 and len(manifest["shards"]) == 810, "wrong new/shared shard counts")
    manifest.update(run_seed=PANEL_SEED, shared_parent=str(parent), shared_manifest_sha256=hash_file(parent / "MANIFEST.json"),
                    generated_training_banks=6, referenced_common_banks=19, generated_shards=378, referenced_common_shards=432)
    manifest["repeat_checks"] = ev.details
    verify_manifest(store, manifest, full=True, guard=ev.guard)
    write_json(store / "MANIFEST.json", manifest)
    write_json(store / "COMPLETE.json", {"manifest_sha256": hash_file(store/"MANIFEST.json"), "full_readback": True,
               "total_shards": len(manifest["shards"]), "elapsed_s": time.monotonic()-ev.started})
    write_json(store / "progress.json", {"status": "complete", "generated_shards": ev.shards, "referenced_shards": 432, "total_shards": 810,
               "elapsed_s": time.monotonic()-ev.started}, exclusive=False)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
