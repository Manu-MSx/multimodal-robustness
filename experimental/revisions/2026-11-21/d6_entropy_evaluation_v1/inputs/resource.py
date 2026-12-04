"""Read one frozen clean paired-feature split. Production test access requires a fresh freeze check."""
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DATASETS = ("fashion", "mmimdb", "n24news")
WIDTH = {"image": 2048, "text": 768}


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ordered(value):
    return sha(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def tensor_hash(value):
    return sha(memoryview(value.contiguous().numpy()).cast("B"))


def verified(path, entry):
    raw = path.read_bytes()
    check(len(raw) == entry["bytes"] and sha(raw) == entry["sha256"], f"Source bytes differ: {path}")
    return raw


def labels_from_source(dataset, ref, project):
    label_map = json.loads(verified(project / ref["label_map"]["path"], ref["label_map"]))
    if dataset == "mmimdb":
        projection = label_map["historical_gmu_modeling_projection"]
        raw_names = label_map["raw_label_space"]["labels"]
        indices = projection["raw_indices"]
        names = [raw_names[i] for i in indices]
        check(indices == ref["raw_projection_indices"] and len(indices) == len(set(indices)) and
              names == projection["labels"] and
              projection["model_label_to_index"] == {v: i for i, v in enumerate(names)}, "MM-IMDb projection")
    else:
        key, reverse = ("labels", "label_to_index") if dataset == "fashion" else ("categories_by_id", "category_to_id")
        names = label_map[key]
        check(ref["raw_projection_indices"] is None and
              label_map[reverse] == {v: i for i, v in enumerate(names)}, "Class index ordering")
    check(names == ref["ordered_labels"] and len(set(names)) == len(names) == ref["output_width"], "Label order")
    return names


def parse_rows(raw, dataset, spec, width):
    obj = json.loads(gzip.decompress(raw))
    check(set(obj) == {"ids", "targets"}, "Split rows schema")
    ids, targets = obj["ids"], obj["targets"]
    n = spec["count"]
    check(len(ids) == len(set(ids)) == n and all(isinstance(i, str) and i for i in ids) and
          ordered(ids) == spec["ids_sha256"], "Ordered IDs")
    check(len(targets) == n and ordered(targets) == spec["targets_sha256"], "Ordered targets")
    if dataset == "mmimdb":
        check(all(len(row) == width and all(type(x) is int and x in (0, 1) for x in row) for row in targets),
              "Binary targets in modeled label space")
        tensor = torch.tensor(targets, dtype=torch.float32)
        supported = torch.where(tensor.sum(dim=0) > 0)[0].tolist()
    else:
        check(all(type(v) is int and 0 <= v < width for v in targets), "Class targets")
        tensor = torch.tensor(targets, dtype=torch.int64)
        supported = sorted(set(targets))
    check(supported == spec["primary_indices"], "Observed and frozen label support")
    return ids, tensor


def read_stream(cache_root, dataset, split, modality, spec, ids):
    """Verify exact files in memory before deserializing and check each ID slice in both streams."""
    key = spec["key"]
    folder = cache_root / "cache" / "embeddings" / dataset / key
    meta = json.loads(verified(folder / "manifest.json", spec["manifest"]))
    identity = meta["identity"]
    computed_key = sha(json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
    check(meta["schema_name"] == "robust_mm.embedding_cache_manifest" and meta["schema_version"] == 1 and
          key == meta["cache_key"] == computed_key and identity == spec["identity"] and
          identity["dataset"] == dataset and identity["split"] == split and
          identity["representation_kind"].startswith(modality + "_") and identity["dtype"] == "float32",
          "Cache identity or role")
    width = WIDTH[modality]
    check(meta["ordered_sample_ids"] == ids and meta["representation_dimension"] == width and
          meta["storage"]["shards_directory"] == "shards", "Manifest rows, dimension, or shard directory")
    n = len(ids)
    features = torch.empty((n, width), dtype=torch.float32, device="cpu")
    mask = torch.empty(n, dtype=torch.bool, device="cpu")
    stop = 0
    for index, (row, source) in enumerate(zip(meta["shards"], spec["shards"], strict=True)):
        start, end = row["start"], row["stop"]
        count = end - start
        name = row["file_name"]
        check(name == source["name"] == f"shard_{index:05}.pt" and row["index"] == index and
              start == stop and start < end <= n and row["sample_count"] == count and row["dtype"] == "float32" and
              row["embedding_shape"] == [count, width] and row["availability_mask_shape"] == [count] and
              row["size_bytes"] == source["bytes"] and row["sha256"] == source["sha256"], "Shard manifest layout")
        payload = torch.load(io.BytesIO(verified(folder / "shards" / name, source)), weights_only=True, map_location="cpu")
        check(payload["schema_name"] == "robust_mm.embedding_cache_shard" and payload["schema_version"] == 1 and
              payload["cache_key"] == key and list(payload["sample_ids"]) == ids[start:end], "Shard identity or ID order")
        x, m = payload["embeddings"], payload["availability_mask"]
        check(x.dtype == torch.float32 and x.shape == (count, width) and torch.isfinite(x).all().item(), "Feature values")
        check(m.dtype == torch.bool and m.shape == (count,) and m.all().item(), "Clean stream mask")
        features[start:end].copy_(x)
        mask[start:end].copy_(m)
        stop = end
    check(stop == n, "Shard coverage")
    audit = dict(cache_key=key, manifest_sha256=spec["manifest"]["sha256"], feature_sha256=tensor_hash(features),
                 mask_sha256=tensor_hash(mask), shape=[n, width], dtype="float32", available_count=int(mask.sum()),
                 verified_shards=len(spec["shards"]), verified_bytes=sum(s["bytes"] for s in spec["shards"]))
    return features, mask, audit


def load_split(dataset, split, project_root, *, verify_validation_freeze=None):
    """The controller supplies its full freeze revalidation callback. Its return binds the access audit."""
    check(dataset in DATASETS and split in ("validation", "test"), "Unsupported dataset or split")
    project = Path(project_root)
    registry = json.loads((HERE / "split_registry.json").read_bytes())
    data = _assemble(dataset, split, project, project, registry, verify_validation_freeze)
    if split == "validation":
        observed = json.loads((HERE / "validation_input_audit.json").read_bytes())[dataset]
        check(observed == data["audit"], "Actual validation feature, target or mask audit differs from frozen bytes")
    return data


def _assemble(dataset, split, project, cache_root, registry, verify_validation_freeze=None):
    freeze = None
    if split == "test":
        check(callable(verify_validation_freeze), "Verified validation freeze required before test access")
        freeze = verify_validation_freeze()
        check(isinstance(freeze, str) and bool(re.fullmatch("[0-9a-f]{64}", freeze)), "Invalid freeze digest")
    check(registry["schema"] == "d6-entropy-clean-inputs-v1", "Registry schema")
    ref = registry["datasets"][dataset]
    names = labels_from_source(dataset, ref, project)
    spec = ref[split]
    row_ref = spec["rows"]
    path = HERE / row_ref["path"] if split == "validation" else project / row_ref["path"]
    ids, targets = parse_rows(verified(path, row_ref), dataset, spec, ref["output_width"])
    matrices, masks, audits = {}, [], {}
    for modality in WIDTH:
        matrices[modality], mask, audits[modality] = read_stream(
            cache_root, dataset, split, modality, spec["streams"][modality], ids)
        masks.append(mask)
    mask = torch.stack(masks, dim=1)
    check(mask.any(dim=1).all().item(), "All-missing paired row")
    audit = dict(dataset=dataset, split=split, validation_freeze_sha256=freeze, rows=len(ids),
                 rows_file_sha256=row_ref["sha256"], ordered_ids_sha256=spec["ids_sha256"],
                 ordered_targets_sha256=spec["targets_sha256"], targets_sha256=tensor_hash(targets),
                 mask_sha256=tensor_hash(mask), label_map_sha256=ref["label_map"]["sha256"],
                 label_identity=ref["label_identity"], streams=audits)
    return dict(ids=ids, targets=targets, mask=mask, primary_indices=spec["primary_indices"], ordered_labels=names,
                ordered_targets_sha256=spec["targets_sha256"], ordered_ids_sha256=spec["ids_sha256"],
                label_identity=ref["label_identity"],
                cache_keys={k: v["cache_key"] for k, v in audits.items()}, audit=audit, **matrices)
