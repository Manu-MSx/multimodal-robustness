"""Frozen D1 Fashion test evaluation. Each command independently reopens its authorities."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import io
import json
import math
import os
import socket
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


PREFLIGHT = "8a88dafb6ba9c2f2782ecf97313c8b93c4193f3ee5eb43863f83da9f608a7da5"
DRIVER = "results/stress_tests/packet049_validation_driver.py"
DRIVER_SHA = "18df615a5c4ba1d00edfb770bf94a42be22ccf95c77c4e1355c8473a4fadfaa0"
D1 = "results/supervisor_revisions/2026-11-18/priority4/d1_validation_training"
FAMILIES = ("adaptive_fusion", "early_fusion", "image_unimodal", "text_unimodal")
SEEDS = (17, 23, 42)
METRICS = ("macro_f1_primary", "macro_f1_fixed_142", "accuracy")
DRIVE_PREFIX = "<PRIVATE_ARCHIVE_PREFIX>/"


def require(test, message):
    if not test:
        raise ValueError(message)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {path}")
    return data


def read_pt(path, expected, trusted_checkpoint=False):
    return torch.load(io.BytesIO(checked_bytes(path, expected)), map_location="cpu",
                      weights_only=not trusted_checkpoint)


def verified_json(root, record):
    return json.loads(checked_bytes(root / record["path"], record["sha256"]))


def write_bytes(path, value):
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def write_json(path, value):
    write_bytes(path, json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                                allow_nan=False).encode() + b"\n")


def freeze(path, value, create):
    if not path.exists() and create:
        write_json(path, value)
    require(json.loads(path.read_bytes()) == value, f"frozen authority differs: {path}")
    return sha(path)


@contextmanager
def writer(output):
    lock = output / "d1_evaluation.writer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"hostname": socket.gethostname(), "pid": os.getpid()}, stream)
    try:
        yield
    finally:
        lock.unlink()


def authority(preflight):
    manifest = json.loads(checked_bytes(preflight / "artifact_manifest.json", PREFLIGHT))
    docs = {}
    for item in manifest["entries"]:
        data = checked_bytes(preflight / item["path"], item["sha256"])
        require(len(data) == item["bytes"], "preflight length mismatch")
        if item["path"].endswith(".json"):
            docs[item["path"]] = json.loads(data)
    return docs["evaluation_roster.json"], docs["checkpoint_inventory.json"], docs["comparator_inventory.json"]


def cell_name(row):
    return f"{row['family']}__seed-{row['seed']}__{row['condition']}"


def software(project, ck):
    sources = {}
    for item in ck["sources"]:
        if "/reference_validation/" not in item["path"]:
            require(sha(project / item["path"]) == item["sha256"], f"source differs: {item['path']}")
            sources[item["path"]] = item["sha256"]
    require(sha(project / DRIVER) == DRIVER_SHA, "Packet 049 evaluator source differs")
    sources[DRIVER] = DRIVER_SHA
    sys.path[:0] = [str(project / D1), str(project / "src"), str(project)]
    d1 = importlib.import_module("d1_training_runtime")
    p49 = importlib.import_module("results.stress_tests.packet049_validation_driver")
    require(Path(d1.__file__).resolve() == project / D1 / "d1_training_runtime.py" and
            Path(p49.__file__).resolve() == project / DRIVER, "incorrect runtime module origin")
    runtime = d1._runtime_imports(project)
    environment = d1.runtime_probe(project)
    expected = ck["historical_production_runtime"]
    for field in ("gpu", "verified_package_versions", "float32_matmul_precision", "default_dtype",
                  "cuda_matmul_allow_tf32", "cudnn_allow_tf32", "cudnn_benchmark",
                  "cudnn_deterministic", "deterministic_algorithms"):
        require(environment[field] == expected[field], f"runtime mismatch: {field}")
    import sklearn
    import pandas
    environment.update(sklearn=sklearn.__version__, pandas=pandas.__version__)
    return d1, p49, runtime, environment, sources


def check_roster(roster, ck, cmp, conditions):
    require(tuple(roster["conditions"]) == tuple(conditions) and len(conditions) == 21, "condition catalog mismatch")
    expected = {(family, seed, condition) for family in FAMILIES for seed in SEEDS
                for condition in (conditions if family.endswith("fusion") else ["clean"])}
    rows = roster["roster"]
    require(len(rows) == 132 and {(r["family"], r["seed"], r["condition"]) for r in rows} == expected,
            "roster matrix mismatch")
    selected = {r["context_id"]: r for r in ck["selected"]}
    require(len(selected) == len(ck["selected"]) == 12 and
            len({r["checkpoint"]["sha256"] for r in selected.values()}) == 12, "checkpoint cardinality")
    for r in rows:
        s = selected[r["context_id"]]
        require((r["dataset"], r["split"], r["resource_binding"], r["family"], r["seed"], r["checkpoint_sha256"])
                == ("fashion", "test", r["condition"], s["family"], s["seed"], s["checkpoint"]["sha256"]),
                "roster checkpoint or input mismatch")
    require([r["condition"] for r in cmp["resource_bindings"]] == list(conditions), "resource enumeration")


def selected_models(project, ck, runtime, d1):
    recipes = verified_json(project, ck["selection_record"])["selected_recipes"]
    verified_json(project, ck["execution_contract"])
    roles = runtime["load_training_role_manifest"](project / ck["role_manifest"]["path"],
                                                  expected_sha256=ck["role_manifest"]["sha256"])
    fit_ids = {r.sample_id for r in roles.assignments if r.role == "temperature_fit"}
    registry = verified_json(project, ck["producer_registry"])
    bundle = {"roles": roles, "producer_payload": registry}
    producers = {s: {} for s in SEEDS}
    for entry in ck["adaptive_producers"]:
        r = entry["registry_record"]
        seed, modality = r["seed"], r["modality"]
        require(runtime["packet057"]._producer_entry(registry, "fashion", seed, modality) == r,
                "registered adaptive producer changed")
        temp = verified_json(project, r["temperature_artifact"])
        require(len(fit_ids) == len(temp["fit"]["sample_ids"]) == 3200 and
                set(temp["fit"]["sample_ids"]) == fit_ids and
                temp["fit"]["membership_sha256"] == r["temperature_artifact"]["membership_sha256"] and
                temp["result"]["temperature"] == entry["frozen_temperature"], "temperature or calibration membership")
        producers[seed][modality] = {"checkpoint_sha256": r["auxiliary_checkpoint"]["sha256"],
                                     "head_fingerprint": r["auxiliary_checkpoint"]["head_checkpoint_fingerprint"],
                                     "temperature_sha256": r["temperature_artifact"]["sha256"],
                                     "temperature": entry["frozen_temperature"],
                                     "membership_sha256": temp["fit"]["membership_sha256"]}
    require(all(set(p) == {"image", "text"} for p in producers.values()), "expected six producers")
    models = {}
    for r in ck["selected"]:
        family, seed = r["family"], r["seed"]
        recipe = recipes[family]
        require((r["lr"], r["cap"], r["selection_source_seed17"]) ==
                (recipe["learning_rate"], recipe["epoch_cap"], recipe["selected_seed17_context_id"]), "selected recipe differs")
        file = r["checkpoint"]
        require(file["drive_path"].startswith(DRIVE_PREFIX), "unknown checkpoint project")
        payload = read_pt(project / file["drive_path"].removeprefix(DRIVE_PREFIX), file["sha256"], True)
        identity = payload["context_identity"]
        context = identity["context"]
        require(identity["identity_sha256"] == r["embedded_context_identity_sha256"] and
                identity["execution_contract_sha256"] == ck["execution_contract"]["sha256"] and
                (context["context_id"], context["family"], context["seed"], context["model_implementation"]) ==
                (r["context_id"], family, seed, r["model"]) and
                payload["completed_epoch"] == payload["best_epoch"] == r["best_epoch"] and
                payload["best_validation_macro_f1"] == r["validation_macro_f1"] and
                not payload["held_out_test_accessed"], "selected checkpoint embedded identity differs")
        model = d1._build_model(project, r, bundle, runtime)
        state = payload["model_state"]
        for key, shape in r["weight_shapes"].items():
            require(list(state[key].shape) == shape, "selected checkpoint tensor shape")
        if family == "adaptive_fusion":
            for key, value in model.state_dict().items():
                if key.startswith(("image_pathway.", "text_pathway.")):
                    require(torch.equal(value, state[key]), f"adaptive producer tensor changed: {key}")
        model.load_state_dict(state, strict=True)
        models[r["context_id"]] = model.eval()
    return models, producers


def population(project, ck, cmp):
    label = verified_json(project, ck["label_map"])
    labels = label["labels"]
    mapping = label["label_to_index"]
    require(len(labels) == len(set(labels)) == 142 and mapping == {v: i for i, v in enumerate(labels)}
            and label["mapping_sha256"] == cmp["label_map_identity"], "label order mismatch")
    rows = csv.DictReader(io.StringIO(checked_bytes(project / ck["split_manifest"]["path"],
                                                   ck["split_manifest"]["sha256"]).decode("utf-8-sig")))
    test = [r for r in rows if r["split"] == "test"]
    ids = [r["sample_id"] for r in test]
    targets = [mapping[r["label"]] for r in test]
    require(len(ids) == len(set(ids)) == 3555 and digest(ids) == cmp["test_membership"]["ordered_id_digest"]
            and digest(targets) == cmp["test_ordered_target_indices_sha256_canonical_json"], "ordered split membership or target mismatch")
    import pyarrow.parquet as pq
    metadata = pq.read_table(project / "data/processed/fashion/metadata.parquet",
                             columns=["sample_id", "label_index"], filters=[("split", "=", "test")])
    actual = dict(zip(metadata["sample_id"].to_pylist(), metadata["label_index"].to_pylist(), strict=True))
    require(metadata.num_rows == len(ids) and actual == dict(zip(ids, targets)), "processed metadata target mismatch")
    from robust_mm.evaluation.task_metrics import FASHION_TEST_PRIMARY_LABELS
    primary = list(FASHION_TEST_PRIMARY_LABELS)
    require(len(primary) == 120 and set(primary) == set(targets), "represented test labels differ")
    return ids, torch.tensor(targets, dtype=torch.int64), labels, primary


def condition_inputs(project, cmp, ids, ck, p49):
    result = {}
    for r in cmp["resource_bindings"]:
        condition = r["condition"]
        manifest = json.loads(checked_bytes(project / r["condition_manifest_path"], r["condition_manifest_sha256"]))
        plan = p49.resolve_condition(condition)
        require(list(p49.frozen_sample_ids(manifest)) == ids and manifest["dataset"] == "fashion" and
                manifest["base_split"] == "test" and manifest["split_identity_sha256"] == ck["split_manifest"]["sha256"]
                and manifest["condition"]["condition_id"] == condition and
                manifest["corruption_fingerprint_sha256"] == r["corruption_fingerprint_sha256"] and
                all(item["availability"] == r["availability"] for item in manifest["rows"]) and
                tuple(r["availability"][m] for m in ("image", "text")) == plan.availability, "condition row binding: " + condition)
        donors = None
        if plan.image_donor_swap or plan.text_donor_swap:
            donors = p49.donor_indices(manifest, ids)
            pairs = [[target, ids[i]] for target, i in zip(ids, donors.tolist(), strict=True)]
            require(digest(pairs) == r["donor_mapping_sha256"] and all(a != b for a, b in pairs), "donor map differs")
        else:
            require(r["donor_mapping_sha256"] is None, "unexpected donor source")
        result[condition] = (r, plan, donors)
    return result


def load_caches(project, cmp, ids, inputs):
    from robust_mm.encoders.cache import EmbeddingCacheKey
    registered = {item["key"]: item for item in cmp["verified_drive_cache_manifests"]}
    required = {r[f"{mod}_cache_key"] for r, _, _ in inputs.values() for mod in ("image", "text")}
    require(len(required) == 17 and set(registered) == required, "cache inventory differs")
    tensors = {}
    for key, item in registered.items():
        folder = project / "cache/embeddings/fashion" / key
        manifest = json.loads(checked_bytes(folder / "manifest.json", item["sha256"]))
        identity = manifest["identity"]
        require(identity == item["identity"] and identity["dataset"] == "fashion" and identity["split"] == "test"
                and manifest["cache_key"] == EmbeddingCacheKey(**identity).digest == key and
                manifest["ordered_sample_ids"] == ids and manifest["shards"] == item["expected_shards"], "cache manifest identity: " + key)
        shards = folder / "shards"
        require({p.name for p in shards.glob("*.pt")} == {s["file_name"] for s in manifest["shards"]}, "shard inventory: " + key)
        parts = []
        start = 0
        for s in manifest["shards"]:
            path = shards / s["file_name"]
            require(path.stat().st_size == s["size_bytes"], "shard bytes: " + str(path))
            data = read_pt(path, s["sha256"])
            stop = s["stop"]
            vector, available = data["embeddings"], data["availability_mask"]
            require(start == s["start"] and list(data["sample_ids"]) == ids[start:stop] and
                    data["schema_name"] == "robust_mm.embedding_cache_shard" and data["schema_version"] == 1 and
                    data["cache_key"] == key and list(vector.shape) == s["embedding_shape"] and
                    vector.dtype == torch.float32 and torch.isfinite(vector).all().item() and available.dtype == torch.bool and
                    list(available.shape) == [stop-start] and available.all().item(), "shard content: " + str(path))
            parts.append(vector)
            start = stop
        require(start == len(ids), "shard coverage: " + key)
        tensors[key] = torch.cat(parts)
    for r, _, _ in inputs.values():
        for mod, width in (("image", 2048), ("text", 768)):
            key = r[mod + "_cache_key"]
            require(r[mod + "_cache_manifest_sha256"] == registered[key]["sha256"] and
                    registered[key]["identity"]["representation_kind"].startswith(mod + "_") and
                    tensors[key].shape == (len(ids), width), "condition cache binding: " + r["condition"])
    return tensors


def report_metrics(logits, targets, primary):
    from sklearn.metrics import accuracy_score, f1_score
    predictions = logits.argmax(1).numpy()
    actual = targets.numpy()
    return {
        "macro_f1_primary": float(f1_score(actual, predictions, labels=primary, average="macro", zero_division=0)),
        "macro_f1_fixed_142": float(f1_score(actual, predictions, labels=list(range(142)), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(actual, predictions)),
    }


def replay_metrics(logits, targets, primary):
    prediction = np.argmax(logits.numpy(), axis=1)
    table = np.bincount(142 * targets.numpy() + prediction, minlength=142 * 142).reshape(142, 142)
    denominator = table.sum(axis=0) + table.sum(axis=1)
    f1 = np.divide(2 * table.diagonal(), denominator, where=denominator != 0, out=np.zeros(142))
    return dict(macro_f1_primary=float(f1[primary].mean()), macro_f1_fixed_142=float(f1.mean()),
                accuracy=float(table.trace() / table.sum()))


def verify_payload(payload, binding, ids, targets, availability, primary):
    require(payload["binding"] == binding and payload["sample_ids"] == ids, "payload source binding or sample order")
    require(payload["targets"].dtype == torch.int64 and torch.equal(payload["targets"], targets),
            "payload target indices differ")
    require(payload["availability"].dtype == torch.bool and torch.equal(payload["availability"], availability),
            "payload availability differs")
    logits = payload["logits"]
    require(logits.dtype == torch.float32 and logits.shape == (len(ids), 142)
            and torch.isfinite(logits).all().item(), "payload logits shape, dtype or finiteness")
    metrics = replay_metrics(logits, targets, primary)
    require(set(payload["metrics"]) == set(METRICS) and all(
        math.isclose(metrics[k], payload["metrics"][k], rel_tol=0, abs_tol=1e-12) for k in METRICS),
        "independent confusion-matrix metric replay differs")
    return metrics


def verify_sources_in_use(project, sources):
    install = json.loads((project / "results/reproducibility/source_install_manifest.json").read_bytes())
    pins = {r["path"]: r["sha256"] for r in install["files"]}
    pins.update(sources)
    active = {}
    for name, mod in list(sys.modules.items()):
        filename = getattr(mod, "__file__", None)
        if not filename or not (name == "robust_mm" or name.startswith("robust_mm.")):
            continue
        path = Path(filename).resolve()
        relative = "src/" + "/".join(name.split("."))
        relative += "/__init__.py" if path.name == "__init__.py" else ".py"
        require(relative in pins and sha(path) == pins[relative], f"imported source authority differs: {name}")
        active[relative] = pins[relative]
    return active


class Evaluation:
    def __init__(self, project, output, authority_dir, command):
        self.output = output
        roster, ck, cmp = authority(authority_dir)
        self.rows = roster["roster"]
        self.d1, self.p49, runtime, environment, sources = software(project, ck)
        check_roster(roster, ck, cmp, self.p49.CONDITIONS)
        create = command == "preflight"
        head = {"schema": 1, "preflight_manifest_sha256": PREFLIGHT, "evaluator_sha256": sha(Path(__file__)),
                "environment": environment, "sources": sources, "batch_size": 256, "device": "cuda:0",
                "roster_sha256": digest(self.rows), "cell_count": len(self.rows),
                "ordered_cell_ids": [cell_name(r) for r in self.rows],
                "expected_cache_shards": {e["key"]: [s["sha256"] for s in e["expected_shards"]]
                                          for e in cmp["verified_drive_cache_manifests"]},
                "selected_checkpoints": {r["context_id"]: r["checkpoint"]["sha256"] for r in ck["selected"]},
                "represented_primary_label_count": 120, "output_width": 142}
        self.freeze_hash = freeze(output / "evaluation_freeze.json", head, create)
        self.models, self.producers = selected_models(project, ck, runtime, self.d1)
        self.ids, self.targets, labels, self.primary = population(project, ck, cmp)
        self.conditions = condition_inputs(project, cmp, self.ids, ck, self.p49)
        self.caches = load_caches(project, cmp, self.ids, self.conditions)
        self.selected = {r["context_id"]: r for r in ck["selected"]}
        self.label_identity = cmp["label_map_identity"]
        self.ordered_targets = digest(self.targets.tolist())
        live = {"schema": 1, "status": "PASS", "freeze_sha256": self.freeze_hash, "actual_ids_sha256": digest(self.ids),
                "actual_target_indices_sha256": self.ordered_targets, "label_order": labels,
                "label_order_identity": self.label_identity, "primary_label_indices": self.primary,
                "resource_bindings": cmp["resource_bindings"], "unique_cache_count": len(self.caches),
                "verified_shard_count": sum(len(v) for v in head["expected_cache_shards"].values()),
                "checkpoint_count": len(self.models), "producers": {str(k):v for k,v in self.producers.items()},
                "loaded_source_sha256": verify_sources_in_use(project, sources)}
        self.resource_hash = freeze(output / "resource_audit.json", live, create)
        self.by_name = {cell_name(r): r for r in self.rows}
        self.index_path = output / "cell_index.json"
        self.raw = output / "raw_logits"
        self.raw.mkdir(exist_ok=True)

    def binding(self, row):
        selected = self.selected[row["context_id"]]
        resource = self.conditions[row["condition"]][0]
        return {"schema": "d1_fashion_test_logits_v1", "family": row["family"], "seed": row["seed"],
                "condition": row["condition"], "dataset": "fashion", "split": "test",
                "context_id": row["context_id"], "logical_id": cell_name(row),
                "checkpoint_sha256": row["checkpoint_sha256"], "best_epoch": selected["best_epoch"],
                "embedded_context_identity_sha256": selected["embedded_context_identity_sha256"],
                "evaluator_freeze_sha256": self.freeze_hash, "resource_audit_sha256": self.resource_hash,
                "target_indices_sha256": self.ordered_targets, "label_order_identity": self.label_identity,
                "condition_inputs": resource, "producers": self.producers[row["seed"]] if row["family"] == "adaptive_fusion" else {}}

    def mask(self, row):
        plan = self.conditions[row["condition"]][1]
        return torch.tensor(plan.availability, dtype=torch.bool).expand(len(self.ids), 2)

    def audit_entry(self, entry):
        row = self.by_name[entry["logical_id"]]
        name = cell_name(row)
        path = self.raw / (name + ".pt")
        expected = {"logical_id": name, "path": "raw_logits/" + path.name, "bytes": path.stat().st_size,
                    "sha256": entry["sha256"], "binding_sha256": digest(self.binding(row))}
        require(entry == expected, f"index binding differs: {name}")
        payload = read_pt(path, entry["sha256"])
        values = verify_payload(payload, self.binding(row), self.ids, self.targets, self.mask(row), self.primary)
        return {k:row[k] for k in ("family", "seed", "condition")} | values

    def reconcile(self):
        index = json.loads(self.index_path.read_bytes()) if self.index_path.exists() else self.index_doc([])
        require(index == self.index_doc(index["entries"]), "index freeze mismatch")
        entries = index["entries"]
        require([e["logical_id"] for e in entries] == list(self.by_name)[:len(entries)], "index out of frozen order")
        journal = self.output / "pending_cell.json"
        if journal.exists():
            entry = json.loads(journal.read_bytes())
            if entries and entries[-1] == entry:
                self.audit_entry(entry)
            else:
                require(len(entries) < len(self.rows) and entry["logical_id"] == cell_name(self.rows[len(entries)]),
                        "pending cell not next in roster")
                path = self.raw / (entry["logical_id"] + ".pt")
                temp = self.raw / ".new.pt.tmp"
                if not path.exists():
                    require(temp.exists() and sha(temp) == entry["sha256"], "incomplete transactional cell")
                    os.replace(temp, path)
                self.audit_entry(entry)
                entries.append(entry)
                write_json(self.index_path, self.index_doc(entries))
            journal.unlink()
        require({p.name for p in self.raw.glob("*.pt")} == {e["logical_id"] + ".pt" for e in entries},
                "unindexed, missing or unexpected prediction file")
        results = [self.audit_entry(e) for e in entries]
        return entries, results

    def index_doc(self, entries):
        return {"schema": 1, "freeze_sha256": self.freeze_hash, "resource_audit_sha256": self.resource_hash,
                "entries": entries}

    def publish(self, row, entries):
        r, plan, donors = self.conditions[row["condition"]]
        tensors = self.p49.compose_condition_tensors(self.caches[r["image_cache_key"]], self.caches[r["text_cache_key"]],
                                                      plan=plan, donor_indices=donors)
        require(torch.equal(tensors.availability, self.mask(row)), "composed condition availability differs")
        model = self.models[row["context_id"]].to("cuda:0").eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(self.ids), 256):
                ix = slice(start, start + 256)
                logits = self.d1._forward_logits(model, row["family"], tensors.image[ix].cuda(),
                                                 tensors.text[ix].cuda(), tensors.availability[ix].cuda())
                require(logits.dtype == torch.float32, "inference precision differs")
                parts.append(logits.cpu())
        logits = torch.cat(parts)
        payload = {"binding": self.binding(row), "sample_ids": self.ids, "targets": self.targets,
                   "availability": tensors.availability, "logits": logits, "metrics": report_metrics(logits, self.targets, self.primary)}
        verify_payload(payload, payload["binding"], self.ids, self.targets, self.mask(row), self.primary)
        name = cell_name(row)
        path = self.raw / (name + ".pt")
        temp = self.raw / ".new.pt.tmp"
        require(not path.exists(), f"existing cell cannot be replaced: {name}")
        with temp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        entry = {"logical_id": name, "path": "raw_logits/" + path.name, "bytes": temp.stat().st_size,
                 "sha256": sha(temp), "binding_sha256": digest(self.binding(row))}
        journal = self.output / "pending_cell.json"
        write_json(journal, entry)
        os.replace(temp, path)
        self.audit_entry(entry)
        entries.append(entry)
        write_json(self.index_path, self.index_doc(entries))
        journal.unlink()
        print(f"verified {len(entries)}/132 {name}", flush=True)

    def first_receipt(self, entry, metric):
        return {"status": "PASS", "freeze_sha256": self.freeze_hash, "resource_audit_sha256": self.resource_hash,
                "bounded_cells": 1, "cell": entry, "replayed_metrics": metric, "ordered_ids": len(self.ids),
                "raw_dtype": "float32", "raw_shape": [len(self.ids), 142]}

    def execute(self, command, limit):
        entries, metrics = self.reconcile()
        first = self.output / "first_cell_verification.json"
        if command == "verify-first":
            require(len(entries) >= 1 and (len(entries) == 1 or first.exists()), "first check requires one bounded cell")
            freeze(first, self.first_receipt(entries[0], metrics[0]), True)
        elif command == "run":
            if limit == 1:
                require(len(entries) <= 1, "bounded stage already exceeded")
                if not entries:
                    self.publish(self.rows[0], entries)
            else:
                require(bool(entries), "run --limit 1 and verify-first before the matrix")
                freeze(first, self.first_receipt(entries[0], metrics[0]), False)
                for row in self.rows[len(entries):]:
                    self.publish(row, entries)
        elif command == "audit":
            require(len(entries) == len(metrics) == 132, "audit requires full roster")
            freeze(first, self.first_receipt(entries[0], metrics[0]), False)
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=["family", "seed", "condition", *METRICS], lineterminator="\n")
            writer.writeheader()
            writer.writerows(metrics)
            csv_path = self.output / "cell_metrics.csv"
            write_bytes(csv_path, stream.getvalue().encode())
            write_json(self.output / "inference_audit.json",
                       {"status": "PASS", "verified_cell_count": 132, "verified_unique_checkpoint_count": 12,
                        "verified_rows_per_cell": len(self.ids), "independent_metric_replay": "multiclass confusion matrix",
                        "compared_metrics": list(METRICS), "tolerance": 1e-12, "index_sha256": sha(self.index_path),
                        "cell_metrics_sha256": sha(csv_path), "freeze_sha256": self.freeze_hash,
                        "resource_audit_sha256": self.resource_hash, "first_cell_verification_sha256": sha(first)})
        return {"status": "PASS", "command": command, "verified_cells": len(entries), "freeze_sha256": self.freeze_hash,
                "resource_audit_sha256": self.resource_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "run", "verify-first", "audit"])
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--preflight-dir", type=Path)
    parser.add_argument("--limit", type=int, choices=[1])
    args = parser.parse_args()
    require(args.limit is None or args.command == "run", "limit is only valid for run")
    output = args.output_root.resolve()
    output.mkdir(exist_ok=True, parents=True)
    authorities = args.preflight_dir or output / "authority/preflight"
    with writer(output):
        engine = Evaluation(args.project_root.resolve(), output, authorities, args.command)
        print(json.dumps(engine.execute(args.command, args.limit), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
