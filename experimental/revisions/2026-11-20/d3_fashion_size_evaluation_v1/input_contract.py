"""Freeze Fashion authority metadata; load the committed Packet049 tensor realizations only after freeze."""
import ast
import csv
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
AUTH = OUT / "authority/inputs"
INPUT = AUTH / "input_contract.json"
D2 = PROJECT / "results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification/d2_heldout_evaluation_v1"
D2_SHA = "a9bd391d57cd17a247546fb648892acab245d8ad71fd283e9583753c40f3fd74"
P049 = "results/stress_tests/packet049_validation_driver.py"
P061 = "results/final/packet061_production.py"
METRICS = "src/robust_mm/evaluation/task_metrics.py"
PARQUET = "data/processed/fashion/metadata.parquet"
CLEAN_SPLIT = "manifests/splits/fashion_split.csv"
INSTALL = "results/reproducibility/source_install_manifest.json"
SOURCES = (P049, P061, METRICS, "src/robust_mm/encoders/cache.py", "src/robust_mm/config/paths.py",
           *(f"src/robust_mm/data/{n}.py" for n in ("corruption_manifest", "image_corruptions", "text_corruptions", "conflict")))
VERIFIED_AUTH = {"packet049_test_phase_contract.json": "8fae25fede71260b2dcf383a0941dc5bdfefea5f3183bdfa43852c1354c13702",
                 "packet049_cache_adoption_summary.json": "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, digest):
    require(sha(path) == digest, "Unmatched SHA-256: " + str(path))
    return path


def read(path):
    return json.loads(path.read_bytes())


def compact(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def driver(source_pins):
    for rel, h in source_pins.items():
        checked(PROJECT / rel, h)
    sys.path.insert(0, str(PROJECT / "src"))
    spec = importlib.util.spec_from_file_location("d3_registered_packet049", PROJECT / P049)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def constant(path, name):
    return next(ast.literal_eval(node.value) for node in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets))


def ordered_targets(ids):
    import pyarrow.parquet as pq
    # Project target fields only. The table also contains modality content.
    rows = pq.read_table(PROJECT / PARQUET, columns=["sample_id", "split", "label_index"],
                         filters=[("split", "=", "test")]).to_pylist()
    indexed = {r["sample_id"]: r["label_index"] for r in rows}
    require(len(indexed) == len(rows) == 3555 and set(indexed) == set(ids) and
            all(r["split"] == "test" and type(r["label_index"]) is int and 0 <= r["label_index"] < 142 for r in rows),
            "Held-out target membership or values differ")
    return [indexed[k] for k in ids]


def condition_metadata(mod, name, ids, targets, d2row):
    source = checked(PROJECT / d2row["condition_manifest_path"], d2row["condition_manifest_sha256"])
    manifest = mod.load_condition_manifest(PROJECT, "fashion", name, split="test")
    require(source == mod.condition_manifest_path(PROJECT, "fashion", name, split="test") and
            tuple(ids) == mod.frozen_sample_ids(manifest) and manifest["global_corruption_seed"] == 42
            and manifest["corruption_fingerprint_sha256"] == d2row["corruption_fingerprint_sha256"], "Condition authority: " + name)
    plan = mod.resolve_condition(name)
    masks = [[r["availability"]["image"], r["availability"]["text"]] for r in manifest["rows"]]
    require(all(m == list(plan.availability) for m in masks) and manifest["condition"]["availability"] == d2row["availability"],
            "Per-sample mask mismatch: " + name)
    swap = "image" if plan.image_donor_swap else ("text" if plan.text_donor_swap else None)
    donor_ids = [r["source_sample_id_if_swapped"] for r in manifest["rows"]]
    donor_indices = mod.donor_indices(manifest, ids).tolist() if swap else []
    if swap:
        require(len(donor_indices) == len(ids) and all(ids[j] == donor_ids[i] and i != j and targets[i] != targets[j]
                for i, j in enumerate(donor_indices)) and compact(list(zip(ids, donor_ids))) == d2row["donor_mapping_sha256"],
                "Donor provenance mismatch: " + name)
    else:
        require(all(d is None for d in donor_ids) and d2row["donor_mapping_sha256"] is None, "Unexpected donors: " + name)
    return dict(condition=name, condition_manifest_path=d2row["condition_manifest_path"],
                condition_manifest_sha256=d2row["condition_manifest_sha256"], image_key=d2row["image_cache_key"],
                text_key=d2row["text_cache_key"], availability=list(plan.availability), ordered_masks_sha256=compact(masks),
                donor_modality=swap, donor_indices=donor_indices, donor_mapping_sha256=d2row["donor_mapping_sha256"],
                corruption_fingerprint_sha256=manifest["corruption_fingerprint_sha256"],
                severity=manifest["condition"]["severity"], severity_value=manifest["condition"]["severity_value"],
                component_condition_ids=manifest["condition"]["component_condition_ids"])


def cache_binding(entry, ids, expected):
    from robust_mm.encoders.cache import EmbeddingCacheKey
    key = entry.cache_key
    path = f"cache/embeddings/fashion/{key}/manifest.json"
    manifest = read(checked(AUTH / "source" / path, expected))
    identifier = EmbeddingCacheKey(**manifest["identity"])
    require(identifier.digest == manifest["cache_key"] == key and manifest["ordered_sample_ids"] == ids
            and identifier.dataset == "fashion" and identifier.split == "test" and identifier.dtype == "float32"
            and identifier.representation_kind.startswith(entry.modality + "_")
            and manifest["representation_dimension"] == entry.dimension
            and (entry.corruption_fingerprint is None or identifier.corruption_fingerprint == entry.corruption_fingerprint),
            "Adopted cache metadata differs: " + key)
    stop = 0
    for i, s in enumerate(manifest["shards"]):
        require(s["index"] == i and s["file_name"] == f"shard_{i:05d}.pt" and s["start"] == stop
                and s["sample_count"] == s["stop"] - stop > 0 and s["embedding_shape"] == [s["sample_count"], entry.dimension]
                and s["availability_mask_shape"] == [s["sample_count"]] and s["dtype"] == "float32"
                and s["size_bytes"] > 0 and len(s["sha256"]) == 64, "Adopted shard plan differs")
        stop = s["stop"]
    require(stop == entry.sample_count == len(ids), "Adopted cache coverage differs")
    return dict(entry=asdict(entry), manifest_path=path, manifest_sha256=expected,
                identity=manifest["identity"], shards=manifest["shards"])


def build():
    require(not (OUT / "contract.json").exists(), "Metadata contract already frozen")
    d2 = read(checked(D2 / "heldout_access_contract.json", D2_SHA))
    install = read(checked(PROJECT / INSTALL, "873f4c3d5dbb05a6874f1083e7984d25a64ec5aa3b57502ed0d64aae787d395a"))
    available = {e["path"]: e["sha256"] for e in install["files"]}
    sources = {p: available[p] for p in SOURCES}
    mod = driver(sources)
    for name, pin in VERIFIED_AUTH.items():
        src = checked(D2 / "authority" / name, pin)
        dst = AUTH / name
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(src.read_bytes())
        checked(dst, pin)
    test = read(AUTH / "packet049_test_phase_contract.json")
    adoption = read(AUTH / "packet049_cache_adoption_summary.json")
    names = list(mod.CONDITIONS)
    require(len(names) == 21 and names == list(constant(PROJECT / P061, "CONDITIONS")) == test["conditions"]
            and test["evaluation_corruption_seed"] == 42 and test["shared_corruption_realization_across_model_seeds"]
            and test["test_results_inspected_before_freeze"] is False and d2["packet049_driver"]["sha256"] == sources[P049],
            "Packet049/061 evaluation authorities differ")
    index = mod.build_cache_index(adoption, split="test")
    roster = {r["condition"]: r for r in d2["condition_cache_bindings"] if r["dataset"] == "fashion"}
    membership = next(r for r in test["test_memberships"] if r["dataset"] == "fashion")
    ids = list(mod.frozen_sample_ids(read(checked(PROJECT / membership["manifest_path"], membership["manifest_sha256"]))))
    targets = ordered_targets(ids)
    label = d2["fashion_label_authority"]
    label_map = read(checked(PROJECT / label["path"], label["sha256"]))
    primary = list(constant(PROJECT / METRICS, "FASHION_TEST_PRIMARY_LABELS"))
    require(label_map["mapping_sha256"] == label["label_order_sha256"] and len(label_map["labels"]) == 142
            and compact(ids) == membership["ordered_id_digest"] == mod.TEST_ID_DIGESTS["fashion"]
            and len(ids) == len(set(ids)) == 3555 and sorted(set(targets)) == primary and len(primary) == 120,
            "Fashion test class/membership authority differs")
    split_sha = label_map["source_split_manifest"]["sha256"]
    with checked(PROJECT / CLEAN_SPLIT, split_sha).open(encoding="utf-8", newline="") as f:
        split = [(r["sample_id"], label_map["label_to_index"][r["label"]]) for r in csv.DictReader(f) if r["split"] == "test"]
    require(split == list(zip(ids, targets)), "Processed targets or order differ from frozen split metadata")
    plans = {n: condition_metadata(mod, n, ids, targets, roster[n]) for n in names}
    caches = {}
    for n in names:
        p = mod.resolve_condition(n)
        for branch, which in (("image", p.image_condition), ("text", p.text_condition)):
            entry = index["fashion", branch, which]
            key = entry.cache_key
            require(plans[n][branch + "_key"] == key, "Condition-to-cache binding differs")
            if key not in caches:
                caches[key] = cache_binding(entry, ids, d2["cache_manifest_hashes"][key])
    require(len(caches) == 17, "Expected 17 distinct Fashion evaluation caches")
    contract = dict(dataset="fashion", split="test", model_seed=101, global_corruption_seed=42, sample_ids=ids, targets=targets,
                    output_dimension=142, primary_labels=primary, primary_metric="macro_f1_primary", label_order=label_map["labels"],
                    secondary_metrics=["accuracy", "macro_f1_fixed_142"], label_space_identity=label_map["mapping_sha256"],
                    label_map_sha256=label["sha256"], label_map_path=label["path"], split_manifest_path=CLEAN_SPLIT,
                    split_manifest_sha256=split_sha, ordered_ids_sha256=compact(ids), targets_sha256=compact(targets),
                    processed_metadata_path=PARQUET, processed_metadata_sha256="58db8a3b15eb75c28e6ce8fd2caa0ca456f0e9c6999f80abf0b141fdd8f519da",
                    conditions=names, plans=plans, caches=caches, sources_sha256=sources, authority_files_sha256=VERIFIED_AUTH,
                    d2_preaccess_contract_sha256=D2_SHA, source_install_manifest_sha256=sha(PROJECT / INSTALL))
    payload = (json.dumps(contract, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if INPUT.exists():
        require(INPUT.read_bytes() == payload, "Prior input contract differs")
    else:
        with INPUT.open("xb") as f:
            f.write(payload)
    print("Frozen 3555 targets, 120 test primary labels, 21 realizations and 17 cache manifests:", sha(INPUT))

FROZEN_INPUT = "3685996b8f3a58f735235624bd2aad3cd5e7974bddd08f2fee4fe24964ec5ddc"


def tensor_sha(tensor):
    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B")).hexdigest()


def check_runtime_metadata(project, output, c):
    for name, pin in c["authority_files_sha256"].items():
        checked(AUTH / name, pin)
    checked(project / c["split_manifest_path"], c["split_manifest_sha256"])
    checked(project / c["label_map_path"], c["label_map_sha256"])
    checked(project / c["processed_metadata_path"], c["processed_metadata_sha256"])
    require(ordered_targets(c["sample_ids"]) == c["targets"] and compact(c["targets"]) == c["targets_sha256"],
            "Runtime test targets differ")
    for plan in c["plans"].values():
        checked(project / plan["condition_manifest_path"], plan["condition_manifest_sha256"])
    for key, cb in c["caches"].items():
        manifest = read(checked(project / cb["manifest_path"], cb["manifest_sha256"]))
        checked(AUTH / "source" / cb["manifest_path"], cb["manifest_sha256"])
        require(manifest["identity"] == cb["identity"] and manifest["shards"] == cb["shards"]
                and manifest["cache_key"] == key and manifest["ordered_sample_ids"] == c["sample_ids"],
                "Runtime cache metadata differs: " + key)
        folder = (project / cb["manifest_path"]).parent / "shards"
        require({p.name for p in folder.iterdir()} == {s["file_name"] for s in cb["shards"]}
                and all((folder / s["file_name"]).stat().st_size == s["size_bytes"] for s in cb["shards"]),
                "Runtime cache shard names or sizes differ: " + key)


def prepare(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    require(project == PROJECT and output == OUT and OUT.name == "d3_fashion_size_evaluation_v1", "Unexpected evaluation path")
    freeze = (OUT / "contract.sha256").read_text(encoding="utf-8").strip()
    require(len(freeze) == 64, "Frozen evaluation contract marker missing or invalid")
    outer = read(checked(OUT / "contract.json", freeze))
    require(outer["input_contract_path"] == INPUT.relative_to(OUT).as_posix()
            and outer["input_contract_sha256"] == FROZEN_INPUT, "Wrong pre-access input contract")
    c = read(checked(INPUT, FROZEN_INPUT))
    mod = driver(c["sources_sha256"])
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "Tesla T4"
            and torch.get_default_dtype() == torch.float32 and not torch.is_autocast_enabled("cuda")
            and not torch.is_autocast_enabled("cpu"), "Evaluation requires the bound T4 FP32 runtime")
    check_runtime_metadata(project, output, c)
    observed, views = {}, {}
    for key, cb in c["caches"].items():
        root = (project / cb["manifest_path"]).parent / "shards"
        files = {s["file_name"]: sha(root / s["file_name"]) for s in cb["shards"]}
        require(files == {s["file_name"]: s["sha256"] for s in cb["shards"]}, "Actual evaluation shard bytes differ: " + key)
        values = mod.load_cache_tensor(project, mod.CacheEntry(**cb["entry"]), c["sample_ids"])
        require(tuple(values.sample_ids) == tuple(c["sample_ids"]) and values.availability_mask.dtype == torch.bool
                and bool(values.availability_mask.all()), "Loaded evaluation IDs or branch availability differ")
        views[key] = values.embeddings
        observed[key] = dict(manifest_sha256=cb["manifest_sha256"], shards=files, feature_sha256=tensor_sha(values.embeddings))

    ids = tuple(c["sample_ids"])
    targets = torch.tensor(c["targets"], dtype=torch.int64)
    bindings = {}

    def realize(name):
        p = c["plans"][name]
        plan = mod.resolve_condition(name)
        donor = torch.tensor(p["donor_indices"], dtype=torch.int64) if p["donor_modality"] else None
        result = mod.compose_condition_tensors(views[p["image_key"]], views[p["text_key"]], plan=plan, donor_indices=donor)
        require(compact(result.availability.tolist()) == p["ordered_masks_sha256"], "Realized availability differs: " + name)
        binding = dict(input_contract_sha256=FROZEN_INPUT, condition=name, condition_manifest_sha256=p["condition_manifest_sha256"],
                       image_key=p["image_key"], text_key=p["text_key"], image_manifest_sha256=c["caches"][p["image_key"]]["manifest_sha256"],
                       text_manifest_sha256=c["caches"][p["text_key"]]["manifest_sha256"], ordered_ids_sha256=c["ordered_ids_sha256"],
                       targets_sha256=c["targets_sha256"], ordered_masks_sha256=p["ordered_masks_sha256"],
                       donor_mapping_sha256=p["donor_mapping_sha256"], realized_image_sha256=tensor_sha(result.image),
                       realized_text_sha256=tensor_sha(result.text))
        return dict(sample_ids=ids, targets=targets, image=result.image, text=result.text, availability=result.availability,
                    donor_indices=p["donor_indices"], binding=binding)

    for name in c["conditions"]:
        bindings[name] = realize(name)["binding"]
    stable = dict(status="PASS", contract_sha256=freeze, input_contract_sha256=FROZEN_INPUT, implementation_sha256=sha(Path(__file__)),
                  ordered_ids_sha256=c["ordered_ids_sha256"], targets_sha256=c["targets_sha256"], observed_caches=observed,
                  condition_bindings=bindings)
    record = dict(stable, execution_binding_sha256=compact(stable))
    target = OUT / "input_preflight.json"
    if target.exists():
        require(read(target) == record, "Existing evaluation input receipt differs")
    else:
        pending = target.with_suffix(".pending")
        with pending.open("wb") as stream:
            import os
            stream.write((json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(target)

    def load_condition(name):
        result = realize(name)
        require(result["binding"] == bindings[name], "Condition resources changed since verified preflight")
        return result

    return dict(record=record, conditions=c["conditions"], primary_labels=c["primary_labels"], load_condition=load_condition)


if __name__ == "__main__":
    build()


