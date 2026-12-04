"""Bind the nested Fashion fitting role to the accepted small-arm resources."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
SMALL = OUT.with_name("d3_fashion_small_horizon_diagnostic_v1")
PAIR = OUT.with_name("d3_fashion_small_lr_qualification_v1")
CONTRACT = "b6cc109ba698c9e041dc9e6539611691ab7ad2655aa4ef41a15dcf1760f08620"
SMALL_MANIFEST = "b876ce71e3e1502fc45daa70f97fa43719da43c8ff616565ac07f9cd37ddd175"
DECISION = "e5052520eb4e3c35f5f47cc896728866a6d8197183325f8e41f0e646cb8d6280"
BOUNDARY = "run/horizon40/epochs/000/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, pin):
    require(file_sha(path) == pin, "Input bytes differ: " + str(path))
    return path


def read(path):
    return json.loads(path.read_bytes())


def load_small(contract):
    manifest = read(checked(SMALL / "artifact_manifest.json", SMALL_MANIFEST))
    pins = {e["path"]: e["sha256"] for e in manifest["entries"]}
    require(contract["accepted_small_manifest_sha256"] == SMALL_MANIFEST and pins == contract["accepted_small_sha256"],
            "Accepted cosine-40 inventory differs")
    for rel in ("resources.py", "preflight.json", "contract.json", "run/horizon40/membership.json",
                BOUNDARY + "row.json", BOUNDARY + "validation.pt"):
        checked(SMALL / rel, pins[rel])
    spec = importlib.util.spec_from_file_location("accepted_horizon_resources", SMALL / "resources.py")
    small = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(small)
    return small, pins


def large_members(gate, rows, outer_train, validation, small_ids, calibration_ids, producer_ids, pin):
    chosen = tuple(r["sample_id"] for r in rows if r["role"] in {"fusion_small", "fusion_increment"})
    require(chosen == tuple(sorted(set(chosen))) and len(chosen) == pin["members"] and
            gate.digest(chosen) == pin["compact_json_ids_sha256"] and gate.order_digest(chosen) == pin["ordered_ids_sha256"],
            "Large candidate order, count or membership differs")
    small = tuple(r["sample_id"] for r in rows if r["role"] == "fusion_small")
    calibration = tuple(r["sample_id"] for r in rows if r["role"] == "calibration")
    producers = tuple(r["sample_id"] for r in rows if r["role"] == "producer")
    require(small == tuple(small_ids) and calibration == tuple(calibration_ids) and producers == tuple(producer_ids)
            and set(small) < set(chosen), "Nested fitting or protected roles differ")
    require(set(chosen) <= set(outer_train) and not set(chosen).intersection(set(validation) | set(calibration) | set(producers))
            and len({r["sample_id"] for r in rows}) == len(rows) == len(outer_train)
            and set(r["sample_id"] for r in rows) == set(outer_train), "Large role exceeds outer-train partition")
    return chosen


def subset_record(gate, ids, image, text, targets):
    return dict(used_rows=len(ids), used_order_sha256=gate.order_digest(ids),
                used_ordered_labels_sha256=gate.digest(targets.tolist()),
                feature_sha256=dict(image=gate.tensor_hash(image), text=gate.tensor_hash(text)))


def shared_record(gate, torch, large, small, expected):
    positions = {s: i for i, s in enumerate(large[0])}
    require(len(positions) == len(large[0]) and set(small[0]) <= positions.keys(), "Shared ID mapping differs")
    index = torch.tensor([positions[s] for s in small[0]], dtype=torch.int64)
    projected = tuple(t.index_select(0, index) for t in large[1:])
    require(all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(projected, small[1:], strict=True)),
            "Shared input features or labels differ")
    actual = subset_record(gate, small[0], *projected)
    require(actual == expected, "Shared bytes differ from accepted small arm")
    return actual


def load_large(old, gate, contract, producer, ns, stage, data, prior):
    torch = ns["torch"]
    labels = gate.split_targets(ns, PROJECT, "train")
    pin = stage["large_membership"]
    role_file = checked(PAIR / "authority/fashion_roles.csv", pin["candidate_roles_sha256"])
    with role_file.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    evidence_path = old.PREVIOUS / "authority/role_evidence.json"
    evidence = gate.read(evidence_path)["datasets"]["fashion"]["ordered_id_sets"]["fusion_large"]
    require(evidence == dict(count=pin["members"], sha256=pin["compact_json_ids_sha256"]), "Candidate role evidence differs")
    producer_ids = gate.fit_members(old.PREVIOUS, PROJECT, labels)
    ids = large_members(gate, rows, labels, data["validation"][0], data["train"][0], data["calibration"][0], producer_ids, pin)
    index_by_id = {s: i for i, s in enumerate(labels)}
    indices = torch.tensor([index_by_id[s] for s in ids], dtype=torch.int64)
    views = []
    for branch, width in (("image", 2048), ("text", 768)):
        cache = producer._open_bound_cache(PROJECT, "fashion", branch, "train", tuple(labels), ns)
        full = cache.embeddings
        require(tuple(cache.sample_ids) == tuple(labels) and full.shape == (len(labels), width)
                and full.dtype == torch.float32 and full.device.type == "cpu" and bool(cache.availability_mask.all())
                and gate.tensor_hash(full) == contract["caches"]["train"][branch]["cache_order_feature_sha256"],
                "Large-arm source cache differs: " + branch)
        views.append(full.index_select(0, indices))
        del cache, full
    targets = torch.tensor([labels[s] for s in ids], dtype=torch.int64)
    require(targets.unique().numel() == pin["classes"], "Large fitting class support differs")
    large = (ids, *views, targets)
    shared = shared_record(gate, torch, large, data["train"], prior["data"]["train"])
    require(shared["used_rows"] == stage["small_membership"]["members"]
            and shared["used_order_sha256"] == stage["small_membership"]["ordered_ids_sha256"]
            and data["train"][3].unique().numel() == stage["small_membership"]["classes"], "Small support differs")
    return large, shared, file_sha(evidence_path)


def prepare(project, output):
    require(Path(project).resolve() == PROJECT and Path(output).resolve() == OUT and OUT.name == "d3_fashion_size_comparison_v1",
            "Unexpected comparison namespace")
    stage = read(checked(OUT / "contract.json", CONTRACT))
    for name, pin in stage["authority_sha256"].items():
        checked(OUT / "authority" / name, pin)
    small, pins = load_small(stage)
    pair_pins = small.accepted_files(read(SMALL / "contract.json"))
    require(stage["accepted_pair_manifest_sha256"] == small.PAIR_MANIFEST and
            all(pair_pins[k] == v for k, v in stage["accepted_pair_files"].items()), "LR-pair authority differs")
    old = small.module(PAIR / "resources.py", "accepted_small_lr_resources")
    gate, contract, producer, ns, metrics, final, features, expected, imports = old.runtime()
    torch = ns["torch"]
    torch.set_num_threads(1)
    prior = read(SMALL / "preflight.json")
    require(prior["status"] == "PASS" and prior["producer_first_peak_at_cap"] is True and
            prior["execution_binding_sha256"] == gate.digest({k: v for k, v in prior.items() if k != "execution_binding_sha256"})
            and stage["source_sha256"] == prior["applied_source_sha256"] == {**contract["project_input_sha256"], **old.EXTRA},
            "Small preflight or original project inputs differ")
    env, packages = gate.numerical_environment(ns, contract)
    require(env == prior["environment"] and packages == prior["package_versions"] == stage["runtime"]
            and imports == prior["actual_project_imports"] and list(metrics.FASHION_VALIDATION_PRIMARY_LABELS)
            == prior["primary_labels"] == stage["primary_labels"], "Matched numerical environment or label contract differs")

    roles, data, facts, caches = old.data(gate, contract, producer, ns)
    members = read(SMALL / "run/horizon40/membership.json")
    require(members == dict(train=list(data["train"][0]), training_targets=data["train"][3].tolist(),
                            validation=list(data["validation"][0])) and facts == prior["data"] and caches == prior["caches"]
            and facts["validation"] == stage["validation"], "Accepted small data, validation or caches differ")
    large, shared, evidence_sha = load_large(old, gate, contract, producer, ns, stage, data, prior)
    data["train"] = large
    facts["train"] = subset_record(gate, *large)
    heads, frozen = old.selected_heads(gate, ns)
    require(frozen == prior["frozen_state_tensors"] == stage["frozen"] and old.SELECTED == stage["selected_producer_sha256"]
            and prior["calibration"] == stage["calibration"], "Frozen producer or accepted temperatures differ")
    contexts, artifacts, manifest = small.restore_temperatures(old, ns, features, heads, roles, data.pop("calibration")[0],
                                                              prior, pair_pins)
    initial = old.load_export(gate, torch, expected)
    model = old.build_model(final, features, heads, artifacts, contexts, manifest)
    transfer = old.install(gate, torch, model, initial, expected, frozen, "cuda")
    require(transfer == prior["initial_tensor_transfer"] and transfer["loaded_cpu_tensors"] == stage["init_trainable"]
            and model.feature_mask.name == prior["feature_mask"] == "full" and list(features.FEATURE_NAMES) == stage["ordered_features"]
            and features.FEATURE_SCHEMA_SHA256 == stage["feature_schema_sha256"], "Matched architecture or initialization differs")

    runner = small.module(PAIR / "runner.py", "accepted_model_evaluation")
    ce, f1, logits = runner.evaluate(torch, model, data["validation"], stage["primary_labels"], "cuda:0")
    saved = torch.load(SMALL / (BOUNDARY + "validation.pt"), map_location="cpu", weights_only=True)
    row = read(SMALL / (BOUNDARY + "row.json"))
    require(saved["context_id"] == "horizon40" and saved["completed_epoch"] == 0 and saved["held_out_test_accessed"] is False
            and list(data["validation"][0]) == saved["sample_ids"] and saved["targets"].dtype == torch.int64
            and torch.equal(saved["targets"], data["validation"][3]) and torch.equal(saved["logits"], logits)
            and gate.tensor_hash(logits) == prior["initial_validation_logits_sha256"] == gate.tensor_hash(saved["logits"])
            and ce == prior["initial_validation_ce"] == row["validation_loss"]
            and f1 == prior["initial_validation_macro_f1"] == saved["validation_macro_f1"] == row["validation_macro_f1"],
            "Initial clean predictions or metrics differ from the accepted small arm")
    stable = {k: v for k, v in prior.items() if k != "execution_binding_sha256"}
    stable.update(contract_sha256=CONTRACT, authority_decision_sha256=DECISION, implementation_sha256=file_sha(Path(__file__)),
                  small_manifest_sha256=SMALL_MANIFEST, small_preflight_sha256=pins["preflight.json"],
                  small_execution_binding_sha256=prior["execution_binding_sha256"], small_initial_validation_sha256=pins[BOUNDARY + "validation.pt"],
                  candidate_roles_sha256=stage["large_membership"]["candidate_roles_sha256"], role_evidence_sha256=evidence_sha,
                  shared_resources=shared, shared_count=shared["used_rows"], large_membership=stage["large_membership"], data=facts)
    record = dict(stable, execution_binding_sha256=gate.digest(stable))
    old.write_record(OUT / "preflight.json", record)
    return dict(model=model, **data, primary_labels=tuple(stage["primary_labels"]), record=record)

