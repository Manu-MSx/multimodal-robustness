"""Verify all scientific inputs before one fresh training run."""
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from build_contract import D1, NAMESPACE, archive_comparison, checked, read, require, sha

CONTRACT_SHA256 = "fe05272e4203f9825f678d0c4acaa39614729a09048de9f14da1edda7a161ff4"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def order_digest(ids):
    return hashlib.sha256("".join(x+"\n" for x in ids).encode()).hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B")).hexdigest()


def verify_environment(probe, contract):
    numerical_fields = set(contract["accepted_environment"]) - {"precision_contract"}
    for name in ("historical_environment", "accepted_environment"):
        expected = contract[name]
        if all(probe.get(k) == expected[k] for k in numerical_fields):
            return name
    raise ValueError(f"unapproved numerical environment: {probe}")


def verify_targets(split, rows, ids, used, spec):
    targets = {r["sample_id"]:r["label_index"] for r in rows}
    require(len(rows) == len(set(ids)) == len(ids) and tuple(targets) == tuple(ids)
            and all(r["split"] == split and type(r["label_index"]) is int and 0 <= r["label_index"] < 142 for r in rows),
            f"target membership or order: {split}")
    require(len(set(used)) == len(used) == spec["used_rows"] and order_digest(used) == spec["used_order_sha256"],
            f"fitting or validation order: {split}")
    labels = dict(all_ordered_labels_sha256=digest([targets[k] for k in ids]),
                  used_ordered_labels_sha256=digest([targets[k] for k in used]))
    require(labels == spec["labels"], f"target labels: {split}")
    return targets


def verify_manifest(path, split, spec):
    pin = spec["text"]
    checked(path, pin["manifest_sha256"])
    man = read(path)
    require(man["cache_key"] == pin["key"] and man["identity"]["dataset"] == "fashion"
            and man["identity"]["split"] == split and man["identity"]["representation_kind"].startswith("text_")
            and len(man["ordered_sample_ids"]) == pin["rows"] and len(man["shards"]) == pin["shards"], "text cache identity")
    for i,shard in enumerate(man["shards"]):
        name = shard["file_name"]
        require(name == f"shard_{i:05d}.pt" and shard["index"] == i, "unapproved shard path")
        shard_path = path.parent / "shards" / name
        require(shard_path.stat().st_size == shard["size_bytes"], "shard size")
        checked(shard_path, shard["sha256"])
    return man


def load_data(project, row, contract, d1, runtime):
    spec = contract["dataset"]
    role_file = project / spec["role_path"]
    checked(role_file, spec["role_sha256"])
    roles = runtime["load_training_role_manifest"](role_file, expected_sha256=spec["role_sha256"])
    bindings = spec["d1_bindings"]
    require(dict(roles.role_counts) == bindings["role_counts"], "role sizes")
    bundle = dict(dataset="fashion", seed=17, roles=roles, caches={"image":{}, "text":{}}, targets={})
    head = d1._role_ids(row, bundle)
    require(d1.contract.ordered_text_sha256(head) == bindings["head_fit_ordered_ids_sha256"], "D1 head fit order")
    bundle["head_ids"] = head
    observations = {}
    for split in ("train", "validation"):
        pin = spec[split]["text"]
        root = project / "cache/embeddings/fashion" / pin["key"]
        man = verify_manifest(root/"manifest.json", split, spec[split])
        ids = tuple(man["ordered_sample_ids"])
        require(d1.contract.ordered_text_sha256(ids) == bindings[split+"_ordered_ids_sha256"], "D1 full split order")
        used = head if split == "train" else ids
        rows = runtime["pq"].read_table(project/"data/processed/fashion/metadata.parquet",
                                      columns=["sample_id","split","label_index"], filters=[("split","=",split)]).to_pylist()
        targets = verify_targets(split, rows, ids, used, spec[split])
        if split == "train":
            require(set(roles.assignment_map) == set(ids), "training role membership")
        cache = runtime["packet062b"].load_verified_cache(root, expected_cache_key=pin["key"], expected_sample_ids=ids, expected_dimension=768)
        require(bool(cache.availability_mask.all()) and tensor_hash(cache.embeddings) == pin["cache_order_feature_sha256"],
                f"complete frozen text features: {split}")
        positions = {k:i for i,k in enumerate(ids)}
        used_hash = hashlib.sha256()
        for start in range(0,len(used),1024):
            block = [positions[k] for k in used[start:start+1024]]
            used_hash.update(memoryview(cache.embeddings[block].contiguous().numpy()).cast("B"))
        require(used_hash.hexdigest() == pin["used_order_feature_sha256"], f"ordered used text features: {split}")
        bundle["targets"][split] = targets
        bundle["caches"]["text"][split] = cache
        # D1's shared batch function looks up positions on its image parameter;
        # the text-only forward consumes exclusively the verified text tensor.
        bundle["caches"]["image"][split] = SimpleNamespace(sample_ids=ids, embeddings=runtime["torch"].empty((len(ids),0)))
        observations[split] = dict(spec[split], verified_shards=len(man["shards"]), d1_order_sha256=d1.contract.ordered_text_sha256(used))
    require(not (set(bundle["targets"]["train"]) & set(bundle["targets"]["validation"])), "overlapping data splits")
    bundle["validation_ids"] = tuple(bundle["targets"]["validation"])
    return bundle, observations


def verify_initialization(project, row, d1, bundle, runtime):
    torch = runtime["torch"]
    # Independently replay the CPU linear-layer initialization in the documented order.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        a = torch.nn.Linear(768,256)
        b = torch.nn.Linear(256,142)
    oracle = {name+"."+k:t for name,layer in (("projection",a),("classifier",b)) for k,t in layer.state_dict().items()}
    model = d1._build_model(project,row,bundle,runtime)
    state = model.state_dict()
    require(list(state) == list(oracle)
            and all(t.dtype == torch.float32 and t.device.type == "cpu" and torch.equal(t,oracle[k]) for k,t in state.items()),
            "fresh CPU seed-17 initialization mismatch")
    return {k:tensor_hash(t) for k,t in state.items()}


def prepare(project, output):
    project,output = Path(project).resolve(),Path(output).resolve()
    require(output == project / NAMESPACE == Path(__file__).resolve().parent, "unauthorized namespace")
    checked(output/"contract.json", CONTRACT_SHA256)
    contract = read(output/"contract.json")
    for root,field in ((output,"authority_sha256"), (project,"project_input_sha256")):
        for path,pin in contract[field].items():
            checked(root/path, pin)
    row = contract["context"]
    original = archive_comparison(project,output)
    require(all(contract["archive"][k] == v for k,v in original.items()), "archive evidence")
    sys.path[:0] = [str(project / D1),str(project / "src"),str(project)]
    imported = {}
    for name,rel in contract["import_source_paths"].items():
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == (project/rel).resolve(), f"unbound module: {name}")
        imported[name] = checked(Path(module.__file__), contract["project_input_sha256"][rel])
    d1 = sys.modules["d1_training_runtime"]
    historic = original["context_identity"]
    rebuilt = d1.build_context_identity(historic["context"], inventory_sha256=historic["inventory_sha256"],
                                       execution_contract_sha256=historic["execution_contract_sha256"],
                                       runtime_source_sha256=historic["runtime_source_sha256"])
    require(rebuilt == historic, "archived seed-17 identity mismatch")
    runtime = d1._runtime_imports(project)
    probe = d1.runtime_probe(project, require_cuda=True)
    environment = verify_environment(probe,contract)
    require(runtime["torch"].cuda.device_count() == 1 and runtime["torch"].cuda.current_device() == 0, "one T4 required")
    bundle,observed = load_data(project,row,contract,d1,runtime)
    init = verify_initialization(project,row,d1,bundle,runtime)
    stable = dict(status="PASS", contract_sha256=CONTRACT_SHA256, context_id=row["context_id"],
                  archive_identity_sha256=historic["identity_sha256"], archive_history_sha256=original["result"]["history_sha256"],
                  actual_import_sha256=imported, project_inputs_verified=len(contract["project_input_sha256"]),
                  authorities_verified=len(contract["authority_sha256"]), actual_data=observed,
                  initial_state_tensors=init, initialization_evidence=contract["initialization"], environment=probe,
                  environment_match=environment, package_versions={p:importlib.metadata.version(p) for p in
                  ("torch","numpy","pyarrow","scikit-learn","scipy","PyYAML")}, held_out_test_accessed=False,
                  diagnostic_source_sha256={n:sha(output/n) for n in ("build_contract.py","gate.py","runner.py","control.py","test_runner.py","test_gate.py")})
    record = dict(stable, execution_binding_sha256=digest(stable))
    path = output / "preflight.json"
    if path.exists():
        require(read(path) == record,"prior preflight binding differs")
    else:
        temp = path.with_suffix(".json.pending")
        with temp.open("w", encoding="utf-8",newline="\n") as stream:
            json.dump(record,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp,path)
    return row,d1,runtime,bundle,record
