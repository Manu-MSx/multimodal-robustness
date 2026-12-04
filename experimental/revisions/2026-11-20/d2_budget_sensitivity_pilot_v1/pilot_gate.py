"""Reopen all four frozen parent checkpoints and validation-only inputs before the first update."""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import math
import os
import sys
from pathlib import Path

CONTRACT_SHA256 = "0510645033642ff723ae280bf6018f4d87d1aeefc9ed21f4a0bdb1fdda95223f"
Q = Path("results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification")
S = Q / "five_seed_alignment_sweep_v1"
R = Q / "real_infonce_lambda0_qualification_v1"
PILOT = Path("results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1")
PILOT_SOURCES = ("pilot_runner.py", "pilot_control.py", "pilot_gate.py", "test_runner.py", "test_pilot_gate.py", "build_contract.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_file(path, expected):
    require(sha(path) == expected, "SHA-256 mismatch: " + str(path))


def checked_bytes(path, pin):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "unverified bytes: " + str(path))
    return data


def tensor_hash(t):
    return hashlib.sha256(memoryview(t.detach().cpu().contiguous().numpy()).cast("B")).hexdigest()


def ordered_hash(ids):
    return hashlib.sha256("".join(x + "\n" for x in ids).encode()).hexdigest()


def verify_imports(project, contract):
    hashes = contract["project_input_sha256"]
    result = {}
    for name, rel in contract["import_source_paths"].items():
        module = sys.modules.get(name)
        require(module is not None and Path(module.__file__).resolve() == (project / rel).resolve(), "unbound Python import: " + name)
        check_file(Path(module.__file__), hashes[rel])
        result[name] = {"path":rel, "sha256":hashes[rel]}
    return result


def load_runtime(project, contract):
    # The accepted loader historically inserted the project root. Prefer the hash-bound src tree.
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "src"))
    path = project / S / "d2_alignment_sweep.py"
    spec = importlib.util.spec_from_file_location("accepted_d2_pilot_sweep", path)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    q = sweep.Q
    for obj, path in [(sweep.weighted_objective, path), (q.real_symmetric_infonce, project / Q / "d2_alignment_correction_v2.py"),
                      (q.validate_resume_history, project / R / "d2_real_infonce_qualification.py"),
                      (q.ORIGINAL._batch, project / Q / "d2_qualification_runtime.py")]:
        require(Path(inspect.getsourcefile(obj)).resolve() == path.resolve(), "wrong D2 implementation: " + str(path))
    runtime = q.ORIGINAL._runtime_imports(project)
    imported = verify_imports(project, contract)
    probe = q.ORIGINAL.runtime_probe(project, require_cuda=True)
    hist = contract["historical_environment"]
    for key in hist.keys() - {"host_memory_bytes"}:
        require(probe[key] == hist[key], f"runtime difference {key}: {probe[key]} vs {hist[key]}")
    torch = runtime["torch"]
    require(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, "one visible CUDA device required")
    # Exercise the same genuine symmetric loss called by the runner at both zero and positive lambda.
    x = torch.eye(3, 256, dtype=torch.float32)
    y = x[[1, 2, 0]]
    expected = math.log(math.exp(1 / 0.07) + 2)
    for lam in (0, 0.01, 1):
        task = torch.tensor(2.)
        total, raw, rv = sweep.weighted_objective(task, x, y, lam)
        require(math.isclose(rv, expected, rel_tol=1e-6) and raw.ndim == 0 and
                math.isclose(total.item(), 2 + lam * expected, rel_tol=1e-6), "genuine symmetric InfoNCE gate")
    versions = {p:importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "pyarrow", "scikit-learn", "scipy", "transformers", "tokenizers", "PyYAML")}
    return sweep, runtime, imported, probe, versions


def load_bundle(project, ds, contract, sweep, runtime):
    original = sweep.Q.ORIGINAL
    expected = contract["datasets"][ds]
    summary = read(project / original.PACKET046_SUMMARY_PATH)
    row, = [r for r in summary["runs"] if r.get("dataset") == ds and r.get("model") == "early_fusion" and r.get("seed") == 17]
    role_path = project / "results/runs/role_manifests" / (ds + "_production_roles_v1.json")
    require(row["role_manifest_sha256"] == expected["role_sha256"] and row["role_counts"] == original.EXPECTED_ROLE_COUNTS[ds], "roles: " + ds)
    roles = runtime["load_training_role_manifest"](role_path, expected_sha256=expected["role_sha256"])
    # Check mounted manifests against independently frozen copies before the legacy reader hashes/loads shards.
    for mod, splits in expected["caches"].items():
        for split, pin in splits.items():
            key = pin["key"]
            require(row["cache_digests"][mod][split] == key, "wrong cache key")
            manifest_path = project / "cache/embeddings" / ds / key / "manifest.json"
            man = json.loads(checked_bytes(manifest_path, pin["manifest_sha256"]))
            ident = man["identity"]
            require(ident["dataset"] == ds and ident["split"] == split and ident["representation_kind"].startswith(mod + "_")
                    and man["cache_key"] == runtime["EmbeddingCacheKey"](**ident).digest == key, "cache identity")
    authority = {"datasets":{ds:{"summary_row":row, "roles":roles, "role_path":role_path}}}
    bundle = original.load_validation_bundle(project, ds, authority, runtime)
    require(ordered_hash(bundle["head_ids"]) == expected["head_order_sha256"] and
            ordered_hash(bundle["validation_ids"]) == expected["validation_order_sha256"], "training/validation order: " + ds)
    require(not (set(bundle["targets"]["train"]) & set(bundle["targets"]["validation"])), "overlapping target memberships")
    observation = {}
    for split, used in (("train", bundle["head_ids"]), ("validation", bundle["validation_ids"])):
        images = bundle["caches"]["image"][split]
        ids = tuple(images.sample_ids)
        require(len(set(ids)) == len(ids) and len(set(used)) == len(used), "duplicate sample")
        targets = bundle["targets"][split]
        labels = {"all_ordered_labels_sha256":digest([targets[k] for k in ids]),
                  "used_ordered_labels_sha256":digest([targets[k] for k in used])}
        require(labels == expected["labels"][split], "ordered labels: " + ds + " " + split)
        positions = {k:i for i,k in enumerate(ids)}
        ix = runtime["torch"].tensor([positions[k] for k in used], dtype=runtime["torch"].int64)
        observation[split] = {"labels":labels, "used_rows":len(used), "used_order_sha256":ordered_hash(used),"cache_features":{}}
        for mod, width in (("image",2048), ("text",768)):
            cache = bundle["caches"][mod][split]
            pin = expected["caches"][mod][split]
            t = cache.embeddings
            require(tuple(cache.sample_ids) == ids and list(t.shape) == [pin["rows"], width] and
                    str(t.dtype) == "torch.float32" and bool(cache.availability_mask.all()), "ordered feature shape/availability")
            require(all(bool(runtime["torch"].isfinite(chunk).all()) for chunk in t.split(1024)), "nonfinite frozen features")
            used_hash = hashlib.sha256()
            for block in ix.split(1024):
                used_hash.update(memoryview(t.index_select(0, block).contiguous().numpy()).cast("B"))
            observation[split]["cache_features"][mod] = dict(pin, cache_order_feature_sha256=tensor_hash(t), used_order_feature_sha256=used_hash.hexdigest())
    observation["role_sha256"] = expected["role_sha256"]
    return bundle, observation


def check_parent(ck, arm, identity, history, model, runtime):
    torch = runtime["torch"]
    require(ck["context_identity"] == identity and ck["completed_epoch"] == 75 and ck["held_out_test_accessed"] is False, "checkpoint identity")
    require(ck["history"] == history[:76] and [r["completed_epoch"] for r in history] == list(range(101)), "archived history continuity")
    ctx = identity["context"]
    require((ctx["dataset"], ctx["seed"], ctx["alignment_lambda"], ctx["context_id"]) ==
            (arm["dataset"], 101, arm["alignment_lambda"], arm["source_context"]), "parent context")
    require(ctx["projection_dimension"] == 256 and ctx["temperature"] == 0.07 and ctx["batch_size"] == 64 and
            ctx["recipe"] == "B" and not ctx["shuffle"] and not ctx["drop_last"] and ctx["fitting_role"] == "head_fit" and
            ctx["epoch_cap"] == 100 and ctx["learning_rate"] == 1e-4, "parent protocol")
    require(identity["pair_initialization_sha256"] == arm["pair_initialization_sha256"], "pair initialization")
    best = max(history[:76], key=lambda row: row["validation_macro_f1"])
    require((ck["best_validation_macro_f1"], ck["best_epoch"], ck["best_threshold"]) ==
            (best["validation_macro_f1"], best["completed_epoch"], best["validation_threshold"]) ==
            (arm["prefix_best_score"], arm["prefix_best_epoch"], arm["prefix_best_threshold"]), "prefix selection")
    model.load_state_dict(ck["model_state"], strict=True)
    sched = ck["scheduler_state"]
    opt = ck["optimizer_state"]
    group, = opt["param_groups"]
    require((sched["last_epoch"], sched["T_max"], sched["eta_min"], sched["base_lrs"]) == (75, 100, 0, [0.0001]) and
            group["lr"] == sched["_last_lr"][0] == history[75]["learning_rate_after_epoch"] and
            math.isclose(group["lr"], 0.5e-4*(1+math.cos(math.pi*.75)), rel_tol=1e-12), "scheduler phase")
    require((group["initial_lr"], tuple(group["betas"]), group["weight_decay"], group["eps"], group["amsgrad"]) ==
            (0.0001, (0.9,0.999), 0.01, 1e-8, False), "AdamW settings")
    ids = group["params"]
    require(ids == list(range(8)) and set(ids) == set(opt["state"]) and len(list(model.parameters())) == 8, "optimizer parameters")
    for pid, (name, value) in zip(ids, model.named_parameters(), strict=True):
        actual = ck["model_state"][name]
        require(actual.dtype == value.dtype and torch.isfinite(actual).all().item(), "model tensor " + name)
        state = opt["state"][pid]
        require(state["step"].item() == 75 * arm["steps_per_epoch"], "AdamW step " + name)
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            require(moment.shape == actual.shape and moment.dtype == actual.dtype and torch.isfinite(moment).all().item(), "AdamW " + key)
    rng = ck["rng_state"]
    require(set(rng) == {"python","numpy","torch_cpu","torch_cuda"} and len(rng["torch_cuda"]) == 1 and
            all(t.dtype == torch.uint8 and t.numel() > 0 for t in (rng["torch_cpu"], rng["torch_cuda"][0])), "RNG states")
    return dict(parent_sha256=arm["parent_sha256"], source_context=arm["source_context"], checkpoint_schema=ck["schema"],
                epoch=75, model_parameters=len(ids), optimizer_steps_per_parameter=75*arm["steps_per_epoch"],
                prefix_best_epoch=best["completed_epoch"], prefix_best_score=best["validation_macro_f1"],
                prefix_best_threshold=best["validation_threshold"], prefix_score_weights_available=arm["prefix_best_weights_available"],
                prefix_rows=76, archive_history_sha256=arm["history_sha256"], parent_rate=group["lr"],
                cuda_rng_sha256=tensor_hash(rng["torch_cuda"][0]), cpu_rng_sha256=tensor_hash(rng["torch_cpu"]))


def prepare(project_root, output_root):
    project, output = Path(project_root).resolve(), Path(output_root).resolve()
    require(output == (project / PILOT).resolve(), "incorrect pilot namespace")
    contract = json.loads(checked_bytes(output / "contract.json", CONTRACT_SHA256))
    for name,h in contract["authority_sha256"].items():
        check_file(output / name, h)
    for name,h in contract["project_input_sha256"].items():
        check_file(project / name, h)
    source_hashes = {name:sha(output / name) for name in PILOT_SOURCES}
    sweep, runtime, imported, probe, versions = load_runtime(project, contract)
    bundles, data, parents, observations = {}, {}, {}, {}
    for ds in ("fashion", "mmimdb"):
        bundles[ds], data[ds] = load_bundle(project, ds, contract, sweep, runtime)
    for arm in contract["arms"]:
        aid, ds = arm["arm_id"], arm["dataset"]
        parent_data = checked_bytes(project / arm["parent_path"], arm["parent_sha256"])
        require(len(parent_data) == arm["parent_bytes"], "parent size")
        parent = runtime["torch"].load(io.BytesIO(parent_data), map_location="cpu", weights_only=False)
        identity = read(project / arm["identity_path"])
        history = read(project / arm["history_path"])
        dataset = contract["datasets"][ds]
        require(identity["role_manifest_sha256"] == dataset["role_sha256"] and
                identity["training_order_sha256"] == dataset["head_order_sha256"] and identity["validation_order_sha256"] == dataset["validation_order_sha256"],
                "parent dataset membership")
        for mod, splits in dataset["caches"].items():
            require(all(identity["cache_digests"][mod][split] == pin["key"] for split,pin in splits.items()), "checkpoint cache binding")
        model = sweep.Q.ORIGINAL._model(project, ds, runtime)
        observations[aid] = check_parent(parent, arm, identity, history, model, runtime)
        # Exercise the actual restoration path for all four sources before any child starts.
        optimizer = runtime["torch"].optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        scheduler = runtime["torch"].optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.)
        optimizer.load_state_dict(parent["optimizer_state"])
        scheduler.load_state_dict(parent["scheduler_state"])
        require(scheduler.get_last_lr() == [optimizer.param_groups[0]["lr"]], "loaded scheduler/optimizer LR")
        sweep.Q.ORIGINAL._restore_rng_state(parent["rng_state"], runtime)
        restored = sweep.Q.ORIGINAL._rng_state(runtime)
        saved_rng = parent["rng_state"]
        require(restored["python"] == saved_rng["python"] and restored["numpy"][0] == saved_rng["numpy"][0] and
                runtime["np"].array_equal(restored["numpy"][1], saved_rng["numpy"][1]) and
                restored["numpy"][2:] == saved_rng["numpy"][2:] and
                runtime["torch"].equal(restored["torch_cuda"][0], saved_rng["torch_cuda"][0]) and
                runtime["torch"].equal(restored["torch_cpu"], saved_rng["torch_cpu"]), "RNG restoration")
        parents[aid] = parent
    require(len(parents) == len(set(a["parent_sha256"] for a in contract["arms"])) == 4, "four unique mounted parents")
    numerical_probe = {k:v for k,v in probe.items() if k != "host_memory_bytes"}
    stable = dict(contract_sha256=CONTRACT_SHA256, pilot_source_sha256=source_hashes, actual_project_imports=imported,
                  project_inputs_verified=len(contract["project_input_sha256"]), authority_files_verified=len(contract["authority_sha256"]),
                  environment=numerical_probe, package_versions=versions, actual_data=data, parents=observations, held_out_test_accessed=False)
    binding = digest(stable)
    record = dict(stable, status="PASS", execution_binding_sha256=binding, host_memory_bytes=probe["host_memory_bytes"])
    path = output / "preflight.json"
    if path.exists():
        prior = read(path)
        require(prior["execution_binding_sha256"] == binding and all(prior.get(k)==v for k,v in stable.items()), "previous preflight differs")
        record = prior
    else:
        tmp = path.with_suffix(".json.pending")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    return contract, sweep, runtime, bundles, parents, record

