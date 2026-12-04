"""Restore and verify the bounded D2 inputs before reserving any production updates."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

STAGE = Path("results/supervisor_revisions/2026-11-21/d2_adequacy_execution_v1")
PILOT = Path("results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1")
PILOT_MANIFEST = "c1a198ddff31374f4c40595205f0fd9575e01e4a021c269a7b17ce38342a8340"
PILOT_GATE = "613434da2f4c6a4e43c296cd91b621d3ba0b0824bf59442beccc4f01b28062a1"
PLAN_MANIFEST = "b2da77a3986bbdfa217c3fab4e5b7421ce3fbfa142fe02407e3cfc15f1409b58"
CONTRACT_SHA256 = "9e35e444c4991d374d12f81e3af94247928836327104e28fc201b556186df54c"
AUTHORITY = {"D2_ADEQUACY_PLAN_REVIEW_AND_EXECUTION_2026-11-21.md":
             "c1e19bdf1468dfe1b836f055e2f1ad35bbc292fb713f2d5accea8e1e542ae271",
             "ACTIVE_SUPERVISOR_REVISION_ORDER_2026-11-20.md":
             "5194321e5fabc3d6444034fea2d9afd59f1607426f016200587bd77864dad05b"}
GRID = (0.3, 0.4, 0.5, 0.6, 0.7)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def qualified_path(root, relative):
    rel = Path(relative)
    require(bool(relative) and not rel.is_absolute() and ".." not in rel.parts, "invalid relative path")
    resolved = (root / rel).resolve()
    require(resolved.is_relative_to(root.resolve()), "path escapes source namespace")
    # Explicit aggregate manifests and test-code filenames are safe. Never hash a mixed
    # target parquet or open test splits, held-out predictions, or evaluation payloads.
    forbid = {"test", "test.pt", "test.parquet", "metadata.parquet"}
    require(not any(part.lower() in forbid or "heldout" in part.lower() or "held_out" in part.lower()
                    for part in rel.parts), f"forbidden data path: {rel}")
    return resolved


def payload_path(project, output, rel, pin):
    path = qualified_path(project, rel)
    if not path.is_file():
        path = output / "preflight_inputs" / (pin + ".pt")
    return checked(path, pin)


def pilot_helpers(project):
    path = checked(project / PILOT / "pilot_gate.py", PILOT_GATE)
    spec = importlib.util.spec_from_file_location("frozen_d2_pilot_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_payload(torch, path):
    with path.open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=False)


def check_membership(identity, dataset):
    require(identity["held_out_test_accessed"] is False and
            identity["role_manifest_sha256"] == dataset["role_sha256"] and
            identity["training_order_sha256"] == dataset["head_order_sha256"] and
            identity["validation_order_sha256"] == dataset["validation_order_sha256"], "parent dataset membership")
    require(set(dataset["caches"]) == {"image", "text"}, "modality bindings")
    for mod, splits in dataset["caches"].items():
        require(set(splits) == {"train", "validation"}, "cache split scope")
        require(all(identity["cache_digests"][mod][split] == pin["key"] for split, pin in splits.items()),
                "parent feature cache")


def check_history(history, arm, data):
    require([r["completed_epoch"] for r in history] == list(range(101)), "archived history continuity")
    for epoch, row in enumerate(history):
        require(math.isfinite(row["validation_macro_f1"]) and 0 <= row["validation_macro_f1"] <= 1 and
                row["training_sample_count"] == data["train"]["used_rows"] and
                row["validation_sample_count"] == data["validation"]["used_rows"], "history metric/membership")
        allowed = GRID if arm["dataset"] == "mmimdb" else (None,)
        require(row["validation_threshold"] in allowed, "validation threshold")
        if epoch:
            size = row["training_sample_count"]
            require(row["full_batch_calls"] == size // 64 and row["tail_batch_calls"] == 1 and
                    row["tail_pair_count"] == size % 64 and
                    row.get("alignment_pair_count_total", row.get("auxiliary_pair_count_total")) == size and
                    row.get("alignment_loss_calls", row.get("auxiliary_loss_calls")) == arm["steps_per_epoch"] and
                    row.get("real_loss_called", True) is True, "within-minibatch contrastive pool")


def runtime_threshold_probe(torch, runtime, original):
    require(tuple(original.THRESHOLD_GRID) == GRID, "threshold grid")
    np = runtime["np"]
    # Probability exactly 0.5 exercises inclusive comparison. All labels and examples
    # are synthetic. Three tied optima check the first-maximum rule at the same time.
    selection = runtime["select_global_multilabel_threshold"](
        np.ones((2, 23), dtype=int), np.zeros((2, 23)), GRID, split="validation",
        label_space_identity=runtime["MMIMDB_MODELING_LABEL_SPACE_IDENTITY"])
    require(selection.threshold == GRID[0] and
            [r.threshold for r in selection.validation_trace] == list(GRID) and
            [r.macro_f1 for r in selection.validation_trace] == [1., 1., 1., 0., 0.], "threshold semantics")
    require(not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu"), "autocast enabled")


def check_parent(parent, arm, ident, history, model, runtime, pilot):
    torch = runtime["torch"]
    ctx = ident["context"]
    ds, seed, lam = arm["dataset"], arm["seed"], arm["alignment_lambda"]
    require((ctx["dataset"], ctx["seed"], ctx["alignment_lambda"], ctx["context_id"]) ==
            (ds, seed, lam, arm["source_context"]), "parent context")
    require((ctx["recipe"], ctx["projection_dimension"], ctx["temperature"], ctx["batch_size"],
             ctx["fitting_role"], ctx["epoch_cap"], ctx["learning_rate"], ctx["shuffle"], ctx["drop_last"]) ==
            ("B", 256, 0.07, 64, "head_fit", 100, 1e-4, False, False), "parent training settings")
    require(parent["completed_epoch"] == 75 and parent["held_out_test_accessed"] is False and
            parent["context_identity"] == ident and parent["history"] == history[:76], "parent identity/epoch/prefix")
    require(ident["pair_initialization_sha256"] == arm["pair_initialization_sha256"], "parent initialization")
    best = max(history[:76], key=lambda r: r["validation_macro_f1"])
    require((parent["best_epoch"], parent["best_validation_macro_f1"], parent["best_threshold"]) ==
            (best["completed_epoch"], best["validation_macro_f1"], best["validation_threshold"]) ==
            (arm["prefix_best_epoch"], arm["prefix_best_score"], arm["prefix_best_threshold"]), "prefix selection")
    model.load_state_dict(parent["model_state"], strict=True)
    opt, sched = parent["optimizer_state"], parent["scheduler_state"]
    group, = opt["param_groups"]
    require((sched["last_epoch"], sched["_step_count"], sched["T_max"], sched["eta_min"], sched["base_lrs"]) ==
            (75, 76, 100, 0, [1e-4]) and sched["_last_lr"] == [group["lr"]] and
            group["lr"] == history[75]["learning_rate_after_epoch"] and
            math.isclose(group["lr"], 0.5e-4*(1+math.cos(math.pi*.75)), rel_tol=1e-12), "scheduler phase")
    require((group["initial_lr"], tuple(group["betas"]), group["eps"], group["weight_decay"], group["amsgrad"]) ==
            (1e-4, (.9, .999), 1e-8, .01, False), "AdamW settings")
    require((group["maximize"], group["foreach"], group["capturable"], group["differentiable"],
             group["fused"], group["decoupled_weight_decay"]) ==
            (False, None, False, False, None, True), "AdamW execution options")
    ids = group["params"]
    names = [name for name, _ in model.named_parameters()]
    require(ids == list(range(8)) and set(opt["state"]) == set(ids) and list(parent["model_state"]) == names,
            "model/optimizer parameter order")
    for pid, (name, param) in zip(ids, model.named_parameters(), strict=True):
        saved = parent["model_state"][name]
        require(saved.dtype == param.dtype == torch.float32 and torch.isfinite(saved).all().item() and
                torch.equal(param.detach().cpu(), saved), f"model restore {name}")
        moment = opt["state"][pid]
        require(set(moment) == {"step", "exp_avg", "exp_avg_sq"} and
                moment["step"].item() == arm["steps_per_epoch"] * 75, f"AdamW step {name}")
        for key in ("exp_avg", "exp_avg_sq"):
            t = moment[key]
            require(t.shape == saved.shape and t.dtype == saved.dtype and torch.isfinite(t).all().item(),
                    f"AdamW {key} {name}")
        require((moment["exp_avg_sq"] >= 0).all().item(), f"negative second moment {name}")
    rng = parent["rng_state"]
    require(set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"} and len(rng["torch_cuda"]) == 1 and
            all(t.dtype == torch.uint8 and t.numel() for t in (rng["torch_cpu"], rng["torch_cuda"][0])), "RNG state")
    return dict(parent_sha256=arm["parent_sha256"], parent_bytes=arm["parent_bytes"], source_context=arm["source_context"],
                checkpoint_schema=parent["schema"], epoch=75, model_parameters=names,
                optimizer_steps_per_parameter=arm["steps_per_epoch"]*75, parent_rate=group["lr"],
                prefix_rows=76, archive_history_sha256=arm["history_sha256"], prefix_best_epoch=best["completed_epoch"],
                prefix_best_score=best["validation_macro_f1"], prefix_best_threshold=best["validation_threshold"],
                prefix_score_weights_available=arm["prefix_best_weights_available"],
                cuda_rng_sha256=pilot.tensor_hash(rng["torch_cuda"][0]), cpu_rng_sha256=pilot.tensor_hash(rng["torch_cpu"]))


def restore_gpu(original, model, parent, runtime):
    torch = runtime["torch"]
    model = model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.)
    optimizer.load_state_dict(parent["optimizer_state"])
    scheduler.load_state_dict(parent["scheduler_state"])
    restored_opt = optimizer.state_dict()
    require(restored_opt["param_groups"] == parent["optimizer_state"]["param_groups"] and
            scheduler.state_dict() == parent["scheduler_state"] and
            scheduler.get_last_lr() == [optimizer.param_groups[0]["lr"]], "restored optimizer/scheduler")
    for key, state in parent["optimizer_state"]["state"].items():
        for name, tensor in state.items():
            restored = restored_opt["state"][key][name]
            require((name == "step" or restored.device.type == "cuda") and torch.equal(restored.cpu(), tensor),
                    "GPU optimizer restore")
    require(all(torch.equal(model.state_dict()[k].cpu(), t) for k,t in parent["model_state"].items()), "GPU model restore")
    original._restore_rng_state(parent["rng_state"], runtime)
    actual, saved = original._rng_state(runtime), parent["rng_state"]
    require(actual["python"] == saved["python"] and actual["numpy"][0] == saved["numpy"][0] and
            runtime["np"].array_equal(actual["numpy"][1], saved["numpy"][1]) and actual["numpy"][2:] == saved["numpy"][2:]
            and torch.equal(actual["torch_cpu"], saved["torch_cpu"]) and
            torch.equal(actual["torch_cuda"][0], saved["torch_cuda"][0]), "RNG restoration")


def check_roster(contract, roster):
    expected = {r["context_id"]: r for r in roster}
    require(len(expected) == 50 and len(contract["arms"]) == 46 and len(contract["reuse"]) == 4, "roster counts")
    new = {r["context_id"] for r in roster if int(r["new_updates"])}
    require({a["logical_context"] for a in contract["arms"]} == new and
            len({a["parent_sha256"] for a in contract["arms"]}) == 46 and
            len({a["arm_id"] for a in contract["arms"]}) == 46 and
            sum(50*a["steps_per_epoch"] for a in contract["arms"]) == 599150, "new roster membership/budget")
    for arm in contract["arms"]:
        r = expected[arm["logical_context"]]
        require((arm["dataset"], arm["seed"], arm["alignment_lambda"], arm["steps_per_epoch"]) ==
                (r["dataset"], int(r["seed"]), float(r["coefficient"]), int(r["updates_per_epoch"])), "roster identity")
        for field in ("parent_sha256", "identity_sha256", "history_sha256", "exact_prefix_weight_path",
                      "exact_prefix_weight_sha256"):
            require(arm[field] == r[field], "roster binding " + field)
        require(arm["parent_bytes"] == int(r["parent_bytes"]) and arm["source_context"] == r["parent_source_context"]
                and arm["pair_initialization_sha256"] == r["initialization_sha256"] and
                arm["prefix_best_weights_available"] is bool(r["exact_prefix_weight_sha256"]), "roster parent/availability")
    require({a["pilot_result_path"] for a in contract["reuse"]} ==
            {r["pilot_result_path"] for r in roster if not int(r["new_updates"])}, "pilot reuse membership")


def verify_reuse(project, manifest, roster, torch):
    base = project / PILOT
    pins = {r["path"]:r for r in manifest["entries"]}
    def pinned(rel):
        path = qualified_path(base, rel)
        row = pins[Path(rel).as_posix()]
        require(path.stat().st_size == row["bytes"], f"pilot size: {rel}")
        return checked(path, row["sha256"])
    report, sizes = {}, {}
    with pinned("audit/endpoints.csv").open(encoding="utf-8",newline="") as stream:
        endpoints = list(csv.DictReader(stream))
    complete = read(pinned("training_complete.json"))
    require(complete["held_out_test_accessed"] is False and complete["optimizer_updates"] == 52100, "pilot completion")
    for ref in roster:
        if int(ref["new_updates"]):
            continue
        result_path = Path(ref["pilot_result_path"]).relative_to(PILOT)
        root = result_path.parent
        result = read(pinned(result_path))
        require(complete["result_sha256"][root.name] == pins[result_path.as_posix()]["sha256"] and
                (result["dataset"], result["seed"], result["alignment_lambda"], result["completed_epoch"],
                 result["optimizer_updates"], result["held_out_test_accessed"]) ==
                (ref["dataset"], int(ref["seed"]), float(ref["coefficient"]), 125,
                 50 * int(ref["updates_per_epoch"]), False), "pilot result identity")
        identity = read(pinned(root / "identity.json"))
        require(identity["arm"]["parent_sha256"] == ref["parent_sha256"] and
                identity["context_id"] == result["context_id"] and
                result["context_identity_sha256"] == pins[(root/"identity.json").as_posix()]["sha256"], "pilot lineage")
        history = read(pinned(root / "prefix_history.json"))
        previous = ref["parent_sha256"]
        for epoch in range(76, 126):
            directory = root / "epochs" / f"{epoch:03d}"
            commit_path = directory/"commit.json"
            commit = read(pinned(commit_path))
            require((commit["completed_epoch"], commit["previous_commit_sha256"], commit["parent_sha256"],
                     commit["context_id"], commit["identity_sha256"], commit["reserved_optimizer_updates"]) ==
                    (epoch, previous, ref["parent_sha256"], result["context_id"], result["context_identity_sha256"],
                     int(ref["updates_per_epoch"])), "pilot commit lineage")
            require(set(commit["files"]) == {"intent.json", "row.json", "checkpoint.pt", "validation.pt"}, "pilot epoch files")
            size = pins[commit_path.as_posix()]["bytes"]
            for name, pin in commit["files"].items():
                rel = directory/name
                file = pinned(rel)
                require(pins[rel.as_posix()]["sha256"] == pin, "pilot commit payload")
                size += file.stat().st_size
                if name == "row.json":
                    history.append(read(file))
            sizes[ref["dataset"]] = max(size, sizes.get(ref["dataset"], 0))
            previous = pins[commit_path.as_posix()]["sha256"]
        require(previous == result["last_commit_sha256"] and [r["completed_epoch"] for r in history] == list(range(126)),
                "pilot complete history")
        for field, row in (("selected_checkpoint", max(history,key=lambda r:r["validation_macro_f1"])),
                           ("last_checkpoint", history[-1])):
            item = result[field]
            ck_path = root/item["path"]
            require(item["scope"] == "arm" and item["completed_epoch"] == row["completed_epoch"] and
                    item["sha256"] == pins[ck_path.as_posix()]["sha256"], "pilot endpoint hash")
            ck = load_payload(torch, base/ck_path)
            require(ck["completed_epoch"] == row["completed_epoch"] and ck["context_identity"] == identity
                    and ck["held_out_test_accessed"] is False and ck["history"] == history[:ck["completed_epoch"]+1],
                    "pilot endpoint payload")
            if field == "selected_checkpoint":
                require(item["sha256"] == ref["pilot_selected_weight_sha256"] and
                        (result["best_validation_macro_f1"],result["selected_threshold"]) ==
                        (row["validation_macro_f1"],row["validation_threshold"]), "pilot selected score")
            else:
                require((result["last_validation_macro_f1"],result["last_threshold"]) ==
                        (row["validation_macro_f1"],row["validation_threshold"]), "pilot last score")
        caps = {}
        for cap in (75,100,115,125):
            endpoint, = [r for r in endpoints if r["dataset"] == ref["dataset"] and
                         float(r["alignment_lambda"]) == result["alignment_lambda"] and
                         r["policy"] == "candidate" and int(r["cap"]) == cap]
            first = max(history[:cap+1],key=lambda r:r["validation_macro_f1"])
            selected_epoch = first["completed_epoch"]
            selected_pin = (pins[(root/f"epochs/{selected_epoch:03d}/checkpoint.pt").as_posix()]["sha256"]
                            if selected_epoch > 75 else ref["exact_prefix_weight_sha256"])
            last_pin = ref["parent_sha256"] if cap == 75 else pins[(root/f"epochs/{cap:03d}/checkpoint.pt").as_posix()]["sha256"]
            threshold = lambda s: float(s) if s else None
            require((int(endpoint["first_peak_epoch"]),float(endpoint["selected_f1"]),threshold(endpoint["selected_threshold"]),
                     float(endpoint["last_f1"]),threshold(endpoint["last_threshold"]),endpoint["selected_weight_sha256"]) ==
                    (selected_epoch,first["validation_macro_f1"],first["validation_threshold"],
                     history[cap]["validation_macro_f1"],history[cap]["validation_threshold"],selected_pin), "pilot cap selection")
            caps[str(cap)] = dict(selected_epoch=selected_epoch,selected_sha256=selected_pin or None,last_sha256=last_pin)
        report[root.name] = dict(epochs=50, caps=caps,last_commit_sha256=previous, selected_checkpoint=result["selected_checkpoint"],
                                 last_checkpoint=result["last_checkpoint"])
    return report, sizes


def check_capacity(output, sizes, arms):
    # Use the largest observed per-epoch footprint for each dataset. Account for
    # already persisted epochs during recovery; the writer separately validates the journal.
    remaining = 0
    for arm in arms:
        epochs = output/"runs"/arm["arm_id"]/"epochs"
        committed = (sum((epochs/f"{e:03d}"/"commit.json").is_file() for e in range(76,126))
                     if epochs.is_dir() else 0)
        remaining += (50-committed)*sizes[arm["dataset"]]
    # Reserve room for the additional validation loss and threshold traces, final tables and plots.
    required = remaining + (remaining // 20) + 16 * 1024**2
    free = shutil.disk_usage(output).free
    require(free >= required, f"mounted storage needs {required} bytes; {free} available")
    with tempfile.TemporaryDirectory(prefix=".persistence-probe-", dir=output) as directory:
        path = Path(directory)/"probe"
        with path.open("xb") as f:
            f.write(b"D2 persistence probe"); f.flush(); os.fsync(f.fileno())
        require(path.read_bytes() == b"D2 persistence probe", "mounted persistence readback")
    return dict(mounted_free_bytes=free, required_bytes=required, per_dataset_max_pilot_epoch_bytes=sizes)


def prepare(project_root, output_root):
    project, output = Path(project_root).resolve(), Path(output_root).resolve()
    require(output == (project/STAGE).resolve(), "incorrect execution namespace")
    deployment = read(output/"deployment.json")
    source = deployment["sha256"]
    require({"contract.json","gate.py","test_gate.py"} <= source.keys() and source["contract.json"] == CONTRACT_SHA256,
            "missing or incorrect deployment bindings")
    for rel, pin in source.items():
        checked(qualified_path(output,rel), pin)
    contract = read(output/"contract.json")
    for rel, pin in contract["authority_sha256"].items():
        checked(qualified_path(output,rel),pin)
    for name,pin in AUTHORITY.items():
        checked(output/"authority"/name,pin)
    for rel, pin in contract["project_input_sha256"].items():
        path = qualified_path(project,rel)
        if path.suffix == ".pt":
            payload_path(project,output,rel,pin)
        else:
            checked(path,pin)
    plan = output.with_name("d2_adequacy_plan_v1")
    plan_manifest = read(checked(plan/"artifact_manifest.json",PLAN_MANIFEST))
    roster_pin = plan_manifest["files"]["proposed_roster.csv"]["sha256"]
    with checked(plan/"proposed_roster.csv",roster_pin).open(encoding="utf-8", newline="") as f:
        roster = list(csv.DictReader(f))
    check_roster(contract,roster)
    pilot = pilot_helpers(project)
    pilot_manifest = read(checked(project/PILOT/"artifact_manifest.json", PILOT_MANIFEST))
    pf_pin, = [e["sha256"] for e in pilot_manifest["entries"] if e["path"] == "preflight.json"]
    baseline = read(checked(project/PILOT/"preflight.json", pf_pin))
    sweep, runtime, imported, probe, versions = pilot.load_runtime(project,contract)
    env = {k:v for k,v in probe.items() if k != "host_memory_bytes"}
    require(env == baseline["environment"] and versions == baseline["package_versions"] and
            imported == baseline["actual_project_imports"], "pilot runtime/package/import mismatch")
    torch = runtime["torch"]
    runtime_threshold_probe(torch,runtime,sweep.Q.ORIGINAL)
    bundles, data, parents, observations = {}, {}, {}, {}
    for ds, dataset in contract["datasets"].items():
        require(ds in {"fashion","mmimdb"} and set(dataset["caches"]) == {"image","text"} and
                all(set(splits) == {"train","validation"} for splits in dataset["caches"].values()), "dataset/split scope")
        bundles[ds], data[ds] = pilot.load_bundle(project,ds,contract,sweep,runtime)
        require(data[ds] == baseline["actual_data"][ds], "actual feature/label/order bytes: " + ds)
    reuse, sizes = verify_reuse(project,pilot_manifest,roster,torch)
    capacity = check_capacity(output,sizes,contract["arms"])
    for arm in contract["arms"]:
        aid, ds = arm["arm_id"], arm["dataset"]
        path = payload_path(project,output,arm["parent_path"],arm["parent_sha256"])
        require(path.stat().st_size == arm["parent_bytes"], "parent bytes")
        parent = load_payload(torch,path)
        ident = read(checked(qualified_path(project,arm["identity_path"]), arm["identity_sha256"]))
        history = read(checked(qualified_path(project,arm["history_path"]), arm["history_sha256"]))
        check_membership(ident,contract["datasets"][ds])
        check_history(history,arm,data[ds])
        model = sweep.Q.ORIGINAL._model(project,ds,runtime)
        init = load_payload(torch,payload_path(project,output,arm["pair_initialization_path"],arm["pair_initialization_sha256"]))
        require((init["dataset"], init["seed"], init["recipe"], init["pair_identity"]) ==
                (ds, arm["seed"], "B", ident["pair_identity"]), "initialization context")
        model.load_state_dict(init["model_state"],strict=True)
        require(all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in init["model_state"].values()),
                "initialization tensors")
        if arm["prefix_best_weights_available"]:
            best_path = payload_path(project,output,arm["exact_prefix_weight_path"],arm["exact_prefix_weight_sha256"])
            best = load_payload(torch,best_path)
            require(best["context_identity"] == ident and best["completed_epoch"] == best["best_epoch"] == arm["prefix_best_epoch"]
                    and best["best_threshold"] == arm["prefix_best_threshold"] and best["best_validation_macro_f1"] == arm["prefix_best_score"]
                    and best["history"] == history[:best["completed_epoch"]+1], "prefix weight identity")
            model.load_state_dict(best["model_state"],strict=True)
            del best
        observations[aid] = check_parent(parent,arm,ident,history,model,runtime,pilot)
        restore_gpu(sweep.Q.ORIGINAL,model,parent,runtime)
        del model,init
        parents[aid] = parent
    stable = dict(contract_sha256=source["contract.json"], deployment_sha256=sha(output/"deployment.json"),
                  actual_project_imports=imported, environment=env, package_versions=versions, actual_data=data,
                  parents=observations, reuse=reuse, project_inputs_verified=len(contract["project_input_sha256"]),
                  authority_files_verified=len(contract["authority_sha256"]), held_out_test_accessed=False)
    binding = pilot.digest(stable)
    dest = output/"preflight.json"
    if dest.exists():
        record = read(dest)
        require(record["status"] == "PASS" and record["execution_binding_sha256"] == binding and
                all(record[k] == v for k,v in stable.items()), "previous preflight differs")
    else:
        record = dict(stable, status="PASS", execution_binding_sha256=binding, capacity=capacity,
                      host_memory_bytes=probe["host_memory_bytes"])
        with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False, encoding="utf-8") as stream:
            json.dump(record,stream,indent=2,sort_keys=True,allow_nan=False); stream.write("\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(stream.name,dest)
    return contract, sweep, runtime, bundles, parents, record
