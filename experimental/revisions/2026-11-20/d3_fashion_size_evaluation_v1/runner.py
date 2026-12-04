"""Frozen Fashion inference for the selected small and large models and their shared Late control."""
import argparse
import copy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
PAIR = OUT.with_name("d3_fashion_small_lr_qualification_v1")
SMALL = OUT.with_name("d3_fashion_small_horizon_diagnostic_v1")
LARGE = OUT.with_name("d3_fashion_size_comparison_v1")
PRODUCER = OUT.with_name("d3_fashion_producer_qualification_v2")
MANIFESTS = {PAIR: "c8905891479d1b490d3a8188720db00a055b802ba1e67bbaf7e6fb800cf34dbe",
             SMALL: "b876ce71e3e1502fc45daa70f97fa43719da43c8ff616565ac07f9cd37ddd175",
             LARGE: "2ad342941c596f041493480d352f88f32b7d34b0e4de6c18aa6c926eeff990af",
             PRODUCER: "ead4d6c5c0e3a650d43794dd0b3cae38a15c3e131e41e9c3618ec7389a0f9597"}
SELECTED = {"small": (SMALL, "horizon40", 31, "8566e00d37353e0ed018055a839678e395e52c409982ff361d689fd6064b1a62"),
            "large": (LARGE, "large", 38, "b7cccf65a1164da890a30dbf73a7d5d263cbba045a52e5961bbbc752eecef8d2")}
PRODUCER_SHA = "60d284d789f9e149769f8b9227bea280f2a2227c224e41db1e2fae8de1ea500a"
MATCHED = "results/matched_baseline_controls/packet059a_production.py"
MATCHED_SHA = "5657d6261803459690829f8e08cc8846434cec44429fee0eb2b27d0b241a3ccb"
ARMS = ("small", "large", "late")
FILES = ("identity.json", "predictions.pt", "metrics.json")


def require(value, message):
    if not value:
        raise ValueError(message)


def module(path, name, sha):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"Changed source: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


io = module(OUT.parent / "d2_budget_sensitivity_pilot_v1/pilot_runner.py", "fashion_fixed_eval_io",
            "051a87da2198ed1b1db1b8351707e1b0dfb6532a237c0a15100daabb5513df84")


def manifest(root):
    path = root / "artifact_manifest.json"
    require(io.sha(path) == MANIFESTS[root], f"Changed release manifest: {root.name}")
    return {row["path"]: row for row in io.read(path)["entries"]}


def payload(root, entries, rel):
    path = root / rel
    expected = entries[rel]
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == expected["bytes"]
            and io.sha(path) == expected["sha256"], f"Changed release payload: {path}")
    return path


def state_hashes(state):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k, v in state.items()}


def lock_model(torch, model, state, device):
    model.load_state_dict(state, strict=True)
    hashes = state_hashes(state)
    require(state_hashes(model.state_dict()) == hashes, "Strict CPU model readback differs")
    model.requires_grad_(False).to(device).eval()
    require(state_hashes(model.state_dict()) == hashes, "Device readback differs from selected state")
    verify_model(torch, model, hashes, device)
    return hashes


def verify_model(torch, model, hashes, device):
    require(not any(m.training for m in model.modules()) and not torch.is_autocast_enabled()
            and all(not p.requires_grad and p.grad is None and p.dtype == torch.float32
                    and p.device == torch.device(device) for p in model.parameters())
            and hashes == state_hashes(model.state_dict()), "Evaluation parameters, mode or device changed")


def freeze_contract(output):
    path = output / "contract.json"
    sha = io.sha(path)
    require((output / "contract.sha256").read_bytes() == (sha + "\n").encode("ascii"), "Evaluation contract is not frozen")
    contract = io.read(path)
    require(contract["seed"] == 101 and contract["test_count"] == 3555 and len(contract["primary_labels"]) == 120
            and len(set(contract["primary_labels"])) == 120 and set(contract["arms"]) == set(ARMS)
            and contract["metrics"] == ["macro_f1"] and len(set(contract["conditions"])) == len(contract["conditions"]) == 21,
            "Unexpected frozen evaluation scope")
    for arm, (root, context, epoch, checkpoint) in SELECTED.items():
        want = root / f"run/{context}/epochs/{epoch:03d}/checkpoint.pt"
        require(contract["arms"][arm]["checkpoint_sha256"] == checkpoint and
                contract["arms"][arm]["checkpoint_path"] == want.relative_to(PROJECT).as_posix(), f"Incorrect {arm} selection")
    late = PRODUCER / "run/epochs/020/checkpoint.pt"
    require(contract["arms"]["late"]["checkpoint_sha256"] == PRODUCER_SHA and
            contract["arms"]["late"]["checkpoint_path"] == late.relative_to(PROJECT).as_posix(), "Incorrect Late control")
    for group in ("source_sha256", "release_sha256"):
        for relative, expected in contract[group].items():
            path = (PROJECT / relative).resolve()
            require(path.is_relative_to(PROJECT) and io.sha(path) == expected, f"Frozen {group} differs: {relative}")
    return contract, sha


def load_models(torch, contract):
    entries = {root: manifest(root) for root in MANIFESTS}
    old = module(PAIR / "resources.py", "fixed_eval_pair_resources", entries[PAIR]["resources.py"]["sha256"])
    small = module(SMALL / "resources.py", "fixed_eval_small_resources", entries[SMALL]["resources.py"]["sha256"])
    gate, producer_contract, producer, ns, metrics, final, features, _, _ = old.runtime(exporting=True)
    torch.set_num_threads(1)
    env, versions = gate.numerical_environment(ns, producer_contract)
    prior = io.read(payload(PAIR, entries[PAIR], "preflight.json"))
    require(env == prior["environment"] and versions == prior["package_versions"] and
            tuple(metrics.FASHION_TEST_PRIMARY_LABELS) == tuple(contract["primary_labels"]),
            "Test metric basis or T4 runtime differs")
    role_path = PROJECT / gate.ROLE
    require(io.sha(role_path) == producer_contract["project_input_sha256"][gate.ROLE], "Changed role manifest")
    roles = ns["load_training_role_manifest"](role_path, expected_sha256=producer_contract["project_input_sha256"][gate.ROLE])
    ids = producer._selected_ids({"roles": roles}, "temperature_fit")
    heads, frozen = old.selected_heads(gate, ns)
    require(old.SELECTED == PRODUCER_SHA and frozen == prior["frozen_state_tensors"], "Producer parameters differ")
    pins = {}
    for modality in ("image", "text"):
        rel = f"calibration/{modality}_temperature.json"
        path = payload(PAIR, entries[PAIR], rel)
        pins[rel] = io.sha(path)
        require(pins[rel] == contract["temperature_sha256"][modality], "Temperature was not selected by this contract")
    contexts, temperatures, sources = small.restore_temperatures(old, ns, features, heads, roles, ids, prior, pins)
    models, model_facts = {}, {}
    for arm, (root, context, epoch, expected_sha) in SELECTED.items():
        index = entries[root]
        rel = f"run/{context}/"
        result = io.read(payload(root, index, rel + "result.json"))
        identity = io.read(payload(root, index, rel + "identity.json"))
        accepted_gate = io.read(payload(root, index, "preflight.json"))
        ckpt = f"epochs/{epoch:03d}/checkpoint.pt"
        path = payload(root, index, rel + ckpt)
        require(result["state"] == "complete" and result["best_epoch"] == epoch and
                result["selected_checkpoint"] == dict(completed_epoch=epoch, path=ckpt, sha256=expected_sha)
                and index[rel + ckpt]["sha256"] == expected_sha and result["held_out_test_accessed"] is False
                and accepted_gate["selected_checkpoint_sha256"] == PRODUCER_SHA and
                accepted_gate["calibration"] == prior["calibration"] and accepted_gate["feature_mask"] == "full"
                and identity["execution_binding_sha256"] == accepted_gate["execution_binding_sha256"]
                and identity["frozen_state_tensors"] == frozen, f"Selected {arm} resource identities differ")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        require(saved["context_identity"] == identity and saved["completed_epoch"] == saved["best_epoch"] == epoch
                and saved["held_out_test_accessed"] is False, f"Selected {arm} checkpoint metadata differs")
        model = old.build_model(final, features, copy.deepcopy(heads), temperatures, contexts, sources)
        hashes = lock_model(torch, model, saved["model_state"], "cuda:0")
        require(all(hashes.get(k) == v for k, v in frozen.items()) and model.feature_mask.name == "full",
                "Selected state replaced the frozen producer")
        models[arm] = model
        model_facts[arm] = dict(checkpoint_sha256=expected_sha, completed_epoch=epoch, state_tensors=hashes,
                                checkpoint_path=path.relative_to(PROJECT).as_posix(), source_release_sha256=MANIFESTS[root],
                                training_identity_sha256=index[rel + "identity.json"]["sha256"],
                                selected_result_sha256=index[rel + "result.json"]["sha256"])
    matched = module(PROJECT / MATCHED, "fixed_eval_059a", MATCHED_SHA)
    require(list(matched.CONDITIONS) == contract["conditions"], "Condition roster/order differs from original matched evaluation")
    late = matched.FrozenProducerMatchedModel(models["small"], "matched_late", 142, 101).to("cuda:0").eval()
    verify_model(torch, late, frozen, "cuda:0")
    require(late.core is None and not tuple(late.named_trainable_parameters()), "Late contains a learned fusion model")
    models["late"] = late
    model_facts["late"] = dict(checkpoint_sha256=PRODUCER_SHA, completed_epoch=20, state_tensors=frozen,
                               checkpoint_path=contract["arms"]["late"]["checkpoint_path"],
                               source_release_sha256=MANIFESTS[PRODUCER], wrapper_sha256=MATCHED_SHA)
    facts = dict(arms=model_facts, producer_checkpoint_sha256=PRODUCER_SHA, temperature_sha256=contract["temperature_sha256"],
                 environment=env, package_versions=versions, original_evaluator_sha256=io.sha(PROJECT / old.FINAL),
                 historical_batch_size=256, training_updates=0, calibration_refits=0)
    return models, facts, final, metrics


def infer(torch, final, model, data, arm, device):
    native_arm = "matched_late" if arm == "late" else "adaptive_full"
    chunks = {"image_logits": [], "text_logits": []}
    sizes = []

    def capture(_model, _args, out):
        image = out.image_logits if arm == "late" else out.image_auxiliary_logits
        text = out.text_logits if arm == "late" else out.text_auxiliary_logits
        if arm == "late":
            mask = out.availability_mask.to(dtype=image.dtype)
            weights = mask / mask.sum(1, keepdim=True)
            probs = weights[:, :1] * image.softmax(1) + weights[:, 1:] * text.softmax(1)
            require(torch.equal(out.logits, probs.clamp_min(1e-15).log()), "Late native output differs from raw-softmax rule")
        for name, value in (("image_logits", image), ("text_logits", text)):
            require(value.shape == out.logits.shape and value.dtype == torch.float32 and torch.isfinite(value).all(),
                    "Invalid branch output")
            chunks[name].append(value.detach().cpu())
        sizes.append(image.shape[0])

    handle = model.register_forward_hook(capture)
    try:
        tensors = SimpleNamespace(image=data["image"], text=data["text"], availability=data["availability"])
        scores, traces = final._infer_with_traces(model, tensors, native_arm, torch.device(device), batch_size=256)
    finally:
        handle.remove()
    n = len(data["sample_ids"])
    require(scores.dtype == torch.float32 and scores.shape == (n, 142)
            and sizes == [min(256, n-i) for i in range(0, n, 256)]
            and torch.equal(traces["availability"], data["availability"]), "Output shape, batches or masks differ")
    output_key = "fused_log_probabilities" if arm == "late" else "logits"
    return dict(sample_ids=list(data["sample_ids"]), targets=data["targets"].cpu(), availability=data["availability"].cpu(),
                donor_indices=data.get("donor_indices", []),
                predictions=scores.argmax(1), **{output_key: scores}, traces=traces,
                **{k: torch.cat(v) for k, v in chunks.items()})


def verify_cell(dest, identity):
    require(not dest.is_symlink() and dest.is_dir()
            and {p.name for p in dest.iterdir()} == set(FILES) | {"commit.json"}
            and all(p.is_file() and not p.is_symlink() for p in dest.iterdir()), f"Incomplete or unexpected cell: {dest}")
    require(io.read(dest / "identity.json") == identity, f"Changed cell identity: {dest}")
    expected = dict(state="complete", files={n: io.sha(dest / n) for n in FILES},
                    sizes={n: (dest / n).stat().st_size for n in FILES})
    require(io.read(dest / "commit.json") == expected, f"Cell evidence hash mismatch: {dest}")
    return io.read(dest / "metrics.json"), io.sha(dest / "commit.json")


def stage_cell(dest, identity):
    """Recover incomplete inference staging without touching published cells."""
    pending = dest.parent / ("." + dest.name + ".pending")
    if pending.exists():
        require(pending.is_dir() and not pending.is_symlink(), "Unsafe pending cell directory")
        if (pending / "commit.json").exists():
            verify_cell(pending, identity)
            pending.rename(dest)
            io.sync_dir(dest.parent)
            return None
        for p in pending.iterdir():
            require(p.name in set(FILES) | {"commit.json"} and p.is_file() and not p.is_symlink(),
                    f"Unexpected pending cell content: {p}")
        if (pending / "identity.json").exists():
            require(io.read(pending / "identity.json") == identity, "Staging belongs to a different cell identity")
        for p in pending.iterdir():
            p.unlink()
    else:
        io.directory(pending)
    io.write_json(pending / "identity.json", identity)
    return pending


def complete_cell(torch, final, metrics, model, data, arm, dest, identity):
    if dest.exists():
        return verify_cell(dest, identity)
    pending = stage_cell(dest, identity)
    if pending is None:
        return verify_cell(dest, identity)
    output = infer(torch, final, model, data, arm, "cuda:0")
    output["identity_sha256"] = io.sha(pending / "identity.json")
    key = "fused_log_probabilities" if arm == "late" else "logits"
    result = metrics.evaluate_fashion(output[key], output["targets"], sample_ids=output["sample_ids"], split="test")
    require(result.primary_metric_name == "macro_f1_primary" and list(result.primary_label_indices) == identity["primary_labels"],
            "Wrong primary test metric")
    f1 = float(result.metrics[result.primary_metric_name])
    require(math.isfinite(f1) and 0 <= f1 <= 1, "Invalid test Macro-F1")
    row = dict(primary_metric_name="macro_f1", authority_metric_name=result.primary_metric_name, primary_value=f1,
               metrics={"macro_f1": f1}, label_space_identity=result.label_space_identity, sample_count=len(output["sample_ids"]),
               representation=key, identity_sha256=output["identity_sha256"],
               branch_logits_sha256=state_hashes({k: output[k] for k in ("image_logits", "text_logits")}))
    io.write_torch(torch, pending / "predictions.pt", output)
    io.write_json(pending / "metrics.json", row)
    commit = dict(state="complete", files={n: io.sha(pending / n) for n in FILES},
                  sizes={n: (pending / n).stat().st_size for n in FILES})
    io.write_json(pending / "commit.json", commit)
    pending.rename(dest)
    io.sync_dir(dest.parent)
    return row, io.sha(dest / "commit.json")


def run(project, output):
    require(project == PROJECT and output == OUT and OUT.name == "d3_fashion_size_evaluation_v1", "Wrong evaluation namespace")
    with io.writer(output):
        import torch
        contract, contract_sha = freeze_contract(output)
        models, model_facts, final, metrics = load_models(torch, contract)
        io.ensure_json(output / "selected_models.json", dict(model_facts, contract_sha256=contract_sha))
        from input_contract import prepare
        resources = prepare(project, output)
        require(list(resources["conditions"]) == contract["conditions"]
                and list(resources["primary_labels"]) == contract["primary_labels"]
                and io.sha(output / "contract.json") == contract_sha, "Prepared evaluation inputs disagree with frozen contract")
        io.ensure_json(output / "input_preflight.json", resources["record"])
        root = output / "cells"
        io.directory(root)
        require(all(p.name in contract["conditions"] and p.is_dir() and not p.is_symlink() for p in root.iterdir()),
                "Unexpected condition in journal")
        commits = {}
        binding = io.sha(output / "selected_models.json")
        for condition in contract["conditions"]:
            condition_dir = root / condition
            io.directory(condition_dir)
            permitted = set(ARMS) | {"." + a + ".pending" for a in ARMS}
            require(all(p.name in permitted and p.is_dir() and not p.is_symlink() for p in condition_dir.iterdir()),
                    "Unexpected condition journal content")
            data = resources["load_condition"](condition)
            n = contract["test_count"]
            require(len(data["sample_ids"]) == len(set(data["sample_ids"])) == n and data["targets"].shape == (n,)
                    and data["targets"].dtype == torch.long and data["availability"].shape == (n, 2)
                    and data["availability"].dtype == torch.bool and bool(data["availability"].any(dim=1).all())
                    and data["image"].shape == (n, 2048) and data["text"].shape == (n, 768)
                    and data["image"].dtype == data["text"].dtype == torch.float32, "Condition tensors differ")
            branch_hashes = None
            for arm in ARMS:
                dest = condition_dir / arm
                require(dest.exists() or not (output / "evaluation_complete.json").exists(), "Completion marker with missing cell")
                identity = dict(dataset="fashion", split="test", seed=101, condition=condition, arm=arm,
                                checkpoint_sha256=contract["arms"][arm]["checkpoint_sha256"], contract_sha256=contract_sha,
                                producer_checkpoint_sha256=PRODUCER_SHA, temperature_sha256=contract["temperature_sha256"],
                                model_bindings_sha256=binding, input_binding=data["binding"],
                                execution_binding_sha256=resources["record"]["execution_binding_sha256"],
                                primary_labels=contract["primary_labels"], batch_size=256, sample_count=n)
                row, committed = complete_cell(torch, final, metrics, models[arm], data, arm, dest, identity)
                verify_model(torch, models[arm], model_facts["arms"][arm]["state_tensors"], "cuda:0")
                if branch_hashes is None:
                    branch_hashes = row["branch_logits_sha256"]
                require(row["branch_logits_sha256"] == branch_hashes, "Shared producer outputs differ across arms")
                commits[condition + "/" + arm] = committed
                print(f"Verified {len(commits)}/63: {condition}/{arm}", flush=True)
        require(len(commits) == 63 and io.sha(output / "contract.json") == contract_sha, "Incomplete or changed execution")
        io.ensure_json(output / "evaluation_complete.json", dict(state="complete", cells=63, commits_sha256=commits,
                       contract_sha256=contract_sha, model_bindings_sha256=binding, training_updates=0, calibration_refits=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
