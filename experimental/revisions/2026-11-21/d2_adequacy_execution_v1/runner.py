"""One validation-only writer for the 46 authorized epoch-75 continuations."""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

EXECUTION = Path("results/supervisor_revisions/2026-11-21/d2_adequacy_execution_v1")
PILOT = Path(__file__).resolve().parents[2] / "2026-11-20/d2_budget_sensitivity_pilot_v1/pilot_runner.py"
_spec = importlib.util.spec_from_file_location("accepted_d2_budget_pilot", PILOT)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)

STEPS = {"fashion": 350, "mmimdb": 171}
REUSED = {("fashion", 101, 0.), ("fashion", 101, .01), ("mmimdb", 101, 0.), ("mmimdb", 101, 1.)}
MAX_UPDATES = 599150
CAPS = (75, 100, 115, 125)
GRID = (.3, .4, .5, .6, .7)


def check_contract(arms, reuse):
    grid = {(ds, seed, coeff) for ds in STEPS for seed in (101, 211, 307, 401, 503)
            for coeff in (0., .01, .1, .3, 1.)}
    new = {(a["dataset"], a["seed"], a["alignment_lambda"]) for a in arms}
    old = {(a["dataset"], int(a["seed"]), float(a["coefficient"])) for a in reuse}
    if (len(arms) != 46 or new != grid - REUSED or len(reuse) != 4 or old != REUSED
            or any(len({a[k] for a in arms}) != 46 for k in ("arm_id", "child_context_id", "parent_sha256"))
            or any(not a["arm_id"] or a["arm_id"] in (".", "..") or Path(a["arm_id"]).name != a["arm_id"]
                   or a["steps_per_epoch"] != STEPS[a["dataset"]] for a in arms)
            or sum(50 * a["steps_per_epoch"] for a in arms) != MAX_UPDATES):
        raise ValueError("frozen roster, unique parents, or optimizer budget mismatch")


def atomic_json(path, value):
    # One exclusive process owns this namespace. Publish only fully fsynced files.
    if path.exists():
        if path.is_symlink() or pilot.read(path) != value:
            raise ValueError(f"immutable record differs: {path}")
        return
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    pilot.write_json(tmp, value)
    os.rename(tmp, path)
    pilot.sync_dir(path.parent)


def commit_epoch(dest, arm, identity_hash, epoch, previous):
    record = pilot.intent(arm, identity_hash, epoch, previous)
    if pilot.read(dest / "intent.json") != record or (dest / "commit.json").exists():
        raise ValueError("reservation mismatch or repeat commit")
    record["files"] = {name: pilot.sha(dest / name) for name in pilot.FILES}
    atomic_json(dest / "commit.json", record)
    return pilot.sha(dest / "commit.json")


def accounting(output, arms):
    """Charge every created epoch directory even after a process loss before intent/commit."""
    committed = 0
    pending = []
    by_arm = {}
    for arm in arms:
        counts = dict(committed_updates=0, reserved_updates_upper_bound=0)
        by_arm[arm["arm_id"]] = counts
        queue = output / "runs" / arm["arm_id"] / "epochs"
        if not queue.exists():
            continue
        for dest in sorted(queue.iterdir()):
            counts["reserved_updates_upper_bound"] += arm["steps_per_epoch"]
            if (dest / "commit.json").is_file():
                committed += arm["steps_per_epoch"]
                counts["committed_updates"] += arm["steps_per_epoch"]
            else:
                pending.append(dict(arm_id=arm["arm_id"], epoch=int(dest.name) if dest.name.isdigit() else dest.name,
                                    charged_upper_bound=arm["steps_per_epoch"]))
    return dict(committed_updates=committed, unresolved_reservations=pending, by_arm=by_arm,
                reserved_updates_upper_bound=committed + sum(r["charged_upper_bound"] for r in pending))


def required_capacity(sizes, remaining):
    projected = sum(sizes[ds] * count for ds, count in remaining.items())
    return projected + projected // 20 + 16 * 1024**2


def check_trace(trace, threshold, metric):
    if (tuple(r["threshold"] for r in trace) != GRID or
            any(not math.isfinite(r[key]) or not 0 <= r[key] <= 1 for r in trace for key in ("macro_f1","micro_f1"))):
        raise ValueError("threshold trace grid or values differ")
    best = max(trace, key=lambda r: r["macro_f1"])
    if (best["threshold"], best["macro_f1"]) != (threshold, metric):
        raise ValueError("threshold or metric differs from first maximum")


def check_membership(bundle, ids, targets):
    if tuple(ids) != tuple(bundle["validation_ids"]) or len(set(ids)) != len(ids):
        raise ValueError("validation ID order differs")
    if list(targets) != [bundle["targets"]["validation"][i] for i in ids]:
        raise ValueError("validation targets differ")


def validation(sweep, runtime, model, criterion, bundle, device):
    torch = runtime["torch"]
    metric, threshold, logits, targets, evaluated = sweep.Q.ORIGINAL._validate(model, bundle, device=device, runtime=runtime)
    ids = tuple(row.sample_id for row in evaluated.per_sample)
    check_membership(bundle, ids, targets)
    if not math.isfinite(metric) or not torch.isfinite(logits).all().item() or logits.size(0) != len(ids):
        raise ValueError("nonfinite or incomplete validation")
    trace = []
    multilabel = bundle["dataset"] == "mmimdb"
    if multilabel:
        selected = runtime["select_global_multilabel_threshold"](
            targets, logits.numpy(), GRID, split="validation", label_space_identity=runtime["MMIMDB_MODELING_LABEL_SPACE_IDENTITY"])
        trace = [dict(threshold=r.threshold, macro_f1=r.macro_f1, micro_f1=r.micro_f1) for r in selected.validation_trace]
        check_trace(trace, threshold, metric)
    elif threshold is not None:
        raise ValueError("unexpected Fashion validation threshold")
    # Full validation mean, reduced across all rows (and all 23 labels for BCE).
    validation_loss = criterion(logits, torch.as_tensor(targets, dtype=torch.float32 if multilabel else torch.int64)).item()
    if not math.isfinite(validation_loss):
        raise ValueError("nonfinite validation task loss")
    return dict(sample_ids=ids, targets=targets, logits=logits, validation_task_loss=validation_loss,
                validation_threshold_trace=trace, validation_macro_f1=metric, threshold=threshold)


def checkpoint_reference(arm, epoch, root):
    if epoch < 75:
        if epoch != arm["prefix_best_epoch"]:
            raise ValueError("reference outside inventoried pre-fork selection")
        path, sha = arm["exact_prefix_weight_path"], arm["exact_prefix_weight_sha256"]
        if bool(path) != bool(sha):
            raise ValueError("incomplete prefix weight binding")
        if path:
            return dict(scope="prefix", path=path, sha256=sha, completed_epoch=epoch)
    return pilot.checkpoint_reference(arm, epoch, root)


def cap_result(arm, history, root):
    best, last = pilot.best_row(history), history[-1]
    if last["completed_epoch"] not in CAPS:
        raise ValueError("unsupported comparison cap")
    return dict(best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
                selected_threshold=best["validation_threshold"], selected_checkpoint=checkpoint_reference(arm,best["completed_epoch"],root),
                last_epoch=last["completed_epoch"], last_validation_macro_f1=last["validation_macro_f1"],
                last_threshold=last["validation_threshold"], last_checkpoint=checkpoint_reference(arm,last["completed_epoch"],root))


def prepare_arm(project, output, arm, binding, parent):
    root = output / "runs" / arm["arm_id"]
    pilot.directory(root)
    pilot.check_parent(arm, parent, pilot.read(project / arm["history_path"]))
    prefix = parent["history"]
    if (parent["best_epoch"], parent["best_validation_macro_f1"], parent["best_threshold"]) != (
            arm["prefix_best_epoch"],arm["prefix_best_score"],arm["prefix_best_threshold"]):
        raise ValueError("prefix winner differs from frozen inventory")
    atomic_json(root / "prefix_history.json", prefix)
    identity = dict(schema="d2_adequacy_identity_v1", context_id=arm["child_context_id"], arm=arm,
                    parent_context_identity=parent["context_identity"], parent_scheduler_state=parent["scheduler_state"],
                    prefix_history_sha256=pilot.sha(root/"prefix_history.json"), execution_binding_sha256=binding,
                    contract_sha256=pilot.sha(output/"contract.json"), runner_sha256=pilot.sha(Path(__file__)),
                    pilot_runner_sha256=pilot.sha(PILOT), held_out_test_accessed=False)
    atomic_json(root / "identity.json", identity)
    identity_hash = pilot.sha(root/"identity.json")
    rows, anchor = pilot.scan_journal(root, arm, identity_hash)
    if (root/"result.json").exists() and len(rows) != 50:
        raise ValueError("complete marker without full journal")
    return root, identity, identity_hash, prefix + rows, anchor


def run_arm(project, sweep, runtime, arm, bundle, parent, prepared, active, sizes, remaining):
    root, identity, identity_hash, history, anchor = prepared
    torch = runtime["torch"]
    completed = history[-1]["completed_epoch"]
    saved = parent
    if completed > 75:
        saved = torch.load(root/f"epochs/{completed:03d}/checkpoint.pt",map_location="cpu",weights_only=False)
        if saved["context_identity"] != identity:
            raise ValueError("foreign resumed checkpoint")
    device = torch.device("cuda:0")
    # Historical constructor initialization is completely overwritten; pilot.load_state restores this arm's tensors,
    # AdamW counters and RNG after model construction and before any model execution.
    model, optimizer, criterion, batches = pilot.load_state(project,runtime,sweep,arm,bundle,saved,device,history)
    def before_step(opt, args, kwargs):
        active["attempts_this_epoch"] += 1
        if active["attempts_this_epoch"] > arm["steps_per_epoch"]:
            raise ValueError("attempt exceeds epoch reservation")
    hook = optimizer.register_step_pre_hook(before_step)
    caps = {}
    for cap in CAPS:
        if cap <= completed:
            caps[str(cap)] = cap_result(arm, history[:cap+1], root)
            atomic_json(root/f"cap_{cap:03d}.json",caps[str(cap)])
    for epoch in range(completed+1,126):
        free = shutil.disk_usage(root).free
        required = required_capacity(sizes, remaining)
        if free < required:
            raise ValueError(f"capacity before next epoch: {free} available; {required} required")
        before = optimizer.param_groups[0]["lr"]
        dest = pilot.begin_epoch(root,arm,identity_hash,epoch,anchor)
        active.update(arm_id=arm["arm_id"], epoch=epoch, attempts_this_epoch=0)
        started = time.monotonic()
        row = pilot.train_epoch(sweep,runtime,arm,bundle,model,optimizer,criterion,batches,device)
        if active["attempts_this_epoch"] != row["optimizer_updates"] or row["optimizer_updates"] != arm["steps_per_epoch"]:
            raise ValueError("attempt counter, actual updates and reservation disagree")
        pilot.check_steps(optimizer.state_dict(), epoch*arm["steps_per_epoch"])
        after = pilot.tail_lr(epoch)
        optimizer.param_groups[0]["lr"] = after
        val = validation(sweep,runtime,model,criterion,bundle,device)
        row.update(completed_epoch=epoch,learning_rate_before_epoch=before,learning_rate_after_epoch=after,
                   validation_sample_count=len(val["sample_ids"]),validation_macro_f1=val["validation_macro_f1"],
                   validation_threshold=val["threshold"],validation_task_loss=val["validation_task_loss"],
                   validation_threshold_trace=val["validation_threshold_trace"],
                   validation_improved=val["validation_macro_f1"] > pilot.best_row(history)["validation_macro_f1"],
                   attempted_optimizer_updates=active["attempts_this_epoch"],elapsed_seconds=time.monotonic()-started)
        history.append(row)
        best = pilot.best_row(history)
        pilot.write_json(dest/"row.json",row)
        pilot.write_torch(torch,dest/"validation.pt",dict(val,schema={"name":"d2_adequacy_validation_logits","version":1},
                          context_id=arm["child_context_id"],completed_epoch=epoch,held_out_test_accessed=False))
        pilot.write_torch(torch,dest/"checkpoint.pt",dict(
            schema={"name":"d2_adequacy_checkpoint","version":1}, context_identity=identity, completed_epoch=epoch,
            best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
            best_threshold=best["validation_threshold"], model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
            scheduler_state={"name":"stretched_cosine_tail_v1","last_epoch":epoch,"_last_lr":[after]},
            rng_state=sweep.Q.ORIGINAL._rng_state(runtime), history=history, held_out_test_accessed=False))
        anchor = commit_epoch(dest,arm,identity_hash,epoch,anchor)
        active.clear()
        ds = arm["dataset"]
        remaining[ds] -= 1
        sizes[ds] = max(sizes[ds], sum((dest/name).stat().st_size for name in (*pilot.FILES, "commit.json")))
        if epoch in CAPS:
            caps[str(epoch)] = cap_result(arm,history,root)
            atomic_json(root/f"cap_{epoch:03d}.json",caps[str(epoch)])
        print(f"{arm['arm_id']} epoch {epoch}/125 committed, {row['optimizer_updates']} updates, "
              f"{time.monotonic()-started:.1f}s",flush=True)
    hook.remove()
    result = dict(context_id=arm["child_context_id"], dataset=arm["dataset"],alignment_lambda=arm["alignment_lambda"],
                  seed=arm["seed"],state="complete",completed_epoch=125,optimizer_updates=50*arm["steps_per_epoch"],
                  attempted_optimizer_updates=50*arm["steps_per_epoch"],caps=caps,**caps["125"],
                  last_commit_sha256=anchor,context_identity_sha256=identity_hash,held_out_test_accessed=False)
    atomic_json(root/"result.json",result)
    return pilot.sha(root/"result.json")


def run(project, output):
    from gate import prepare
    if output != (project/EXECUTION).resolve():
        raise ValueError("incorrect qualification output namespace")
    with pilot.writer(output):
        ledger = output/"recovery_ledger"
        pilot.directory(ledger)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:12]
        atomic_json(ledger/f"{run_id}.start.json",dict(state="started",started_utc=datetime.now(timezone.utc).isoformat(),
                                                      optimizer_update_ceiling=MAX_UPDATES))
        arms = []
        active = {}
        exit_record = dict(state="stopped",held_out_test_accessed=False)
        try:
            contract,sweep,runtime,bundles,parents,preflight = prepare(project,output)
            if preflight["status"] != "PASS" or not preflight["execution_binding_sha256"]:
                raise ValueError("actual-state preflight must pass")
            binding = preflight["execution_binding_sha256"]
            arms = contract["arms"]
            check_contract(arms,contract["reuse"])
            if set(parents) != {a["arm_id"] for a in arms}:
                raise ValueError("actual-state preflight parent inventory differs")
            schedule = contract["schedule"]
            if (schedule["updates"] != MAX_UPDATES or (schedule["fork_epoch"],schedule["first_epoch"],
                    schedule["last_epoch"],schedule["epochs_per_arm"]) != (75,76,125,50) or any(
                    not math.isclose(schedule["post_epoch_lr"][str(e)],pilot.tail_lr(e),rel_tol=1e-14,abs_tol=1e-20)
                    for e in range(75,126))):
                raise ValueError("frozen schedule differs from training schedule")
            pilot.directory(output/"runs")
            if {p.name for p in (output/"runs").iterdir()} - {a["arm_id"] for a in arms}:
                raise ValueError("unexpected run in qualification namespace")
            prepared = {a["arm_id"]:prepare_arm(project,output,a,binding,parents[a["arm_id"]]) for a in arms}
            sizes = dict(preflight["capacity"]["per_dataset_max_pilot_epoch_bytes"])
            remaining = {ds:0 for ds in STEPS}
            for arm in arms:
                root, _, _, history, _ = prepared[arm["arm_id"]]
                completed = history[-1]["completed_epoch"]
                ds = arm["dataset"]
                remaining[ds] += 125 - completed
                if completed > 75:
                    last_epoch = root/f"epochs/{completed:03d}"
                    sizes[ds] = max(sizes[ds],sum((last_epoch/name).stat().st_size for name in (*pilot.FILES,"commit.json")))
            if (output/"training_complete.json").exists() and any(len(p[3])!=126 for p in prepared.values()):
                raise ValueError("completion record disagrees with journals")
            print(f"READY 46 parents; four immutable pilot reuses; actual-state binding {binding}",flush=True)
            hashes = {}
            for arm in arms:
                aid = arm["arm_id"]
                hashes[aid] = run_arm(project,sweep,runtime,arm,bundles[arm["dataset"]],parents[aid],
                                      prepared[aid],active,sizes,remaining)
            spend = accounting(output,arms)
            if spend["committed_updates"] != MAX_UPDATES or spend["reserved_updates_upper_bound"] != MAX_UPDATES:
                raise ValueError("update accounting differs at completion")
            atomic_json(output/"training_complete.json",dict(
                state="complete",optimizer_updates=MAX_UPDATES,attempted_optimizer_updates=MAX_UPDATES,
                new_continuations=46,reused_continuations=4,new_epochs=2300,result_sha256=hashes,
                execution_binding_sha256=binding,held_out_test_accessed=False))
            exit_record["state"] = "complete"
        except BaseException as exc:
            exit_record.update(error_type=type(exc).__name__,error=str(exc), last_active_attempt=dict(active))
            raise
        finally:
            # Covers handled failures. After abrupt death the durable start, lock and epoch intents survive.
            # No uncertain epoch can enter another train_epoch call; its whole reservation stays charged.
            exit_record.update(ended_utc=datetime.now(timezone.utc).isoformat(),optimizer_update_ceiling=MAX_UPDATES,
                               accounting=accounting(output,arms) if arms else None)
            atomic_json(ledger/f"{run_id}.exit.json",exit_record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(),args.output_root.resolve())
