"""Bounded epoch-75 forks of the four manager-approved seed-101 D2 arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


PILOT = Path("results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1")
ARMS = {("fashion", 0.0): 350, ("fashion", 0.01): 350, ("mmimdb", 0.0): 171, ("mmimdb", 1.0): 171}
MAX_UPDATES = 52100
FILES = ("intent.json", "row.json", "checkpoint.pt", "validation.pt")


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def directory(path):
    if not path.exists():
        path.mkdir()
        sync_dir(path.parent)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"unexpected pilot directory: {path}")


def write_json(path, value):
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)


def ensure_json(path, value):
    if path.exists():
        if path.is_symlink() or read(path) != value:
            raise ValueError(f"immutable record differs: {path}")
    else:
        write_json(path, value)


def write_torch(torch, path, value):
    with path.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)


@contextmanager
def writer(output):
    path = output / "pilot.writer.lock"
    boot = Path("/proc/sys/kernel/random/boot_id")
    owner = {"pid": os.getpid(), "host": socket.gethostname(), "nonce": uuid.uuid4().hex,
             "boot_id": boot.read_text().strip() if boot.exists() else None,
             "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(path, owner)
    try:
        yield
    finally:
        if read(path) != owner:
            raise RuntimeError("writer lock ownership changed")
        path.unlink()
        sync_dir(output)


def tail_lr(completed):
    if not 75 <= completed <= 125:
        raise ValueError(f"completed epoch outside authorized schedule: {completed}")
    phase = 75 + (completed - 75) / 2
    return 0.0001 * (1 + math.cos(math.pi * phase / 100)) / 2


def best_row(history):
    return max(history, key=lambda r: r["validation_macro_f1"])


def check_selected(saved, history):
    selected = best_row(history)
    if (saved["best_epoch"], saved["best_validation_macro_f1"], saved["best_threshold"]) != (
        selected["completed_epoch"], selected["validation_macro_f1"], selected["validation_threshold"]
    ):
        raise ValueError("checkpoint selection differs from first validation maximum")


def check_parent(arm, parent, archive):
    if (parent["completed_epoch"] != 75 or parent["held_out_test_accessed"] is not False
            or parent["context_identity"]["context"]["context_id"] != arm["source_context"]):
        raise ValueError("wrong physical parent")
    prefix = parent["history"]
    if (prefix != archive[:76] or [r["completed_epoch"] for r in prefix] != list(range(76))
            or not all(math.isfinite(r["validation_macro_f1"]) for r in prefix)):
        raise ValueError("parent history prefix differs from archive")
    check_selected(parent, prefix)


def check_contract(arms):
    if (len(arms) != 4 or len({a["child_context_id"] for a in arms}) != 4
            or len({a["arm_id"] for a in arms}) != 4 or len({a["parent_sha256"] for a in arms}) != 4
            or {(a["dataset"], a["alignment_lambda"]): a["steps_per_epoch"] for a in arms} != ARMS
            or sum(50 * a["steps_per_epoch"] for a in arms) != MAX_UPDATES):
        raise ValueError("only the fixed four-arm budget is authorized")
    for arm in arms:
        if (arm["seed"] != 101 or not arm["arm_id"] or arm["arm_id"] in (".", "..")
                or Path(arm["arm_id"]).name != arm["arm_id"]):
            raise ValueError("invalid fixed pilot arm")


def intent(arm, identity_hash, e, previous):
    if not 76 <= e <= 125:
        raise ValueError("epoch outside authorized spend")
    return dict(context_id=arm["child_context_id"], completed_epoch=e, identity_sha256=identity_hash,
                parent_sha256=arm["parent_sha256"], previous_commit_sha256=previous,
                reserved_optimizer_updates=arm["steps_per_epoch"])


def begin_epoch(root, arm, identity_hash, e, previous):
    reservation = intent(arm, identity_hash, e, previous)
    directory(root / "epochs")
    dest = root / "epochs" / f"{e:03d}"
    dest.mkdir(exist_ok=False)
    sync_dir(dest.parent)
    write_json(dest / "intent.json", reservation)
    return dest


def commit_epoch(dest, arm, identity_hash, e, previous):
    reservation = intent(arm, identity_hash, e, previous)
    if read(dest / "intent.json") != reservation:
        raise ValueError("update reservation mismatch")
    record = dict(reservation, files={name: sha(dest / name) for name in FILES})
    write_json(dest / "commit.json", record)
    return sha(dest / "commit.json")


def scan_journal(root, arm, identity_hash):
    rows = []
    anchor = arm["parent_sha256"]
    journal = root / "epochs"
    entries = sorted(journal.iterdir()) if journal.is_dir() else []
    for e, dest in enumerate(entries, 76):
        if dest.name != f"{e:03d}" or dest.is_symlink() or not dest.is_dir():
            raise ValueError("epoch journal is not contiguous")
        if not (dest / "commit.json").is_file():
            raise ValueError(f"uncommitted epoch {dest}; updates might have occurred; replay prohibited")
        if ({p.name for p in dest.iterdir()} != set(FILES) | {"commit.json"}
                or any(p.is_symlink() or not p.is_file() for p in dest.iterdir())):
            raise ValueError(f"epoch files differ: {dest}")
        reservation = intent(arm, identity_hash, e, anchor)
        expected = dict(reservation, files={name: sha(dest / name) for name in FILES})
        if read(dest / "intent.json") != reservation or read(dest / "commit.json") != expected:
            raise ValueError(f"journal integrity failure: {dest}")
        row = read(dest / "row.json")
        if row["completed_epoch"] != e or row["optimizer_updates"] != arm["steps_per_epoch"]:
            raise ValueError(f"journal update count mismatch: {dest}")
        rows.append(row)
        anchor = sha(dest / "commit.json")
    return rows, anchor


def checkpoint_reference(arm, epoch, root=None):
    if epoch < 75:
        return dict(scope="unavailable", path=None, sha256=None, completed_epoch=epoch)
    if epoch == 75:
        return dict(scope="parent", path=arm["parent_path"], sha256=arm["parent_sha256"], completed_epoch=epoch)
    rel = f"epochs/{epoch:03d}/checkpoint.pt"
    return dict(scope="arm", path=rel, sha256=sha(root / rel), completed_epoch=epoch)


def check_steps(optimizer_state, expected):
    group, = optimizer_state["param_groups"]
    states = optimizer_state["state"]
    if (set(states) != set(group["params"]) or not states
            or any(float(s["step"]) != expected for s in states.values())):
        raise ValueError(f"AdamW update counters differ from {expected}")


def validate_batches(original, arm, bundle):
    ids = bundle["head_ids"]
    batches = original.fixed_batches(ids, batch_size=64)
    tail = 62 if arm["dataset"] == "fashion" else 7
    if (len(batches) != arm["steps_per_epoch"] or [len(b) for b in batches] != [64] * (len(batches) - 1) + [tail]
            or tuple(i for b in batches for i in b) != tuple(ids)):
        raise ValueError("training order, fixed batches or tail differ from parent")
    return batches


def train_epoch(sweep, runtime, arm, bundle, model, optimizer, criterion, batches, device):
    model.train(True)
    original = sweep.Q.ORIGINAL
    task_sum = total_sum = raw_sum = weighted_sum = 0.0
    raws = []
    coefficient = arm["alignment_lambda"]
    for ids in batches:
        image, text, available, targets = original._batch(bundle, ids, split="train", device=device, runtime=runtime)
        optimizer.zero_grad(set_to_none=True)
        out = model(image, text, availability_mask=available)
        task = criterion(out.logits, targets)
        if coefficient == 0:
            total, evidence = sweep.Q.compute_real_lambda_zero_objective(task, out.z_image, out.z_text)
            raw = evidence["auxiliary_loss"]
        else:
            total, _, raw = sweep.weighted_objective(task, out.z_image, out.z_text, coefficient)
        task_value, total_value = float(task.detach().cpu()), float(total.detach().cpu())
        if not all(map(math.isfinite, (task_value, total_value, raw))):
            raise ValueError("nonfinite batch objective")
        total.backward()
        optimizer.step()
        n = len(ids)
        task_sum += task_value * n
        total_sum += total_value * n
        raw_sum += raw * n
        weighted_sum += (coefficient * raw) * n
        raws.append(raw)
    samples = len(bundle["head_ids"])
    return dict(optimizer_updates=len(batches), training_sample_count=samples,
                total_training_loss=total_sum / samples, task_training_loss=task_sum / samples,
                raw_alignment_loss_mean=sum(raws) / len(raws),
                weighted_alignment_loss_mean=sum(coefficient * r for r in raws) / len(raws),
                raw_alignment_loss_sample_weighted_mean=raw_sum / samples,
                weighted_alignment_loss_sample_weighted_mean=weighted_sum / samples,
                raw_alignment_loss_min=min(raws), raw_alignment_loss_max=max(raws),
                real_loss_called=True, alignment_loss_calls=len(raws), alignment_pair_count_total=samples,
                full_batch_calls=len(batches) - 1, tail_batch_calls=1, tail_pair_count=len(batches[-1]))


def load_state(project, runtime, sweep, arm, bundle, saved, device, history):
    original = sweep.Q.ORIGINAL
    torch = runtime["torch"]
    completed = history[-1]["completed_epoch"]
    if (saved["history"] != history or saved["completed_epoch"] != completed
            or saved["held_out_test_accessed"] is not False):
        raise ValueError("checkpoint and journal history disagree")
    check_selected(saved, history)
    check_steps(saved["optimizer_state"], completed * arm["steps_per_epoch"])
    model = original._model(project, arm["dataset"], runtime).to(device)
    model.load_state_dict(saved["model_state"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.01, amsgrad=False)
    optimizer.load_state_dict(saved["optimizer_state"])
    group, = optimizer.param_groups
    if (not math.isclose(group["lr"], tail_lr(completed), rel_tol=1e-12, abs_tol=1e-18)
            or group["lr"] != history[-1]["learning_rate_after_epoch"]
            or group["lr"] != saved["scheduler_state"]["_last_lr"][0]
            or saved["scheduler_state"]["last_epoch"] != completed):
        raise ValueError("checkpoint LR differs from child schedule")
    criterion = torch.nn.BCEWithLogitsLoss() if arm["dataset"] == "mmimdb" else torch.nn.CrossEntropyLoss()
    batches = validate_batches(original, arm, bundle)
    original._restore_rng_state(saved["rng_state"], runtime)
    return model, optimizer, criterion, batches


def prepare_arm(project, output, arm, gate_binding, parent):
    root = output / "runs" / arm["arm_id"]
    directory(root)
    check_parent(arm, parent, read(project / arm["history_path"]))
    prefix_file = root / "prefix_history.json"
    ensure_json(prefix_file, parent["history"])
    identity = dict(schema="d2_pilot_identity_v1", context_id=arm["child_context_id"], arm=arm,
                    parent_context_identity=parent["context_identity"], parent_scheduler_state=parent["scheduler_state"],
                    prefix_history_sha256=sha(prefix_file), execution_binding_sha256=gate_binding,
                    contract_sha256=sha(output / "contract.json"), runner_sha256=sha(Path(__file__)),
                    held_out_test_accessed=False)
    identity_path = root / "identity.json"
    ensure_json(identity_path, identity)
    identity_hash = sha(identity_path)
    rows, anchor = scan_journal(root, arm, identity_hash)
    if (root / "result.json").exists() and len(rows) != 50:
        raise ValueError("completed arm contains a partial journal")
    return root, identity, identity_hash, parent["history"] + rows, anchor


def run_arm(project, sweep, runtime, arm, bundle, parent, prepared):
    torch = runtime["torch"]
    root, identity, identity_hash, history, anchor = prepared
    completed = history[-1]["completed_epoch"]
    saved = parent
    if completed > 75:
        saved = torch.load(root / f"epochs/{completed:03d}/checkpoint.pt", map_location="cpu", weights_only=False)
        if saved["context_identity"] != identity:
            raise ValueError("resumed child belongs to a different arm or execution")
    device = torch.device("cuda:0")
    model, optimizer, criterion, batches = load_state(project, runtime, sweep, arm, bundle, saved, device, history)
    for e in range(completed + 1, 126):
        before = optimizer.param_groups[0]["lr"]
        dest = begin_epoch(root, arm, identity_hash, e, anchor)
        start = time.monotonic()
        row = train_epoch(sweep, runtime, arm, bundle, model, optimizer, criterion, batches, device)
        check_steps(optimizer.state_dict(), e * arm["steps_per_epoch"])
        after = tail_lr(e)
        optimizer.param_groups[0]["lr"] = after
        metric, threshold, logits, targets, _ = sweep.Q.ORIGINAL._validate(model, bundle, device=device, runtime=runtime)
        if not math.isfinite(metric) or not torch.isfinite(logits).all().item():
            raise ValueError("nonfinite outer-validation output")
        row.update(completed_epoch=e, learning_rate_before_epoch=before, learning_rate_after_epoch=after,
                   validation_sample_count=len(bundle["validation_ids"]), validation_macro_f1=metric,
                   validation_threshold=threshold, validation_improved=metric > best_row(history)["validation_macro_f1"],
                   elapsed_seconds=time.monotonic() - start)
        history.append(row)
        best = best_row(history)
        write_json(dest / "row.json", row)
        write_torch(torch, dest / "validation.pt", dict(
            schema={"name": "d2_pilot_validation_logits", "version": 1}, context_id=arm["child_context_id"],
            completed_epoch=e, validation_macro_f1=metric, threshold=threshold, sample_ids=tuple(bundle["validation_ids"]),
            targets=targets, logits=logits, held_out_test_accessed=False))
        write_torch(torch, dest / "checkpoint.pt", dict(
            schema={"name": "d2_pilot_checkpoint", "version": 1}, context_identity=identity, completed_epoch=e,
            best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
            best_threshold=best["validation_threshold"], model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
            scheduler_state={"name": "stretched_cosine_tail_v1", "last_epoch": e, "_last_lr": [after]},
            rng_state=sweep.Q.ORIGINAL._rng_state(runtime), history=history, held_out_test_accessed=False))
        anchor = commit_epoch(dest, arm, identity_hash, e, anchor)
        print(f"{arm['arm_id']} epoch {e}/125 committed, {row['optimizer_updates']} updates, "
              f"{time.monotonic() - start:.1f}s", flush=True)
    best, last = best_row(history), history[-1]
    result = dict(context_id=arm["child_context_id"], dataset=arm["dataset"], alignment_lambda=arm["alignment_lambda"],
                  seed=101, state="complete", completed_epoch=125, optimizer_updates=50 * arm["steps_per_epoch"],
                  best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
                  selected_threshold=best["validation_threshold"], last_validation_macro_f1=last["validation_macro_f1"],
                  last_threshold=last["validation_threshold"], selected_checkpoint=checkpoint_reference(arm, best["completed_epoch"], root),
                  last_checkpoint=checkpoint_reference(arm, 125, root), last_commit_sha256=anchor,
                  context_identity_sha256=identity_hash, held_out_test_accessed=False)
    ensure_json(root / "result.json", result)
    return sha(root / "result.json")


def run(project, output):
    from pilot_gate import prepare

    if output != (project / PILOT).resolve():
        raise ValueError("output must be the designated pilot namespace")
    with writer(output):
        contract, sweep, runtime, bundles, parents, preflight = prepare(project, output)
        if preflight["status"] != "PASS" or not preflight["execution_binding_sha256"]:
            raise ValueError("four-parent execution gate required")
        arms = contract["arms"]
        check_contract(arms)
        schedule = contract["schedule"]
        if (schedule["updates"] != MAX_UPDATES or (schedule["fork_epoch"], schedule["first_epoch"],
                schedule["last_epoch"], schedule["epochs_per_arm"]) != (75, 76, 125, 50)
                or any(not math.isclose(schedule["post_epoch_lr"][str(e)], tail_lr(e), rel_tol=1e-14, abs_tol=1e-20)
                       for e in range(75, 126))):
            raise ValueError("frozen schedule differs from training schedule")
        directory(output / "runs")
        if {d.name for d in (output / "runs").iterdir()} - {a["arm_id"] for a in arms}:
            raise ValueError("unexpected arm in the pilot output")
        prepared = {a["arm_id"]: prepare_arm(project, output, a, preflight["execution_binding_sha256"], parents[a["arm_id"]])
                    for a in arms}
        if (output / "training_complete.json").exists() and any(len(p[3]) != 126 for p in prepared.values()):
            raise ValueError("completion record and journals disagree")
        print(f"READY four parents, fixed schedule, journals and budget verified; "
              f"binding {preflight['execution_binding_sha256']}", flush=True)
        hashes = {}
        for arm in arms:
            aid = arm["arm_id"]
            hashes[aid] = run_arm(project, sweep, runtime, arm, bundles[arm["dataset"]], parents[aid], prepared[aid])
        ensure_json(output / "training_complete.json", dict(
            state="complete", optimizer_updates=MAX_UPDATES, result_sha256=hashes, held_out_test_accessed=False,
            execution_binding_sha256=preflight["execution_binding_sha256"]))
    print("Four pilot arms complete; stopped at 52100 optimizer updates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
