"""One fresh seed-17 D1 Fashion text run with a 75-epoch cosine horizon."""
import argparse
import hashlib
import importlib.util
import math
import random
import sys
import time
from pathlib import Path


NAMESPACE = Path("results/supervisor_revisions/2026-11-20/d1_text_budget_diagnostic_v1")
sys.dont_write_bytecode = True
SOURCE = Path(__file__).resolve().parent.parent / "d2_budget_sensitivity_pilot_v1/pilot_runner.py"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != "051a87da2198ed1b1db1b8351707e1b0dfb6532a237c0a15100daabb5513df84":
    raise ValueError("accepted immutable journal source differs")
spec = importlib.util.spec_from_file_location("accepted_pilot_io", SOURCE)
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)

CAP = 75
STEPS = 350
SAMPLES = 22_398
VALIDATION = 8_889
LR = 0.001
FILES = io.FILES


def intent(identity, identity_hash, epoch, previous):
    if not 1 <= epoch <= CAP:
        raise ValueError("epoch outside authorized spend")
    return dict(context_id=identity["context_id"], completed_epoch=epoch,
                identity_sha256=identity_hash, previous_commit_sha256=previous,
                reserved_optimizer_updates=STEPS)


def begin(root, reservation):
    dest = root / "epochs" / f"{reservation['completed_epoch']:03d}"
    dest.mkdir()
    io.sync_dir(dest.parent)
    io.write_json(dest / "intent.json", reservation)
    return dest


def commit_record(dest, reservation):
    if io.read(dest / "intent.json") != reservation:
        raise ValueError("epoch reservation mismatch")
    return dict(reservation, files={name: io.sha(dest / name) for name in FILES})


def scan(root, identity, identity_hash):
    rows = []
    anchor = identity_hash
    for epoch, dest in enumerate(sorted((root / "epochs").iterdir()), 1):
        if dest.name != f"{epoch:03d}" or dest.is_symlink() or not dest.is_dir():
            raise ValueError("noncontiguous epoch journal")
        if not (dest / "commit.json").is_file():
            raise ValueError(f"uncommitted epoch at {dest}; ambiguous spend prohibits replay")
        contents = list(dest.iterdir())
        if ({p.name for p in contents} != set(FILES) | {"commit.json"}
                or any(p.is_symlink() or not p.is_file() for p in contents)):
            raise ValueError("unexpected epoch contents")
        expected = intent(identity, identity_hash, epoch, anchor)
        if io.read(dest / "commit.json") != commit_record(dest, expected):
            raise ValueError("epoch commit integrity failure")
        row = io.read(dest / "row.json")
        if row["completed_epoch"] != epoch or row["optimizer_updates"] != STEPS:
            raise ValueError("epoch update count mismatch")
        rows.append(row)
        anchor = io.sha(dest / "commit.json")
    return rows, anchor


def ordered_batches(train_ids):
    batches = tuple(train_ids[i:i + 64] for i in range(0, len(train_ids), 64))
    if (len(train_ids) != SAMPLES or len(set(train_ids)) != SAMPLES
            or len(batches) != STEPS or len(batches[-1]) != 62):
        raise ValueError("ordered head-fit membership and budget mismatch")
    return batches


def check_schedule(optimizer, scheduler, completed):
    expected = LR * (1 + math.cos(math.pi * completed / CAP)) / 2
    group, = optimizer.param_groups
    if (scheduler.last_epoch != completed or scheduler.T_max != CAP or scheduler.eta_min != 0.
            or scheduler.base_lrs != [LR] or scheduler.get_last_lr() != [group["lr"]]
            or not math.isclose(group["lr"], expected, rel_tol=1e-12, abs_tol=1e-18)):
        raise ValueError("optimizer and scheduler do not match authorized cosine phase")


def model_digests(model):
    return {name: hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, tensor in model.state_dict().items()}


def fresh(project, row, d1, bundle, runtime, device, expected_digests):
    # Match the accepted D1 constructor and the subsequent run_context seeding order.
    torch = runtime["torch"]
    model = d1._build_model(project, row, bundle, runtime)
    if model_digests(model) != expected_digests:
        raise ValueError("fresh initialization differs from verified seed-17 model")
    model = model.to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()), lr=LR, weight_decay=0.01,
                                  betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CAP, eta_min=0.)
    random.seed(17)
    runtime["np"].random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    check_schedule(optimizer, scheduler, 0)
    return model, optimizer, scheduler


def restore(root, identity, history, d1, runtime, model, optimizer, scheduler):
    epoch = len(history)
    saved = runtime["torch"].load(root / f"epochs/{epoch:03d}/checkpoint.pt",
                                  map_location="cpu", weights_only=False)
    best = io.best_row(history)
    if (saved["context_identity"] != identity or saved["completed_epoch"] != epoch
            or saved["history"] != history or saved["held_out_test_accessed"] is not False
            or saved["batch_order_sha256"] != identity["training_order_sha256"]
            or saved["best_epoch"] != best["completed_epoch"]
            or saved["best_validation_macro_f1"] != best["validation_macro_f1"]):
        raise ValueError("checkpoint and journal differ")
    io.check_steps(saved["optimizer_state"], epoch * STEPS)
    model.load_state_dict(saved["model_state"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state"])
    scheduler.load_state_dict(saved["scheduler_state"])
    check_schedule(optimizer, scheduler, epoch)
    d1._restore_rng_state(saved["rng_state"], runtime)


def train_epoch(d1, runtime, bundle, device, model, optimizer, criterion, batches):
    model.train(True)
    total_loss = 0.
    for ids in batches:
        image, text, mask, targets = d1._batch(bundle, ids, split="train", device=device, runtime=runtime)
        optimizer.zero_grad(set_to_none=True)
        logits = d1._forward_logits(model, "text_unimodal", image, text, mask)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * len(ids)
    return total_loss / SAMPLES


def run(project, output):
    if output != project / NAMESPACE or output != Path(__file__).resolve().parent:
        raise ValueError("production output must be the designated diagnostic namespace")
    from gate import prepare

    with io.writer(output):
        row, d1, runtime, bundle, gate = prepare(project, output)
        if (gate["status"] != "PASS" or not gate["execution_binding_sha256"]
                or (row["family"], row["seed"], row["learning_rate"], row["epoch_cap"]) !=
                   ("text_unimodal", 17, LR, CAP)):
            raise ValueError("diagnostic execution binding required")
        torch = runtime["torch"]
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
            raise ValueError("this run requires the accepted T4 runtime")
        device = torch.device("cuda:0")
        train_ids = d1._role_ids(row, bundle)
        batches = ordered_batches(train_ids)
        val_ids = tuple(bundle["caches"]["image"]["validation"].sample_ids)
        if (len(val_ids) != VALIDATION or len(set(val_ids)) != VALIDATION
                or val_ids != tuple(bundle["caches"]["text"]["validation"].sample_ids)
                or val_ids != tuple(bundle["targets"]["validation"])):
            raise ValueError("ordered validation membership mismatch")
        targets = torch.tensor([bundle["targets"]["validation"][i] for i in val_ids], dtype=torch.int64)
        model, optimizer, scheduler = fresh(project, row, d1, bundle, runtime, device, gate["initial_state_tensors"])
        criterion = torch.nn.CrossEntropyLoss()
        identity = dict(context_id=row["context_id"], context=row,
                        execution_binding_sha256=gate["execution_binding_sha256"],
                        contract_sha256=io.sha(output / "contract.json"),
                        runner_sha256=io.sha(Path(__file__)), initial_state_tensors=gate["initial_state_tensors"],
                        training_order_sha256=d1.contract.ordered_text_sha256(train_ids),
                        validation_order_sha256=d1.contract.ordered_text_sha256(val_ids),
                        held_out_test_accessed=False)
        root = output / "run"
        io.directory(root)
        io.ensure_json(root / "identity.json", identity)
        identity_hash = io.sha(root / "identity.json")
        io.directory(root / "epochs")
        history, anchor = scan(root, identity, identity_hash)
        if len(history) < CAP and ((root / "result.json").exists() or (output / "training_complete.json").exists()):
            raise ValueError("completion record with partial history")
        if history:
            restore(root, identity, history, d1, runtime, model, optimizer, scheduler)
        print(f"Verified execution binding and {len(history)} committed epochs", flush=True)
        for epoch in range(len(history) + 1, CAP + 1):
            reservation = intent(identity, identity_hash, epoch, anchor)
            dest = begin(root, reservation)
            started = time.monotonic()
            before = optimizer.param_groups[0]["lr"]
            loss = train_epoch(d1, runtime, bundle, device, model, optimizer, criterion, batches)
            io.check_steps(optimizer.state_dict(), epoch * STEPS)
            scheduler.step()
            check_schedule(optimizer, scheduler, epoch)
            score, logits = d1._validation(model, row, bundle, device=device, runtime=runtime)
            if tuple(logits.shape) != (VALIDATION, 142) or not torch.isfinite(logits).all().item():
                raise ValueError("nonfinite or incomplete validation logits")
            validation_loss = float(criterion(logits, targets))
            if not all(map(math.isfinite, (score, loss, validation_loss))):
                raise ValueError("nonfinite epoch metric")
            item = dict(completed_epoch=epoch, optimizer_updates=STEPS,
                        training_loss=loss, validation_loss=validation_loss, validation_macro_f1=score,
                        validation_improved=not history or score > io.best_row(history)["validation_macro_f1"],
                        training_sample_count=SAMPLES, validation_sample_count=VALIDATION,
                        learning_rate_before_epoch=before, learning_rate_after_epoch=scheduler.get_last_lr()[0],
                        elapsed_seconds=time.monotonic() - started)
            history.append(item)
            best = io.best_row(history)
            io.write_json(dest / "row.json", item)
            io.write_torch(torch, dest / "validation.pt", dict(
                context_id=row["context_id"], completed_epoch=epoch, sample_ids=val_ids,
                validation_macro_f1=score, logits=logits, targets=targets, held_out_test_accessed=False))
            io.write_torch(torch, dest / "checkpoint.pt", dict(
                context_identity=identity, completed_epoch=epoch, history=history,
                best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
                model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(), rng_state=d1._rng_state(runtime),
                batch_order_sha256=identity["training_order_sha256"], held_out_test_accessed=False))
            io.write_json(dest / "commit.json", commit_record(dest, reservation))
            anchor = io.sha(dest / "commit.json")
            print(f"Committed epoch {epoch}/{CAP}, updates {epoch * STEPS}, macro-F1 {score:.8f}", flush=True)
        best = io.best_row(history)
        result = dict(context_id=row["context_id"], state="complete", completed_epoch=CAP,
                      optimizer_updates=CAP * STEPS, best_epoch=best["completed_epoch"],
                      best_validation_macro_f1=best["validation_macro_f1"],
                      last_validation_macro_f1=history[-1]["validation_macro_f1"],
                      last_commit_sha256=anchor, context_identity_sha256=identity_hash, held_out_test_accessed=False)
        io.ensure_json(root / "result.json", result)
        io.ensure_json(output / "training_complete.json", dict(result, result_sha256=io.sha(root / "result.json"),
                                                               execution_binding_sha256=gate["execution_binding_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
