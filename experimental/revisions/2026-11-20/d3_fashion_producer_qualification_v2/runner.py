"""Single Fashion seed-101 joint Late producer, 20 clean epochs on the frozen T4."""
import argparse
import hashlib
import importlib.util
import math
import random
import sys
import time
from pathlib import Path


sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
NAMESPACE = Path("results/supervisor_revisions/2026-11-20/d3_fashion_producer_qualification_v2")
CONTEXT = "fashion_seed101_joint_late_producer_60"
CAP, STEPS, SAMPLES, VALIDATION, WIDTH, BATCH = 20, 300, 19198, 8889, 142, 64
LR = 0.0001
SOURCE = OUT.parent / "d2_budget_sensitivity_pilot_v1/pilot_runner.py"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != "051a87da2198ed1b1db1b8351707e1b0dfb6532a237c0a15100daabb5513df84":
    raise ValueError("immutable journal source differs")
spec = importlib.util.spec_from_file_location("accepted_pilot_io", SOURCE)
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)


def intent(identity_hash, epoch, previous):
    if not 0 <= epoch <= CAP:
        raise ValueError("boundary outside authorized budget")
    return dict(context_id=CONTEXT, completed_epoch=epoch, identity_sha256=identity_hash,
                previous_commit_sha256=previous, reserved_optimizer_updates=STEPS if epoch else 0)


def begin(root, reservation):
    dest = root / "epochs" / f"{reservation['completed_epoch']:03d}"
    dest.mkdir()
    io.sync_dir(dest.parent)
    io.write_json(dest / "intent.json", reservation)
    return dest


def commit_record(dest, reservation):
    if io.read(dest / "intent.json") != reservation:
        raise ValueError("boundary reservation mismatch")
    return dict(reservation, files={n: io.sha(dest / n) for n in io.FILES},
                sizes={n: (dest / n).stat().st_size for n in io.FILES})


def scan(root, identity_hash):
    history = []
    anchor = identity_hash
    for epoch, dest in enumerate(sorted((root / "epochs").iterdir())):
        if dest.name != f"{epoch:03d}" or dest.is_symlink() or not dest.is_dir():
            raise ValueError("noncontiguous boundary journal")
        if not (dest / "commit.json").is_file():
            raise ValueError(f"uncommitted boundary {dest}; ambiguous updates prohibit replay")
        contents = list(dest.iterdir())
        if ({p.name for p in contents} != set(io.FILES) | {"commit.json"}
                or any(p.is_symlink() or not p.is_file() for p in contents)):
            raise ValueError("unexpected boundary contents")
        reservation = intent(identity_hash, epoch, anchor)
        if io.read(dest / "commit.json") != commit_record(dest, reservation):
            raise ValueError("boundary commit integrity failure")
        row = io.read(dest / "row.json")
        if (row["completed_epoch"], row["optimizer_updates"], row["cumulative_optimizer_updates"]) != (
                epoch, reservation["reserved_optimizer_updates"], epoch * STEPS):
            raise ValueError("boundary update counters differ")
        history.append(row)
        anchor = io.sha(dest / "commit.json")
    return history, anchor


def spans(count):
    return tuple(slice(i, min(i + BATCH, count)) for i in range(0, count, BATCH))


def order_sha(ids):
    return hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()


def present(digest, ids, epoch):
    # The frozen order presents each ID once in each epoch. Occurrence equals epoch.
    digest.update("".join(f"{i}\t{epoch}\t1\t1\tclean\n" for i in ids).encode())


def best(history):
    eligible = [row for row in history if row["completed_epoch"] > 0]
    return io.best_row(eligible) if eligible else None


def optimization(torch, model):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, betas=(.9, .999),
                            eps=1e-8, amsgrad=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CAP, eta_min=0., last_epoch=-1)
    return opt, sched


def check_schedule(optimizer, scheduler, completed):
    group, = optimizer.param_groups
    expected = LR * (1 + math.cos(math.pi * completed / CAP)) / 2
    if (scheduler.last_epoch != completed or scheduler.T_max != CAP or scheduler.eta_min != 0.
            or scheduler.base_lrs != [LR] or scheduler.get_last_lr() != [group["lr"]]
            or not math.isclose(group["lr"], expected, rel_tol=1e-12, abs_tol=1e-18)):
        raise ValueError("wrong optimizer or cosine phase")


def check_steps(opt, epoch):
    if epoch:
        io.check_steps(opt, epoch * STEPS)
    elif opt["state"]:
        raise ValueError("optimizer initialized with existing moments")


def state_hashes(model):
    return {name: hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, t in model.state_dict().items()}


def validate_inputs(torch, gate):
    record, model = gate["record"], gate["model"]
    if record["status"] != "PASS" or len(record["execution_binding_sha256"]) != 64:
        raise ValueError("execution gate did not pass")
    if (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4"
            or torch.is_autocast_enabled() or any(p.device != torch.device("cuda:0")
            or p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError("this fit requires the verified T4 and FP32")
    if state_hashes(model) != record["initial_state_tensors"]:
        raise ValueError("transferred initialization differs from bound reference")
    for split, size in (("train", SAMPLES), ("validation", VALIDATION)):
        ids, images, texts, targets = gate[split]
        if (len(ids) != size or len(set(ids)) != size
                or order_sha(ids) != record["data"][split]["used_order_sha256"]
                or tuple(images.shape) != (size, 2048) or tuple(texts.shape) != (size, 768)
                or tuple(targets.shape) != (size,) or targets.dtype != torch.int64
                or images.dtype != torch.float32 or texts.dtype != torch.float32
                or targets.min().item() < 0 or targets.max().item() >= WIDTH):
            raise ValueError(f"{split} input contract mismatch")
    labels = tuple(gate["primary_labels"])
    if (len(labels) != 132 or set(labels) != set(gate["validation"][3].unique().tolist())
            or not set(gate["train"][0]).isdisjoint(gate["validation"][0])):
        raise ValueError("validation membership or primary metric labels differ")


def forward(torch, model, data, span, device):
    image, text = data[1][span].to(device), data[2][span].to(device)
    mask = torch.ones((len(image), 2), dtype=torch.bool, device=device)
    logits = model(image, text, availability_mask=mask).logits
    if logits.shape != (len(image), WIDTH) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise ValueError("invalid fused log probabilities")
    return logits


def score(targets, predictions, labels):
    from sklearn.metrics import f1_score
    return float(f1_score(targets.cpu().numpy(), predictions.cpu().numpy(), labels=list(labels),
                          average="macro", zero_division=0))


def evaluate(torch, model, data, labels, device):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([forward(torch, model, data, span, device) for span in spans(len(data[0]))])
        loss = float(torch.nn.functional.cross_entropy(logits, data[3].to(device)).item())
        value = score(data[3], logits.argmax(1), labels)
    if not math.isfinite(loss) or not math.isfinite(value):
        raise ValueError("nonfinite validation metric")
    return loss, value, logits.cpu()


def fit_epoch(torch, model, data, opt, labels, device, epoch):
    model.train()
    predictions = []
    batch_losses, batch_sizes = [], []
    digest = hashlib.sha256()
    for span in spans(len(data[0])):
        ids = data[0][span]
        opt.zero_grad(set_to_none=True)
        logits = forward(torch, model, data, span, device)
        loss = torch.nn.functional.cross_entropy(logits, data[3][span].to(device))
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise ValueError("nonfinite training objective")
        predictions.append(logits.detach().argmax(1).cpu())
        loss.backward()
        opt.step()
        batch_losses.append(batch_loss)
        batch_sizes.append(len(ids))
        present(digest, ids, epoch)
    pred = torch.cat(predictions)
    loss = sum(value * size for value, size in zip(batch_losses, batch_sizes)) / len(pred)
    diagnostics = dict(training_predictions=pred, training_batch_losses=batch_losses,
                       training_batch_sizes=batch_sizes)
    return loss, score(data[3], pred, labels), diagnostics, digest.hexdigest()


def restore(torch, np, root, identity, history, model, opt, sched):
    epoch = history[-1]["completed_epoch"]
    saved = torch.load(root / f"epochs/{epoch:03d}/checkpoint.pt", map_location="cpu", weights_only=False)
    selected = best(history)
    if (saved["context_identity"] != identity or saved["completed_epoch"] != epoch
            or history != saved["history"] or saved["held_out_test_accessed"] is not False
            or saved["batch_order_sha256"] != identity["training_order_sha256"]
            or saved["best_epoch"] != (selected and selected["completed_epoch"])
            or saved["best_validation_macro_f1"] != (selected and selected["validation_macro_f1"])):
        raise ValueError("checkpoint and immutable journal differ")
    check_steps(saved["optimizer_state"], epoch)
    model.load_state_dict(saved["model_state"], strict=True)
    opt.load_state_dict(saved["optimizer_state"])
    sched.load_state_dict(saved["scheduler_state"])
    check_schedule(opt, sched, epoch)
    rng = saved["rng_state"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state_all(rng["torch_cuda"])


def checkpoint_reference(root, epoch):
    rel = f"epochs/{epoch:03d}/checkpoint.pt"
    return dict(path=rel, sha256=io.sha(root / rel), completed_epoch=epoch)


def run(project, output):
    if output != OUT or output != project / NAMESPACE:
        raise ValueError("producer output must be the authorized namespace")
    from gate import prepare
    with io.writer(output):
        gate = prepare(project, output)
        import numpy as np
        import torch
        validate_inputs(torch, gate)
        train, val, model, record = gate["train"], gate["validation"], gate["model"], gate["record"]
        labels = tuple(gate["primary_labels"])
        train_labels = tuple(sorted(train[3].unique().tolist()))
        opt, sched = optimization(torch, model)
        check_schedule(opt, sched, 0)
        random.seed(101)
        np.random.seed(101)
        torch.manual_seed(101)
        torch.cuda.manual_seed_all(101)
        root = output / "run"
        io.directory(root)
        if ({p.name for p in root.iterdir()} - {"identity.json", "membership.json", "epochs", "result.json"}
                or any(p.is_symlink() for p in root.iterdir())):
            raise ValueError("unrecognized run state")
        membership = dict(train=list(train[0]), validation=list(val[0]))
        io.ensure_json(root / "membership.json", membership)
        identity = dict(context_id=CONTEXT, seed=101, execution_binding_sha256=record["execution_binding_sha256"],
                        runner_sha256=io.sha(OUT / "runner.py"), journal_io_sha256=io.sha(SOURCE),
                        initial_state_tensors=record["initial_state_tensors"], device="cuda:0 Tesla T4 FP32",
                        training_order_sha256=order_sha(train[0]), validation_order_sha256=order_sha(val[0]),
                        membership_sha256=io.sha(root / "membership.json"), validation_primary_labels=list(labels),
                        training_macro_f1_labels=list(train_labels), held_out_test_accessed=False)
        io.ensure_json(root / "identity.json", identity)
        identity_hash = io.sha(root / "identity.json")
        io.directory(root / "epochs")
        history, anchor = scan(root, identity_hash)
        if len(history) <= CAP and ((root / "result.json").exists() or (output / "training_complete.json").exists()):
            raise ValueError("completion marker with incomplete history")
        if history:
            restore(torch, np, root, identity, history, model, opt, sched)
        print(f"Verified execution binding and {len(history)} committed boundaries", flush=True)
        for epoch in range(len(history), CAP + 1):
            reservation = intent(identity_hash, epoch, anchor)
            dest = begin(root, reservation)
            started = time.monotonic()
            before = opt.param_groups[0]["lr"]
            loss, train_f1, diagnostics, digest = None, None, {}, hashlib.sha256(b"").hexdigest()
            if epoch:
                loss, train_f1, diagnostics, digest = fit_epoch(torch, model, train, opt, train_labels, "cuda:0", epoch)
                sched.step()
            check_steps(opt.state_dict(), epoch)
            check_schedule(opt, sched, epoch)
            val_loss, val_f1, logits = evaluate(torch, model, val, labels, "cuda:0")
            previous = best(history)
            row = dict(completed_epoch=epoch, optimizer_updates=reservation["reserved_optimizer_updates"],
                       cumulative_optimizer_updates=epoch * STEPS, training_loss=loss, training_macro_f1=train_f1,
                       validation_loss=val_loss, validation_macro_f1=val_f1,
                       validation_improved=bool(epoch and (previous is None or val_f1 > previous["validation_macro_f1"])),
                       training_sample_count=SAMPLES if epoch else 0, validation_sample_count=VALIDATION,
                       learning_rate_before_epoch=before, learning_rate_after_epoch=sched.get_last_lr()[0],
                       presentation_sha256=digest, elapsed_seconds=time.monotonic() - started)
            history.append(row)
            selected = best(history)
            io.write_json(dest / "row.json", row)
            predictions = dict(context_id=CONTEXT, completed_epoch=epoch, sample_ids=membership["validation"],
                               validation_macro_f1=val_f1, logits=logits, targets=val[3].cpu(),
                               held_out_test_accessed=False)
            predictions.update(diagnostics)
            io.write_torch(torch, dest / "validation.pt", predictions)
            rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                       torch_cuda=torch.cuda.get_rng_state_all())
            io.write_torch(torch, dest / "checkpoint.pt", dict(
                context_identity=identity, completed_epoch=epoch, history=history,
                best_epoch=selected and selected["completed_epoch"],
                best_validation_macro_f1=selected and selected["validation_macro_f1"],
                model_state=model.state_dict(), optimizer_state=opt.state_dict(), scheduler_state=sched.state_dict(),
                rng_state=rng, batch_order_sha256=identity["training_order_sha256"], held_out_test_accessed=False))
            io.write_json(dest / "commit.json", commit_record(dest, reservation))
            anchor = io.sha(dest / "commit.json")
            print(f"Committed {epoch}/{CAP}, updates {epoch * STEPS}, validation Macro-F1 {val_f1:.8f}", flush=True)
        selected = best(history)
        result = dict(context_id=CONTEXT, state="complete", completed_epoch=CAP, optimizer_updates=STEPS * CAP,
                      best_epoch=selected["completed_epoch"], best_validation_macro_f1=selected["validation_macro_f1"],
                      last_validation_macro_f1=history[-1]["validation_macro_f1"],
                      selected_checkpoint=checkpoint_reference(root, selected["completed_epoch"]),
                      last_checkpoint=checkpoint_reference(root, CAP),
                      periodic_checkpoints=[checkpoint_reference(root, e) for e in range(5, CAP + 1, 5)],
                      last_commit_sha256=anchor, context_identity_sha256=identity_hash, held_out_test_accessed=False)
        io.ensure_json(root / "result.json", result)
        io.ensure_json(output / "training_complete.json", dict(result, result_sha256=io.sha(root / "result.json"),
                       execution_binding_sha256=record["execution_binding_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
