"""Run the two seed-101 Fashion small-membership Adaptive learning-rate qualifications."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import math
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
NAMESPACE = Path("results/supervisor_revisions/2026-11-20/d3_fashion_small_lr_qualification_v1")
CONTRACT = OUT / "authority"
CAP, STEPS, SLOTS, SMALL, WIDTH, VALIDATION = 20, 150, 9599, 6399, 142, 8889
ARMS = {"reference": 0.0001, "challenger": 0.001}
AVAILABLE = ("both_present", "image_only", "text_only")
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()
TRAINABLE = {f"{module}.{layer}.{param}" for module in ("classifier", "gate")
             for layer in (0, 2) for param in ("weight", "bias")}


def checked_module(name, path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed accepted implementation: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


producer = checked_module("accepted_fashion_producer", OUT.parent / "d3_fashion_producer_qualification_v2/runner.py",
                          "597de6f2d75629f3efe7033d5d22c7f073a9a86f580d382adfbe87c86f13858b")
io = producer.io
clock = checked_module("accepted_fusion_clock", CONTRACT / "exposure_clock.py",
                       "1e9f1c7739e3328f4522fb614b84f8d9dc67a2fa0ebfe76b6038465b7f8a32b9")


def checked_json(path, expected):
    if io.sha(path) != expected:
        raise ValueError(f"Changed accepted evidence: {path}")
    return io.read(path)


def make_schedule(torch, ids, targets, sampler):
    """Generate the shared small-only plan once, before reserving either fit."""
    index = {sample: i for i, sample in enumerate(ids)}
    ordered_trace, lengths = hashlib.sha256(), hashlib.sha256()
    per_id, availability_totals = Counter(), Counter()
    blocks = []
    for epoch, within, batch in clock.batches("fashion", ids, SLOTS, seed=101, blocks=CAP):
        if within == 1:
            block = {"indices": [], "occurrences": [], "availability": [], "sizes": []}
            occurrence_trace, presented = hashlib.sha256(), hashlib.sha256()
            counts = dict.fromkeys(AVAILABLE, 0)
            blocks.append(block)
        expected = 64 if within < STEPS else 63
        if len(batch) != expected or len(blocks) != epoch or len(block["sizes"]) + 1 != within:
            raise ValueError("Unexpected slot ordering or minibatch size")
        trace = clock.encoded([epoch, within, batch]) + b"\n"
        occurrence_trace.update(trace)
        ordered_trace.update(trace)
        lengths.update(clock.encoded([epoch, within, len(batch)]) + b"\n")
        block["sizes"].append(len(batch))
        for sample, occurrence in batch:
            per_id[sample] += 1
            if per_id[sample] != occurrence:
                raise ValueError("Noncontiguous per-sample occurrence")
            decision = sampler.sample(sample, epoch=occurrence, base_split="train", role="gate_fit")
            image, text = decision.availability
            if not (image or text) or decision.outer_component != "modality_dropout":
                raise ValueError("Invalid Fashion modality-dropout occurrence")
            block["indices"].append(index[sample])
            block["occurrences"].append(occurrence)
            block["availability"].append((image, text))
            counts[decision.availability_state] += 1
            presented.update(f"{sample}\t{occurrence}\t{int(image)}\t{int(text)}\tmodality_dropout\n".encode())
        if within == STEPS:
            for key, dtype in (("indices", torch.long), ("occurrences", torch.long), ("availability", torch.bool)):
                block[key] = torch.tensor(block[key], dtype=dtype)
            block.update(occurrence_stream_sha256=occurrence_trace.hexdigest(), presentation_sha256=presented.hexdigest(),
                         availability_counts=counts, training_class_counts=torch.bincount(
                             targets[block["indices"]].cpu(), minlength=WIDTH).tolist())
            availability_totals.update(counts)
    observed = dict(steps=sum(len(b["sizes"]) for b in blocks), membership=len(index),
                    last_batch_size=blocks[-1]["sizes"][-1], presentations=sum(per_id.values()),
                    occurrence_histogram={str(k): v for k, v in Counter(per_id.values()).items()},
                    ordered_presentation_trace_sha256=ordered_trace.hexdigest(), batch_length_trace_sha256=lengths.hexdigest())
    expected = checked_json(CONTRACT / "exposure_clock_audit.json",
                            "376666c715dab947d08595a22316425d41599e52fb917f98c0e0a82727c16ff6")["fashion"]["small"]
    dropout = checked_json(CONTRACT / "dropout_audit.json",
                           "ac028ea0fff2bf75c61d560958f3ee3fa808d9ef3dfdb1880264770a2a206f7f")["fashion"]
    if (len(blocks) != CAP or observed != expected or dict(availability_totals) != dropout["availability_counts"]["small"]
            or sampler.protocol_identity_sha256 != dropout["sampler_protocol_sha256"]):
        raise ValueError("Small occurrence stream or availability differs from the accepted clock")
    return blocks, dict(observed, availability_counts=dict(availability_totals),
                        sampler_protocol_sha256=sampler.protocol_identity_sha256)


def check_model(torch, model, record, *, initial):
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    if trainable != TRAINABLE or set(record["initial_state_tensors"]) != TRAINABLE:
        raise ValueError("Wrong trainable parameter set")
    if (tuple(model.feature_mask.active_indices) != tuple(range(5)) or torch.is_autocast_enabled()
            or any(p.device != torch.device("cuda:0") or p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError("Expected full five-feature Adaptive on T4 FP32")
    hashes = producer.state_hashes(model)
    frozen = {k: v for k, v in hashes.items() if k not in trainable}
    if frozen != record["frozen_state_tensors"] or not frozen:
        raise ValueError("Frozen pathways differ from the selected producer")
    if initial and {k: hashes[k] for k in trainable} != record["initial_state_tensors"]:
        raise ValueError("Initial trainable T4 readback differs from tensor reference")
    return hashes


def validate_gate(torch, gate):
    if (gate["record"]["status"] != "PASS" or len(gate["record"]["execution_binding_sha256"]) != 64
            or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4"):
        raise ValueError("Incomplete gate or wrong device")
    check_model(torch, gate["model"], gate["record"], initial=True)
    for split, size in (("train", SMALL), ("validation", VALIDATION)):
        ids, image, text, target = gate[split]
        if (len(set(ids)) != size or len(ids) != size or image.shape != (size, 2048)
                or text.shape != (size, 768) or target.shape != (size,) or target.dtype != torch.long
                or min(target).item() < 0 or max(target).item() >= WIDTH or image.dtype != torch.float32
                or text.dtype != torch.float32):
            raise ValueError(f"Incorrect {split} tensors")
    labels = tuple(gate["primary_labels"])
    if (len(labels) != 132 or set(labels) != set(gate["validation"][3].unique().tolist())
            or set(gate["train"][0]).intersection(gate["validation"][0])):
        raise ValueError("Incorrect primary labels or validation overlap")


def optimization(torch, model, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    if lr not in ARMS.values() or {n for n, p in model.named_parameters() if p.requires_grad} != TRAINABLE:
        raise ValueError("Unauthorized optimizer group")
    opt = torch.optim.AdamW(params, lr=lr, betas=(.9, .999), eps=1e-8, weight_decay=.01, amsgrad=False)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CAP, eta_min=0., last_epoch=-1)


def check_optimizer(torch, opt, sched, epoch, lr):
    state = opt.state_dict()
    group, = opt.param_groups
    if (sched.last_epoch != epoch or sched.T_max != CAP or sched.eta_min != 0
            or sched.base_lrs != [lr] or sched.get_last_lr() != [group["lr"]]
            or not math.isclose(group["lr"], lr * (1 + math.cos(math.pi * epoch / CAP)) / 2,
                                rel_tol=1e-12, abs_tol=1e-18)
            or group["weight_decay"] != .01 or group["betas"] != (.9, .999)
            or group["amsgrad"] or group["eps"] != 1e-8 or len(group["params"]) != len(TRAINABLE)):
        raise ValueError("Incorrect AdamW or cosine scheduling")
    if epoch:
        io.check_steps(state, epoch * STEPS)
        tensors = [value for slot in state["state"].values() for value in slot.values()]
        if not all(torch.isfinite(value).all().item() for value in tensors + group["params"]):
            raise ValueError("Nonfinite optimizer or parameter state")
    elif state["state"]:
        raise ValueError("Epoch zero contains optimizer state")


def forward(torch, model, data, indices, availability, device):
    mask = availability.to(device)
    image = data[1][indices].to(device).masked_fill(~mask[:, :1], 0.)
    text = data[2][indices].to(device).masked_fill(~mask[:, 1:], 0.)
    logits = model(image, text, availability_mask=mask).logits
    if logits.shape != (len(mask), WIDTH) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise ValueError("Invalid Adaptive logits")
    return logits


def evaluate(torch, model, val, labels, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(val[0]), 256):
            stop = min(start + 256, len(val[0]))
            mask = torch.ones((stop - start, 2), dtype=torch.bool, device=device)
            outputs.append(forward(torch, model, val, slice(start, stop), mask, device))
        logits = torch.cat(outputs)
        loss = torch.nn.functional.cross_entropy(logits, val[3].to(device)).item()
        score = producer.score(val[3], logits.argmax(1), labels)
    if not math.isfinite(loss) or not math.isfinite(score):
        raise ValueError("Nonfinite clean validation score")
    return loss, score, logits.cpu()


def fit_block(torch, model, train, opt, labels, block, device):
    model.train()
    if model.image_pathway.training or model.text_pathway.training:
        raise ValueError("Frozen producer pathway in training mode")
    predictions, losses = [], []
    start = 0
    for size in block["sizes"]:
        rows = slice(start, start + size)
        indices = block["indices"][rows]
        opt.zero_grad(set_to_none=True)
        logits = forward(torch, model, train, indices, block["availability"][rows], device)
        loss = torch.nn.functional.cross_entropy(logits, train[3][indices].to(device))
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Nonfinite training loss")
        predictions.append(logits.detach().argmax(1).cpu())
        losses.append(value)
        loss.backward()
        gradients = [p.grad for p in opt.param_groups[0]["params"]]
        if any(g is None for g in gradients) or not torch.stack([g.isfinite().all() for g in gradients]).all():
            raise ValueError("Missing or nonfinite gradient")
        opt.step()
        start += size
    if start != SLOTS or len(losses) != STEPS:
        raise ValueError("Training exposure mismatch")
    pred = torch.cat(predictions)
    score = producer.score(train[3][block["indices"]], pred, labels)
    if not math.isfinite(score):
        raise ValueError("Nonfinite training Macro-F1")
    diagnostics = dict(training_indices=block["indices"], training_occurrences=block["occurrences"],
                       training_availability=block["availability"], training_predictions=pred,
                       training_batch_losses=losses, training_batch_sizes=block["sizes"])
    loss = sum(v * n for v, n in zip(losses, block["sizes"])) / start
    return loss, score, diagnostics


def intent(arm, identity_hash, epoch, previous):
    if arm not in ARMS or not 0 <= epoch <= CAP:
        raise ValueError("Boundary outside authorized paired fits")
    return dict(context_id=arm, completed_epoch=epoch, identity_sha256=identity_hash, previous_commit_sha256=previous,
                reserved_optimizer_updates=STEPS if epoch else 0, reserved_presentations=SLOTS if epoch else 0)


def scan(root, arm, identity_hash, blocks):
    history, anchor = [], identity_hash
    for epoch, dest in enumerate(sorted((root / "epochs").iterdir())):
        reservation = intent(arm, identity_hash, epoch, anchor)
        if dest.name != f"{epoch:03d}" or dest.is_symlink() or not dest.is_dir():
            raise ValueError("Noncontiguous boundary journal")
        if not (dest / "commit.json").is_file():
            raise ValueError(f"Uncommitted reservation {dest}; ambiguous updates prohibit replay")
        files = list(dest.iterdir())
        if ({p.name for p in files} != set(io.FILES) | {"commit.json"}
                or any(p.is_symlink() or not p.is_file() for p in files)
                or io.read(dest / "commit.json") != producer.commit_record(dest, reservation)):
            raise ValueError("Boundary commit integrity failure")
        row = io.read(dest / "row.json")
        expected = exposure_record(epoch, blocks)
        if (row["completed_epoch"] != epoch or any(row[k] != v for k, v in expected.items())
                or not math.isfinite(row["validation_macro_f1"]) or not math.isfinite(row["validation_loss"])):
            raise ValueError("Committed boundary metrics or clock differ")
        history.append(row)
        anchor = io.sha(dest / "commit.json")
    return history, anchor


def exposure_record(epoch, blocks):
    block = blocks[epoch - 1] if epoch else dict(occurrence_stream_sha256=EMPTY_DIGEST,
                presentation_sha256=EMPTY_DIGEST, availability_counts=dict.fromkeys(AVAILABLE, 0),
                training_class_counts=[0] * WIDTH)
    return dict(optimizer_updates=STEPS if epoch else 0, cumulative_optimizer_updates=epoch * STEPS,
                training_sample_count=SLOTS if epoch else 0, cumulative_presentations=epoch * SLOTS,
                **{k: block[k] for k in ("presentation_sha256", "occurrence_stream_sha256",
                                         "availability_counts", "training_class_counts")})


def restore(torch, np, root, identity, history, model, opt, sched):
    epoch = history[-1]["completed_epoch"]
    saved = torch.load(root / f"epochs/{epoch:03d}/checkpoint.pt", map_location="cpu", weights_only=False)
    chosen = producer.best(history)
    if (saved["context_identity"] != identity or saved["history"] != history or saved["completed_epoch"] != epoch
            or saved["best_epoch"] != (chosen and chosen["completed_epoch"])
            or saved["best_validation_macro_f1"] != (chosen and chosen["validation_macro_f1"])
            or saved["held_out_test_accessed"] is not False):
        raise ValueError("Saved state disagrees with immutable journal")
    model.load_state_dict(saved["model_state"], strict=True)
    opt.load_state_dict(saved["optimizer_state"])
    sched.load_state_dict(saved["scheduler_state"])
    check_optimizer(torch, opt, sched, epoch, identity["learning_rate"])
    rng = saved["rng_state"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state_all(rng["torch_cuda"])


def run_arm(torch, np, output, arm, model, gate, blocks, schedule):
    root = output / "run" / arm
    io.directory(root)
    if (any(p.is_symlink() for p in root.iterdir())
            or {p.name for p in root.iterdir()} - {"epochs", "identity.json", "membership.json", "result.json"}):
        raise ValueError(f"Unrecognized {arm} state")
    train, val, record = gate["train"], gate["validation"], gate["record"]
    labels, train_labels = list(gate["primary_labels"]), sorted(train[3].unique().tolist())
    lr = ARMS[arm]
    hashes = check_model(torch, model, record, initial=True)
    membership = dict(train=list(train[0]), training_targets=train[3].tolist(), validation=list(val[0]))
    io.ensure_json(root / "membership.json", membership)
    identity = dict(context_id=arm, seed=101, learning_rate=lr, device="cuda:0 Tesla T4 FP32",
                    execution_binding_sha256=record["execution_binding_sha256"], runner_sha256=io.sha(OUT / "runner.py"),
                    journal_io_sha256=io.sha(producer.SOURCE), initial_state_tensors=hashes,
                    trainable_initial_tensors=record["initial_state_tensors"], frozen_state_tensors=record["frozen_state_tensors"],
                    membership_sha256=io.sha(root / "membership.json"), schedule=schedule,
                    training_order_sha256=producer.order_sha(train[0]), validation_order_sha256=producer.order_sha(val[0]),
                    validation_primary_labels=labels, training_macro_f1_labels=train_labels,
                    producer_first_peak_at_cap=True, held_out_test_accessed=False)
    io.ensure_json(root / "identity.json", identity)
    identity_hash = io.sha(root / "identity.json")
    io.directory(root / "epochs")
    history, anchor = scan(root, arm, identity_hash, blocks)
    if len(history) <= CAP and ((root / "result.json").exists() or (output / "training_complete.json").exists()
            or (arm == "reference" and (output / "run/challenger").exists())):
        raise ValueError("Later stage exists alongside incomplete arm journal")
    opt, sched = optimization(torch, model, lr)
    check_optimizer(torch, opt, sched, 0, lr)
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    torch.cuda.manual_seed_all(101)
    if history:
        restore(torch, np, root, identity, history, model, opt, sched)
        check_model(torch, model, record, initial=len(history) == 1)
    for epoch in range(len(history), CAP + 1):
        reservation = intent(arm, identity_hash, epoch, anchor)
        dest = producer.begin(root, reservation)
        started = time.monotonic()
        before = opt.param_groups[0]["lr"]
        loss, train_f1, diagnostics = None, None, {}
        if epoch:
            loss, train_f1, diagnostics = fit_block(torch, model, train, opt, train_labels, blocks[epoch-1], "cuda:0")
            sched.step()
        check_optimizer(torch, opt, sched, epoch, lr)
        check_model(torch, model, record, initial=epoch == 0)
        val_loss, val_f1, logits = evaluate(torch, model, val, labels, "cuda:0")
        if epoch == 0 and arm == "challenger":
            ref = torch.load(output / "run/reference/epochs/000/validation.pt", map_location="cpu", weights_only=False)
            if not torch.equal(logits, ref["logits"]):
                raise ValueError("Epoch-zero logits differ across matched initial models")
        previous = producer.best(history)
        row = dict(completed_epoch=epoch, training_loss=loss, training_macro_f1=train_f1,
                   validation_loss=val_loss, validation_macro_f1=val_f1, validation_sample_count=VALIDATION,
                   validation_improved=bool(epoch and (previous is None or val_f1 > previous["validation_macro_f1"])),
                   learning_rate_before_epoch=before, learning_rate_after_epoch=sched.get_last_lr()[0],
                   elapsed_seconds=time.monotonic() - started, **exposure_record(epoch, blocks))
        history.append(row)
        chosen = producer.best(history)
        io.write_json(dest / "row.json", row)
        io.write_torch(torch, dest / "validation.pt", dict(context_id=arm, completed_epoch=epoch,
                       sample_ids=membership["validation"], validation_macro_f1=val_f1, logits=logits,
                       targets=val[3].cpu(), held_out_test_accessed=False, **diagnostics))
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                   torch_cuda=torch.cuda.get_rng_state_all())
        io.write_torch(torch, dest / "checkpoint.pt", dict(context_identity=identity, completed_epoch=epoch,
                       history=history, best_epoch=chosen and chosen["completed_epoch"],
                       best_validation_macro_f1=chosen and chosen["validation_macro_f1"],
                       model_state=model.state_dict(), optimizer_state=opt.state_dict(), scheduler_state=sched.state_dict(),
                       rng_state=rng, batch_order_sha256=identity["training_order_sha256"], held_out_test_accessed=False))
        io.write_json(dest / "commit.json", producer.commit_record(dest, reservation))
        anchor = io.sha(dest / "commit.json")
        print(f"Committed {arm} {epoch}/{CAP}, {epoch*STEPS} updates, clean Macro-F1 {val_f1:.8f}", flush=True)
    chosen = producer.best(history)
    result = dict(context_id=arm, state="complete", completed_epoch=CAP, optimizer_updates=CAP * STEPS,
                  presentations=CAP * SLOTS, best_epoch=chosen["completed_epoch"],
                  best_validation_macro_f1=chosen["validation_macro_f1"], last_validation_macro_f1=history[-1]["validation_macro_f1"],
                  initial_checkpoint=producer.checkpoint_reference(root, 0),
                  selected_checkpoint=producer.checkpoint_reference(root, chosen["completed_epoch"]),
                  last_checkpoint=producer.checkpoint_reference(root, CAP),
                  periodic_checkpoints=[producer.checkpoint_reference(root, e) for e in range(5, CAP + 1, 5)],
                  last_commit_sha256=anchor, context_identity_sha256=identity_hash, held_out_test_accessed=False)
    io.ensure_json(root / "result.json", result)
    return io.sha(root / "result.json")


def run(project, output):
    if output != OUT or output != project / NAMESPACE:
        raise ValueError("Output outside authorized namespace")
    from resources import prepare
    with io.writer(output):
        import numpy as np
        import torch
        gate = prepare(project, output)
        validate_gate(torch, gate)
        sys.path.insert(0, str(project / "src"))
        from robust_mm.training import regimes
        config = project / "configs/experiments/training_regimes.yaml"
        if (Path(regimes.__file__).resolve() != project / "src/robust_mm/training/regimes.py"
                or io.sha(Path(regimes.__file__)) != "492d9a280906554e9d09b40fbe718b7de782f56e8abe2981f898813d426e4545"
                or io.sha(config) != "35f03aa69f4e7c9be5e6557b62f5f06dff8fbc098331a95c898d0c21181f4b1c"):
            raise ValueError("Changed modality-dropout sampler or configuration")
        sampler = regimes.TrainingRegimeSampler(dataset_id="fashion", regime="modality_dropout", run_seed=101,
                    authorized_sample_ids=gate["train"][0], authorized_role="gate_fit", config_path=config)
        blocks, schedule = make_schedule(torch, gate["train"][0], gate["train"][3], sampler)
        root = output / "run"
        io.directory(root)
        if any(p.name not in ARMS or p.is_symlink() or not p.is_dir() for p in root.iterdir()):
            raise ValueError("Unrecognized training arm")
        results = {}
        for arm in ARMS:
            model = gate["model"] if arm == "reference" else gate["model_factory"]()
            results[arm] = run_arm(torch, np, output, arm, model, gate, blocks, schedule)
        io.ensure_json(output / "training_complete.json", dict(
            state="complete", results_sha256=results, execution_binding_sha256=gate["record"]["execution_binding_sha256"],
            optimizer_updates=2 * CAP * STEPS, presentations=2 * CAP * SLOTS, producer_first_peak_at_cap=True,
            held_out_test_accessed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
