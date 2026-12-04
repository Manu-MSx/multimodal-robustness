"""Fresh Stage-2 fitting. No automatic restart or replacement of partial evidence."""
import hashlib
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from robust_mm.training.regimes import TrainingRegimeSampler
from feature_store import FeatureStore
from fusion import temperature_fit
import train_utils as u


def epoch_plan(data, arm, epoch):
    gate = arm == "adaptive_dropout"
    role = "gate_fit" if gate else "head_fit"
    ids = u.gate_order(data.ids[role], epoch) if gate else data.ids[role]
    regime = "modality_dropout" if gate else ("robust_mixed_quality" if arm.endswith("_robust") else "clean")
    if regime == "clean":
        return role, ids, None, None, {"ids_sha256": u.identity(ids), "clean": len(ids)}
    sampler = TrainingRegimeSampler(dataset_id="fashion", regime=regime, run_seed=u.SEED,
                                   authorized_sample_ids=data.ids[role], authorized_role=role)
    names, masks = [], []
    digest = hashlib.sha256()
    for sid in ids:
        d = sampler.sample(sid, epoch=epoch, base_split="train", role=role)
        names.append(u.decision_view(d))
        masks.append(d.availability)
        digest.update(bytes.fromhex(d.decision_identity_sha256))
    return role, ids, names, masks, {"ids_sha256": u.identity(ids), "decisions_sha256": digest.hexdigest(),
            "sampler_sha256": sampler.protocol_identity_sha256, "views": dict(Counter(names)),
            "presence": dict(Counter("".join(str(int(v)) for v in mask) for mask in masks))}


def finite_all(tensors, msg):
    # A single host synchronization covers all tensors of one device.
    u.require(bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all()), msg)


def train_epoch(arm, model, producer, temps, optimizer, data, epoch, update, ledger, role_plan,
                optimize):
    role, ids, names, masks, _ = role_plan
    cm = np.zeros((142, 142), dtype=np.int64)
    total_ce = 0.
    model.train(optimize)
    for batch_i, start in enumerate(range(0, len(ids), 64)):
        u.deadline()
        slc = slice(start, start + 64)
        x, t, mask, y = data.batch(role, ids[slc], names[slc] if names else "clean", masks[slc] if masks else None)
        with torch.set_grad_enabled(optimize):
            logits = u.forward(arm, model, producer, temps, x, t, mask)
            loss = F.cross_entropy(logits, y)
            finite_all([logits, loss], "nonfinite training outputs/loss")
            if optimize:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                finite_all([p.grad for p in model.parameters()], "nonfinite training gradients")
                u.require(update < (2000 if role == "gate_fit" else 7000), "per-arm update ceiling")
                # Line-buffered append before step; interrupted attempts may never be retried.
                ledger.write(f"{arm},{epoch},{batch_i},{update + 1},attempt\n")
                optimizer.step()
                update += 1
                moments = [v for state in optimizer.state.values() for k, v in state.items() if k != "step"]
                finite_all([*model.parameters(), *moments], "nonfinite parameter or optimizer moment")
                ledger.write(f"{arm},{epoch},{batch_i},{update},applied\n")
        pred, target = logits.detach().argmax(1).cpu().numpy(), y.cpu().numpy()
        cm += np.bincount(142 * target + pred, minlength=142**2).reshape(142, 142)
        total_ce += float(loss.detach()) * len(target)
    basis = np.flatnonzero(cm.sum(1))
    metrics = u.summary_cm(cm, basis)
    return {**metrics, "ce": total_ce / len(ids)}, update


def init_pair(arm, model):
    if not arm.endswith("_robust"):
        return
    clean = arm.replace("_robust", "_clean")
    baseline = torch.load(u.OUT / clean / "epoch_00.pt", map_location="cpu", weights_only=False)
    actual = model.state_dict()
    u.require(baseline["model"].keys() == actual.keys() and
              all(torch.equal(t.cpu(), baseline["model"][k]) for k, t in actual.items()),
              "clean/robust initial parameters differ")


def selection_step(epoch, value, best, best_epoch, stale):
    if epoch == 0:
        return best, best_epoch, stale
    if value > best:
        return value, epoch, 0
    return best, best_epoch, stale + 1


def stop_at(stale, arm):
    return stale >= (5 if arm == "adaptive_dropout" else 21)


def train_arm(arm, data, membership, binds, producer, temps, freq, ledger):
    folder = u.OUT / arm
    folder.mkdir()
    model = u.make_model(arm).cuda()
    init_pair(arm, model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=0.)
    update, best_epoch, best, patience = 0, None, -1., 0
    rows, refs, outputs = [], [], []
    # Epoch-zero training diagnostic uses the same unfitted first-epoch inputs as epoch 1.
    for epoch in range(21):
        u.deadline()
        start = time.time()
        plan = epoch_plan(data, arm, max(epoch, 1))
        input_rec = u.save(folder / f"inputs_{epoch:02d}.json", plan[-1])
        if arm == "late_robust":
            twin = u.read(u.OUT / "early_robust" / f"inputs_{epoch:02d}.json")
            u.require(plan[-1] == twin, "robust decisions/order differ between Early/Late")
        lr_used = opt.param_groups[0]["lr"]
        train, update = train_epoch(arm, model, producer, temps, opt, data, epoch, update,
                                    ledger, plan, optimize=epoch > 0)
        if epoch:
            sched.step()
            os.fsync(ledger.fileno())
        val_logits = u.evaluate(arm, model, producer, temps, data, "clean")
        val = u.score(val_logits, membership["validation"]["targets"])
        best, best_epoch, patience = selection_step(epoch, val["macro_f1"], best, best_epoch, patience)
        prefix = f"epoch_{epoch:02d}"
        output = u.save(folder / (prefix + "_validation.pt"), {
            "arm": arm, "seed": u.SEED, "epoch": epoch, "condition": "clean", "split": "validation",
            "order_sha256": membership["validation"]["ids_sha256"],
            "target_sha256": membership["validation"]["targets_sha256"], "logits": val_logits})
        ref = u.save(folder / (prefix + ".pt"), {
            "arm": arm, "seed": u.SEED, "epoch": epoch, "bindings": binds, "model": model.state_dict(),
            "model_state_sha256": u.state_digest(model), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "rng": u.rng(), "updates": update, "next_epoch": epoch+1,
            "next_batch": 0, "selected_trained_epoch": best_epoch, "best_trained_score": best if epoch else None,
            "epochs_without_improvement": patience, "epoch_input": input_rec, "validation_output": output})
        row = {"arm": arm, "epoch": epoch, "selectable": bool(epoch), "updates": update,
               "lr_at_epoch_start": lr_used, "lr_next": opt.param_groups[0]["lr"],
               "seconds": time.time() - start, **{"train_" + k:v for k,v in train.items()},
               **{"validation_" + k:v for k,v in val.items()}}
        u.save(folder / (prefix + "_receipt.json"), {"checkpoint": ref, "validation_output": output, "metrics": row})
        rows.append(row)
        refs.append(ref)
        outputs.append(output)
        u.progress("epoch_committed", arm=arm, epoch=epoch, updates=update)
        if stop_at(patience, arm):
            break
    selected, last = rows[best_epoch], rows[-1]
    horizon = best - max(r["validation_macro_f1"] for r in rows[1:16]) if last["epoch"] == 20 else None
    flags = {"selected_first_max_at_epoch20": best_epoch == 20, "gain_after15_gt_005":
             None if horizon is None else horizon > .005, "gain_over_epoch0_nonpositive":
             best <= rows[0]["validation_macro_f1"], "not_above_frequency_baseline": best <= freq,
             "no_training_ce_reduction": min(r["train_ce"] for r in rows[1:]) >= rows[0]["train_ce"],
             "weak_prediction_class_coverage": selected["validation_predicted_distinct_on_basis"] < 66 or
             selected["validation_correct_distinct_on_basis"] < 66}
    result = {"arm": arm, "selected_epoch": best_epoch, "selected_metric": best, "last_epoch": last["epoch"],
              "last_metric": last["validation_macro_f1"], "selected": refs[best_epoch], "last": refs[-1],
              "gain_over_epoch0": best-rows[0]["validation_macro_f1"], "gain_best20_vs_best15": horizon,
              "selected_minus_last": best-last["validation_macro_f1"], "early_stopping": last["epoch"] < 20,
              "updates": update, "flags": flags, "validation_selected_output": outputs[best_epoch],
              "actual_initial_state_sha256": torch.load(refs[0]["path"], map_location="cpu", weights_only=False)["model_state_sha256"]}
    u.save(folder / "selection.json", result)
    return rows, result


@torch.no_grad()
def calibrate(data, membership, producer, producer_ref):
    """Historical calibration obtains all clean temperature-role branch logits on CPU."""
    producer.cpu().eval().requires_grad_(False)
    state = u.state_digest(producer)
    members = data.ids["temp_fit"]
    x, t, mask, y = data.store.batch("temp_fit", members, "clean")
    u.require(y.tolist() == membership["temp_fit"]["targets"] and mask.all().item(), "calibration roles/mask")
    _, logits = producer.branches(x, t, mask)
    u.require(torch.isfinite(logits).all().item(), "calibration logits nonfinite")
    prefix = {"split": "train", "role": "temp_fit", "seed":u.SEED, "producer": producer_ref,
              "ids_sha256": membership["temp_fit"]["ids_sha256"], "targets_sha256": membership["temp_fit"]["targets_sha256"]}
    stored = u.save(u.OUT / "temp_role_logits.pt", {**prefix, "logits": logits})
    fits = [temperature_fit(logits[:, i], y) for i in range(2)]
    u.require(state == u.state_digest(producer), "producer changed in calibration")
    result = {**prefix, "branch_logits": stored, "image": fits[0], "text": fits[1],
              "solver": "CPU fp64 golden section log T [-8,8]; 56 iterations; unity candidate"}
    ref = u.save(u.OUT / "temperature.json", result)
    producer.cuda()
    return torch.tensor([f["temperature"] for f in fits], dtype=torch.float64, device="cuda"), ref


def main():
    u.configure()
    u.deadline()
    u.OUT.mkdir(exist_ok=False)
    (u.OUT / "writer.lock").write_text(str(os.getpid()), encoding="ascii")
    data = u.Data(FeatureStore.open(run_root=Path(".")))
    membership = u.member_bindings(data.store)
    mem_ref = u.save(u.OUT / "private_membership.json", membership)
    source = {str(p):u.sha(p) for p in [Path("src/train_utils.py"), Path("src/train_qualification.py"),
               Path("src/replay_qualification.py"), Path("benchmark/fusion.py"), Path("model_pins.json"),
               Path("benchmark/vendor/src/robust_mm/training/regimes.py"), Path("feature_store/MANIFEST.json"),
               Path("src/feature_store.py")]}
    binding = {"role_sha256": u.ROLE_SHA, "members": mem_ref["sha256"], "source": source,
               "qualification_contract_sha256": u.sha("freeze.sha256"), "data_inventory_sha256": u.sha("staged_data.sha256"),
               "dataset": "fashion", "seed": u.SEED, "validation_label_indices_sha256": u.identity(u.VAL_CLASSES)}
    u.save(u.OUT / "base_binding.json", binding)
    major = int(np.bincount(membership["head_fit"]["targets"], minlength=142).argmax())
    logits = torch.zeros((8889,142))
    logits[:, major] = 1
    freq = u.score(logits, membership["validation"]["targets"])
    freq.pop("ce")  # hard argmax comparator; no fitted probabilistic CE forecast
    u.save(u.OUT / "frequency_baseline.json", {"construction": "head_fit modal class; lowest index on tie", **freq})
    histories, summaries = [], {}
    producer, temps, temp_ref = None, None, None
    with (u.OUT / "network_updates.csv").open("x", buffering=1, encoding="ascii", newline="") as ledger:
        ledger.write("arm,epoch,batch,arm_update,event\n")
        for arm in u.ARMS:
            u.progress("begin_arm", arm=arm)
            binds = binding if arm != "adaptive_dropout" else {
                **binding, "frozen_producer": summaries["late_clean"]["selected"], "temperatures": temp_ref}
            rows, report = train_arm(arm, data, membership, binds, producer, temps, freq["macro_f1"], ledger)
            histories.extend(rows)
            summaries[arm] = report
            if arm == "late_clean":
                producer, _ = u.load_checkpoint(report["selected"], arm, binding)
                producer.eval().requires_grad_(False)
                original = u.load_saved(report["validation_selected_output"])["logits"]
                reopened = u.evaluate(arm, producer, None, None, data, "clean")
                torch.testing.assert_close(reopened, original, rtol=1e-5, atol=1e-6)
                u.require(torch.equal(original.argmax(1), reopened.argmax(1)),
                          "producer selection replay failed; downstream fits prohibited")
                producer_digest = u.state_digest(producer)
                temps, temp_ref = calibrate(data, membership, producer, report["selected"])
    u.require(producer_digest == u.state_digest(producer), "frozen producer changed during adaptive fit")
    u.require(sum(r["updates"] for r in summaries.values()) <= 30000, "overall network update ceiling")
    u.save_csv(u.OUT / "history.csv", histories)
    control = {"arm":u.CONTROL,"seed":u.SEED,"producer":summaries["late_clean"]["selected"],"temperature_binding":temp_ref,
               "uses_temperature_in_predictions":False,"supervised_updates":0,
               "rule":"ordinary branch softmax averaged over available modalities then log(clamp_min(1e-15)); zero absent weight"}
    freeze = {"base": binding, "selections": summaries, "temperature": temp_ref, "producer_state_sha256": producer_digest,
              "deterministic_control":control,
              "frequency_baseline_macro_f1": freq["macro_f1"], "heldout_access":False}
    freeze_ref = u.save(u.OUT / "model_freeze.json", freeze)
    cell_folder = u.OUT / "condition_logits"
    cell_folder.mkdir()
    cells = []
    for arm in (*u.ARMS, u.CONTROL):
        binds = binding if arm != "adaptive_dropout" else {
            **binding, "frozen_producer": summaries["late_clean"]["selected"], "temperatures": temp_ref}
        model = None if arm == u.CONTROL else u.load_checkpoint(summaries[arm]["selected"], arm, binds)[0]
        for condition in u.CONDITIONS:
            logits = u.evaluate(arm, model, producer, temps, data, condition, width=256)
            metrics = u.score(logits, membership["validation"]["targets"])
            if condition == "clean":
                clean = metrics["macro_f1"]
                u.require(clean > 0, "own-clean retention undefined")
                if arm != u.CONTROL:
                    prev = u.load_saved(summaries[arm]["validation_selected_output"])["logits"]
                    epoch_replay = (logits if u.batch_size(arm) == 256 else
                                    u.evaluate(arm, model, producer, temps, data, condition))
                    torch.testing.assert_close(epoch_replay, prev, rtol=1e-5, atol=1e-6)
                    u.require(torch.equal(epoch_replay.argmax(1), prev.argmax(1)), "selected checkpoint replay differs")
                    u.progress("native_and_condition_width_comparison", arm=arm, selected=u.batch_size(arm),
                               condition_width=256, max_abs=float((logits-prev).abs().max()),
                               changed_argmax=int((logits.argmax(1)!=prev.argmax(1)).sum()))
            payload = u.save(cell_folder / f"{arm}_{condition}.pt", {"arm":arm, "seed":u.SEED, "condition":condition,
                             "split":"validation", "freeze_sha256":freeze_ref["sha256"],
                             "order_sha256": membership["validation"]["ids_sha256"],
                             "target_sha256": membership["validation"]["targets_sha256"], "logits": logits})
            cells.append({"arm": arm, "condition": condition, **metrics, "own_clean_retention":metrics["macro_f1"]/clean,
                          "path":payload["path"], "sha256":payload["sha256"]})
        u.progress("arm_validation_suite_complete", arm=arm)
    u.require(len(cells) == 126 and producer_digest == u.state_digest(producer), "terminal cell/producer integrity")
    u.save_csv(u.OUT / "validation_cells.csv", cells)
    u.save(u.OUT / "training_summary.json", {"selections": summaries, "network_updates":sum(r["updates"] for r in summaries.values()),
           "temperature_objective_calls":118, "validation_cells":len(cells), "freeze":freeze_ref,
           "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(), "gpu_peak_reserved_bytes":torch.cuda.max_memory_reserved(),
           "benchmark_models_reused":False, "heldout_access":False})
    u.progress("training_and_selection_complete")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if u.OUT.is_dir() and not (u.OUT / "TRAIN_ERROR.json").exists():
            u.save(u.OUT / "TRAIN_ERROR.json", {"type":type(exc).__name__, "error":str(exc), "time_unix":time.time(),
                   "trace":traceback.format_exc(), "automatic_retry":False})
        raise

