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
    sampler = TrainingRegimeSampler(dataset_id="fashion", regime=regime, run_seed=101,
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
                u.require(update < (4000 if role == "gate_fit" else 7000), "per-arm update ceiling")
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


def advance(epoch, score, best, best_epoch, stale):
    if epoch == 0:
        return best, best_epoch, stale
    if score > best:
        return score, epoch, 0
    return best, best_epoch, stale+1


def train_arm(arm, data, membership, binds, producer, temps, freq, ledger):
    folder = u.OUT / arm
    folder.mkdir()
    model = u.make_model(arm).cuda()
    assert arm == "adaptive_dropout"
    import random
    parent=Path(os.environ["D8_PARENT"])
    contract=u.read("CANDIDATE_CONTRACT.json")["candidate"]
    ck=contract["epoch_zero"]
    assert u.sha(parent/ck["path"])==ck["sha256"]
    init=torch.load(parent/ck["path"],map_location="cpu",weights_only=False)
    assert init["epoch"]==init["updates"]==0 and init["arm"]==arm and init["seed"]==101
    assert init["optimizer"]["state"]=={}
    model.load_state_dict(init["model"],strict=True)
    assert u.state_digest(model)==contract["initial_state"]==init["model_state_sha256"]
    schedule=u.read("input_schedule.json")
    previous=parent/"qualification"/arm
    frozen=u.state_digest(producer)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8)
    assert all(g=={k:v for k,v in saved.items() if k!="initial_lr"} and saved["initial_lr"]==1e-4 for g,saved in zip(opt.state_dict()["param_groups"],init["optimizer"]["param_groups"],strict=True))
    opt.load_state_dict(init["optimizer"])
    rng=init["rng"];random.setstate(rng["python"]);np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"]);torch.cuda.set_rng_state_all(rng["torch_cuda"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=0.)
    update, best_epoch, best, patience = 0, None, -1., 0
    rows, refs, outputs = [], [], []
    # Epoch-zero training diagnostic uses the same unfitted first-epoch inputs as epoch 1.
    for epoch in range(41):
        u.deadline()
        start = time.time()
        plan = epoch_plan(data, arm, max(epoch, 1))
        wanted={k:v for k,v in schedule[max(epoch,1)-1].items() if k not in ("epoch","matched_parent")}
        assert plan[-1]==wanted
        if epoch<=20:assert plan[-1]==u.read(previous/f"inputs_{epoch:02d}.json")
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
        assert u.state_digest(producer)==frozen and not producer.training and not any(p.requires_grad for p in producer.parameters())
        if epoch==0:
            old=torch.load(previous/"epoch_00_validation.pt",map_location="cpu",weights_only=False)
            assert old["order_sha256"]==membership["validation"]["ids_sha256"] and old["target_sha256"]==membership["validation"]["targets_sha256"]
            torch.testing.assert_close(val_logits,old["logits"],rtol=1e-5,atol=1e-6)
            assert torch.equal(val_logits.argmax(1),old["logits"].argmax(1))
        val = u.score(val_logits, membership["validation"]["targets"])
        best,best_epoch,patience=advance(epoch,val["macro_f1"],best,best_epoch,patience)
        prefix = f"epoch_{epoch:02d}"
        output = u.save(folder / (prefix + "_validation.pt"), {
            "arm": arm, "seed": 101, "epoch": epoch, "condition": "clean", "split": "validation",
            "order_sha256": membership["validation"]["ids_sha256"],
            "target_sha256": membership["validation"]["targets_sha256"], "logits": val_logits})
        ref = u.save(folder / (prefix + ".pt"), {
            "arm": arm, "seed": 101, "epoch": epoch, "bindings": binds, "model": model.state_dict(),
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
        if patience >= (5 if arm == "adaptive_dropout" else 21):
            break
    selected, last = rows[best_epoch], rows[-1]
    horizon = best - max(r["validation_macro_f1"] for r in rows[1:31]) if last["epoch"] == 40 else None
    flags = {"selected_first_max_at_epoch40": best_epoch == 40, "gain_after30_gt_005":
             None if horizon is None else horizon > .005, "gain_over_epoch0_nonpositive":
             best <= rows[0]["validation_macro_f1"], "not_above_frequency_baseline": best <= freq,
             "no_training_ce_reduction": min(r["train_ce"] for r in rows[1:]) >= rows[0]["train_ce"],
             "weak_prediction_class_coverage": selected["validation_predicted_distinct_on_basis"] < 66 or
             selected["validation_correct_distinct_on_basis"] < 66}
    result = {"arm": arm, "selected_epoch": best_epoch, "selected_metric": best, "last_epoch": last["epoch"],
              "last_metric": last["validation_macro_f1"], "selected": refs[best_epoch], "last": refs[-1],
              "gain_over_epoch0": best-rows[0]["validation_macro_f1"], "gain_best40_vs_best30": horizon,
              "selected_minus_last": best-last["validation_macro_f1"], "early_stopping": last["epoch"] < 40,
              "updates": update, "flags": flags, "validation_selected_output": outputs[best_epoch],
              "actual_initial_state_sha256": torch.load(refs[0]["path"], map_location="cpu", weights_only=False)["model_state_sha256"]}
    u.save(folder / "selection.json", result)
    return rows, result


