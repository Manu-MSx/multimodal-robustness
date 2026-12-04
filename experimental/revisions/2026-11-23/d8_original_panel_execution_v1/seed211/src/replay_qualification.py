"""Read committed outputs in a fresh process; repeat scoring and selected model forwards."""
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from feature_store import FeatureStore
import train_utils as u


def independent_metrics(array, y):
    x = array.numpy().astype("float64")
    u.require(np.isfinite(x).all() and x.shape == (8889, 142), "invalid replay validation logits")
    pred = x.argmax(axis=1)
    f1 = []
    for c in u.VAL_CLASSES:
        actual, guess = y == c, pred == c
        f1.append(2. * (actual & guess).sum() / (actual.sum() + guess.sum()))
    shifted = x - x.max(axis=1, keepdims=True)
    ce = (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]).mean()
    return float(np.mean(f1)), float(ce)


def close(a, b, tol=1e-12):
    u.require(abs(float(a) - float(b)) <= tol, f"saved and replayed values differ {a} vs {b}")


def check_output(payload, arm, condition, membership):
    u.require(payload["arm"] == arm and payload["condition"] == condition and payload["seed"] == u.SEED
              and payload["split"] == "validation" and payload["order_sha256"] == membership["ids_sha256"]
              and payload["target_sha256"] == membership["targets_sha256"], "wrong prediction context")


def validate_epochs(arm, summary, base, bind, mem, y):
    folder = u.OUT / arm
    scores, ce, maximum = [], [], summary["last_epoch"]
    for epoch in range(maximum+1):
        u.deadline()
        receipt = u.read(folder / f"epoch_{epoch:02d}_receipt.json")
        val = u.load_saved(receipt["validation_output"])
        check_output(val, arm, "clean", mem)
        f1, loss = independent_metrics(val["logits"], y)
        metrics = receipt["metrics"]
        close(f1, metrics["validation_macro_f1"])
        close(loss, metrics["validation_ce"])
        scores.append(f1)
        ce.append(loss)
        ck = u.load_saved(receipt["checkpoint"])
        u.require(ck["epoch"] == epoch == val["epoch"] and ck["arm"] == arm and ck["seed"] == u.SEED and
                  ck["bindings"] == bind and ck["validation_output"] == receipt["validation_output"]
                  and ck["next_epoch"] == epoch+1 and ck["next_batch"] == 0
                  and ck["updates"] == epoch*(100 if arm=="adaptive_dropout" else 350)
                  and ck["scheduler"]["last_epoch"] == epoch, "checkpoint cursor or provenance mismatch")
        u.require({"torch_cpu","torch_cuda","numpy","python"} == set(ck["rng"]) and len(ck["rng"]["torch_cuda"]) == 1,
                  "incomplete RNG state")
        u.require(all(torch.isfinite(v).all().item() for v in ck["model"].values()), "nonfinite saved checkpoint")
        osd = ck["optimizer"]
        u.require(len(osd["param_groups"]) == 1, "unexpected optimizer groups")
        opt = osd["param_groups"][0]
        u.require(opt["weight_decay"] == .01 and opt["eps"] == 1e-8 and tuple(opt["betas"]) == (.9,.999)
                  and len(osd["state"]) == (len(opt["params"]) if epoch else 0), "optimizer configuration/state")
        close(opt["lr"], .0001*(1 + math.cos(epoch*math.pi/20))/2)
        for s in osd["state"].values():
            u.require(int(s["step"].item()) == ck["updates"] and torch.isfinite(s["exp_avg"]).all().item()
                      and torch.isfinite(s["exp_avg_sq"]).all().item(), "AdamW moments/counters")
    winner = max(range(1, maximum+1), key=scores.__getitem__)
    u.require(winner == summary["selected_epoch"] and maximum >= 1 and maximum <= 20,
              "earliest maximum on trained epochs differs")
    close(scores[winner], summary["selected_metric"])
    close(scores[-1], summary["last_metric"])
    close(scores[winner]-scores[0], summary["gain_over_epoch0"])
    close(scores[winner]-scores[-1], summary["selected_minus_last"])
    u.require(summary["flags"]["selected_first_max_at_epoch20"] == (winner == 20), "cap flag differs")
    if maximum == 20:
        close(scores[winner]-max(scores[1:16]), summary["gain_best20_vs_best15"])
    else:
        u.require(arm == "adaptive_dropout" and maximum - winner == 5 and
                  summary["gain_best20_vs_best15"] is None, "unobserved horizon/stopping rule")
    return {"epochs_including_zero": len(scores), "selected_epoch": winner, "selected_f1": scores[winner],
            "last_epoch":maximum, "last_f1":scores[-1]}


def independent_forward(arm, states, temperatures, x, t, mask):
    """Use state tensors and explicit affine maps; do not call the trained module's forward."""
    def lin(value, sd, key):
        return F.linear(value, sd[key+".weight"], sd[key+".bias"])
    def mlp(value, sd, key):
        return lin(F.relu(lin(value, sd, key+".0")), sd, key+".2")
    state = states[arm] if arm != u.CONTROL else states["late_clean"]
    if arm.startswith("early"):
        zi = torch.where(mask[:, :1], lin(x, state, "image"), 0.)
        zt = torch.where(mask[:, 1:], lin(t, state, "text"), 0.)
        return mlp(torch.cat([zi, zt, mask.float()], dim=1), state, "classifier")
    prod = state if arm.startswith("late_") else states["late_clean"]
    zi = torch.where(mask[:, :1], lin(x, prod, "image.0"), 0.)
    zt = torch.where(mask[:, 1:], lin(t, prod, "text.0"), 0.)
    li, lt = lin(zi, prod, "image.1"), lin(zt, prod, "text.1")
    weights = mask.float() / mask.float().sum(1, keepdim=True)
    if arm.startswith("late_"):
        components = torch.stack([li.log_softmax(1), lt.log_softmax(1)], 1)
        return torch.logsumexp(components + weights.log().unsqueeze(2), 1)
    if arm == u.CONTROL:
        return (weights[:, :1]*li.softmax(1) + weights[:, 1:]*lt.softmax(1)).clamp_min(1e-15).log()
    pi, pt = (li.double()/temperatures[0]).softmax(1), (lt.double()/temperatures[1]).softmax(1)
    def reliability(p):
        entropy = -(p*p.clamp_min(1e-15).log()).sum(1)
        return (1-entropy/math.log(142)).clamp(0,1)
    features = torch.stack([reliability(pi)*mask[:,0], reliability(pt)*mask[:,1],
                           (pi-pt).abs().mean(1)*mask.all(1), mask[:,0], mask[:,1]],1).float()
    gate = mlp(features, state, "gate").masked_fill(~mask,-torch.inf).softmax(1)*mask.float()
    gate = torch.where(mask, gate/gate.sum(1,keepdim=True), 0.)
    return mlp(torch.cat([zi*gate[:,:1], zt*gate[:,1:]],1), state, "classifier")


def update_ledger(summary):
    counts, pending = {a:0 for a in u.ARMS}, None
    with (u.OUT / "network_updates.csv").open(newline="", encoding="ascii") as f:
        for r in csv.DictReader(f):
            arm, step, event = r["arm"], int(r["arm_update"]), r["event"]
            tid = arm, int(r["epoch"]), int(r["batch"]), step
            width = 100 if arm == "adaptive_dropout" else 350
            u.require(tid[1:3] == ((step-1)//width+1, (step-1)%width) and step == counts[arm]+1,
                      "noncontiguous attempted-update ledger")
            if event == "attempt":
                u.require(pending is None, "duplicate pending optimizer update")
                pending = tid
            else:
                u.require(event == "applied" and pending == tid, "unmatched applied optimizer update")
                pending = None
                counts[arm] += 1
    u.require(pending is None and counts == {a:summary[a]["updates"] for a in u.ARMS}
              and sum(counts.values()) <= 30000, "total optimizer accounting differs")
    return counts


def replay_qualification():
    u.configure()
    u.deadline()
    u.require(not (u.OUT / "qualification_replay.json").exists(), "immutable replay receipt already exists")
    store = FeatureStore.open(run_root=Path("."))
    data = u.Data(store)
    membership = u.member_bindings(store)
    u.require(u.read(u.OUT/"private_membership.json") == membership, "saved/reopened membership mismatch")
    mem = membership["validation"]
    y = np.array(mem["targets"], dtype=np.int64)
    freeze = u.read(u.OUT / "model_freeze.json")
    base, selections, t_ref = freeze["base"], freeze["selections"], freeze["temperature"]
    u.require(base["qualification_contract_sha256"] == u.sha("freeze.sha256") and
              base["data_inventory_sha256"] == u.sha("staged_data.sha256"), "changed staged source/data")
    u.require(base["seed"] == u.SEED, "misbound model freeze seed")
    control = freeze["deterministic_control"]
    u.require(control["producer"] == selections["late_clean"]["selected"] and
              control["temperature_binding"] == t_ref and control["supervised_updates"] == 0
              and control["uses_temperature_in_predictions"] is False, "misbound deterministic comparator")
    u.require(base["members"] == u.sha(u.OUT/"private_membership.json") and
              all(u.sha(p) == h for p,h in base["source"].items()), "input/source binding changed")
    u.require(u.sha(t_ref["path"]) == t_ref["sha256"], "temperature record changed")
    ts = u.read(t_ref["path"])
    u.require(ts["ids_sha256"] == membership["temp_fit"]["ids_sha256"] and
              ts["targets_sha256"] == membership["temp_fit"]["targets_sha256"] and
              ts["producer"] == selections["late_clean"]["selected"], "temperature/producer role binding")
    u.require(ts["seed"] == u.SEED and control["seed"] == u.SEED, "misbound calibration/control seed")
    branches = u.load_saved(ts["branch_logits"])
    u.require(branches["producer"] == ts["producer"] and branches["role"] == "temp_fit" and
              branches["ids_sha256"] == ts["ids_sha256"] and branches["targets_sha256"] == ts["targets_sha256"],
              "calibration-logit context differs")
    cal_y = torch.tensor(membership["temp_fit"]["targets"])
    for i, mod in enumerate(("image", "text")):
        branch = branches["logits"][:, i].double()
        close(F.cross_entropy(branch, cal_y).item(), ts[mod]["before_nll"])
        close(F.cross_entropy(branch/ts[mod]["temperature"], cal_y).item(), ts[mod]["after_nll"])
        u.require(ts[mod]["objective_calls"] == 59, "unexpected optimizer objective count")
    temps = [ts[m]["temperature"] for m in ("image","text")]
    states, audits = {}, {}
    for arm in u.ARMS:
        binds = base if arm != "adaptive_dropout" else {**base, "frozen_producer":ts["producer"], "temperatures":t_ref}
        audits[arm] = validate_epochs(arm, selections[arm], base, binds, mem, y)
        model, _ = u.load_checkpoint(selections[arm]["selected"], arm, binds)
        states[arm] = model.state_dict()
    counts = update_ledger(selections)
    with (u.OUT / "validation_cells.csv").open(newline="", encoding="utf8") as f:
        cells = list(csv.DictReader(f))
    u.require([(c["arm"],c["condition"]) for c in cells] == [(a,c) for a in (*u.ARMS,u.CONTROL) for c in u.CONDITIONS],
              "validation cell roster differs")
    majority = np.bincount(membership["head_fit"]["targets"],minlength=142).argmax()
    freq_f1 = float(np.mean([2*int((y==c).sum())/(len(y)+int((y==c).sum())) if c == majority else 0.
                             for c in u.VAL_CLASSES]))
    close(freq_f1, freeze["frequency_baseline_macro_f1"])
    per_arm = {}
    with torch.no_grad():
        for row in cells:
            u.deadline()
            arm, condition = row["arm"], row["condition"]
            payload = u.load_saved(row)
            check_output(payload, arm, condition, mem)
            u.require(payload["freeze_sha256"] == u.sha(u.OUT/"model_freeze.json"), "cell selection bindings")
            logits = payload["logits"]
            f1, ce = independent_metrics(logits, y)
            close(f1, row["macro_f1"])
            close(ce, row["ce"])
            if condition == "clean":
                per_arm[arm] = {"clean": f1, "max_abs_logit_error":0., "replayed_cells":0}
            close(f1/per_arm[arm]["clean"], row["own_clean_retention"])
            for i in range(0, len(y), 256):
                end = min(i+256, len(y))
                x,t,mask,_ = data.batch("validation", mem["ordered_ids"][i:end], condition)
                replay = independent_forward(arm, states, temps, x,t,mask).cpu()
                original = logits[i:end]
                torch.testing.assert_close(replay, original, rtol=1e-5, atol=1e-6)
                u.require(torch.equal(replay.argmax(1), original.argmax(1)), "selected forward changed a hard decision")
                err = float((replay-original).abs().max())
                per_arm[arm]["max_abs_logit_error"] = max(err, per_arm[arm]["max_abs_logit_error"])
            per_arm[arm]["replayed_cells"] += 1
            if condition == u.CONDITIONS[-1]:
                u.progress("independent_forward_replay", arm=arm)
    u.save(u.OUT/"qualification_replay.json", {"state":"complete", "scope":"validation_only",
           "heldout_access":False, "network_updates":counts, "trajectory_metrics":audits,
           "all_126_selected_checkpoint_forwards":per_arm, "reference":"explicit F.linear and independent gate/control equations",
           "metric_replay":"numpy one-vs-rest counts and shifted logsumexp CE; every epoch and condition",
           "rtol":1e-5, "atol":1e-6, "every_argmax_exact":True, "selected_temperatures_objective_replayed":2,
           "frequency_head_fit_prior_unchanged":True, "time_unix":time.time()})
    u.progress("independent_audit_complete")
    paths = sorted(p for p in u.OUT.rglob("*") if p.is_file())
    u.save(u.OUT/"PATH_MANIFEST.json", {"files":[{"path":p.as_posix(),"bytes":p.stat().st_size,"sha256":u.sha(p)}
                                              for p in paths], "manifest_excludes_itself":True})


if __name__ == "__main__":
    replay_qualification()

