"""CPU-only persistence and validation readout. Run with --project-root PATH [--pilot-root PATH].

Requires Python 3.10+, NumPy, PyArrow and PyTorch. No training, model evaluation,
or GPU allocation. Trusted checkpoint payloads are deserialized only after SHA checks.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


PILOT_REL = Path("results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1")
REVIEW_INVENTORY_SHA = "94fa4cb03fbd31f0b2fcfe21412976e03aa0e474bbc82fe404474d036f9117f3"
ROSTER = {"fashion_lambda_0": ("fashion", 0.), "fashion_lambda_0p01": ("fashion", .01),
          "mmimdb_lambda_0": ("mmimdb", 0.), "mmimdb_lambda_1": ("mmimdb", 1.)}
POSITIVE = {"fashion": .01, "mmimdb": 1.}
BATCHES = {"fashion": 350, "mmimdb": 171}
TRAIN_COUNT = {"fashion": 22398, "mmimdb": 10887}
VAL_COUNT = {"fashion": 8889, "mmimdb": 2608}
GRID = (.3, .4, .5, .6, .7)
# Frozen validation-primary subset from src/robust_mm/evaluation/task_metrics.py.
FASHION_PRIMARY = tuple(i for i in range(142) if i not in (10, 26, 36, 46, 54, 61, 79, 93, 106, 123))
LABEL_MAP_SHA = {"fashion": "e41df3daa6efd2a6c1e3a1559a10219051f26ffebb21236aa38854c8b2f8ee08",
                 "mmimdb": "6b396700e9df16bebc78547e535f8eccd7c076ddb4dc1783bb501a4dcc0c145c"}
# Sorted (validation ID, projected target) rows from the accepted processed metadata.
VAL_TARGET_SHA = {"fashion": "1b63ae98ddb763462e8d0b29b057060d0ce0e3059eaff220647fe23639fcc68b",
                  "mmimdb": "efb8e5df98c7bd5cf4544a40dad956568455c97cb7d446ffd3052d14f6ec234d"}
LOSS = ("task_loss", "raw_alignment_batch_mean", "weighted_alignment_batch_mean", "logged_total_loss")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def checked_bytes(path, digest):
    data = path.read_bytes()
    require(sha(data) == digest, f"SHA-256 mismatch at {path}")
    return data


def peak(history, cap):
    return max(history[:cap + 1], key=lambda h: h["validation_macro_f1"])


def learning_rate(completed_epoch):
    phase = 75 + (completed_epoch - 75) / 2
    return .0001 * (1 + math.cos(math.pi * phase / 100)) / 2


def close(left, right, label, atol=1e-12):
    require(math.isclose(left, right, rel_tol=0., abs_tol=atol), f"{label}: {left} vs {right}")


def targets_for(project, dataset):
    import pyarrow.parquet as pq
    root = project / "data/processed" / dataset
    labels = json.loads(checked_bytes(root / "label_map.json", LABEL_MAP_SHA[dataset]))
    key = "label_index" if dataset == "fashion" else "target_vector"
    data = pq.read_table(root / "metadata.parquet", columns=["sample_id", "split", key],
                         filters=[("split", "=", "validation")]).to_pydict()
    require(set(data["split"]) == {"validation"}, "Unexpected metadata split")
    values = data[key]
    if dataset == "mmimdb":
        indices = labels["historical_gmu_modeling_projection"]["raw_indices"]
        values = [[int(row[i]) for i in indices] for row in values]
    else:
        require(set(values) == set(FASHION_PRIMARY), "Fashion validation primary labels")
    target = dict(zip(data["sample_id"], values))
    require(len(data["sample_id"]) == len(target) == VAL_COUNT[dataset], f"{dataset} metadata ID count")
    serialized = json.dumps(sorted(target.items()), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    require(sha(serialized.encode()) == VAL_TARGET_SHA[dataset], f"{dataset} ID/target identity")
    return target


def macro_f1(tp, support, predicted):
    denominator = support + predicted
    per_label = np.divide(2 * tp, denominator, out=np.zeros(tp.shape, dtype=np.float64), where=denominator != 0)
    return float(per_label.mean())


def score_logits(dataset, logits, target):
    logits = np.asarray(logits, dtype=np.float64)
    target = np.asarray(target)
    width = 142 if dataset == "fashion" else 23
    require(logits.shape == (len(target), width) and len(target) > 0 and np.isfinite(logits).all(),
            f"{dataset} logit dimensions or nonfinite values")
    if dataset == "fashion":
        require(target.shape == (len(logits),) and target.dtype.kind in "iu"
                and ((target >= 0) & (target < width)).all(), "Fashion target")
        prediction = logits.argmax(axis=1)
        tp = np.bincount(target[prediction == target], minlength=width)
        counts = [v[list(FASHION_PRIMARY)] for v in
                  (tp, np.bincount(target, minlength=width), np.bincount(prediction, minlength=width))]
        return macro_f1(*counts), None, []
    require(dataset == "mmimdb" and target.shape == logits.shape and np.isin(target, [0, 1]).all(),
            "MM-IMDb projected target")
    # Stable sigmoid in float64 with the same >= boundary as the frozen evaluator.
    exp_neg_abs = np.exp(-np.abs(logits))
    probability = np.where(logits >= 0, 1. / (1. + exp_neg_abs), exp_neg_abs / (1. + exp_neg_abs))
    support = target.sum(axis=0)
    trace = []
    for threshold in GRID:
        prediction = probability >= threshold
        trace.append(macro_f1((prediction & target.astype(bool)).sum(axis=0), support, prediction.sum(axis=0)))
    best = trace.index(max(trace))
    return trace[best], GRID[best], trace


def validate_predictions(payload, row, dataset, ctx, order_sha, reference):
    epoch = row["completed_epoch"]
    require(payload["completed_epoch"] == epoch and payload["context_id"] == ctx
            and payload["held_out_test_accessed"] is False, f"{ctx}/{epoch} validation identity")
    ids = payload["sample_ids"]
    require(set(ids) == set(reference) and len(ids) == len(reference), f"{ctx}/{epoch} validation membership")
    require(sha("".join(v + "\n" for v in ids).encode()) == order_sha, f"{ctx}/{epoch} validation order")
    target = np.asarray([reference[i] for i in ids])
    require(np.array_equal(target, np.asarray(payload["targets"])), f"{ctx}/{epoch} validation target mismatch")
    score, threshold, trace = score_logits(dataset, np.asarray(payload["logits"]), target)
    require(payload["threshold"] == row["validation_threshold"] == threshold, f"{ctx}/{epoch} threshold")
    close(score, row["validation_macro_f1"], f"{ctx}/{epoch} independently rescored validation")
    close(score, payload["validation_macro_f1"], f"{ctx}/{epoch} saved prediction score")
    return trace


def trajectory(history, dataset, lam, policy):
    out = []
    for h in history:
        epoch = h["completed_epoch"]
        reused = "training_loss" in h
        task = h["training_loss"] if reused else h["task_training_loss"]
        raw = h["auxiliary_loss_mean"] if reused else h["raw_alignment_loss_mean"]
        weighted = (0. if epoch else None) if reused else h["weighted_alignment_loss_mean"]
        total = task if reused else h["total_training_loss"]
        out.append(dict(dataset=dataset, seed=101, alignment_lambda=lam, policy=policy, completed_epoch=epoch,
                        cumulative_optimizer_updates=epoch * BATCHES[dataset],
                        validation_macro_f1=h["validation_macro_f1"], validation_threshold=h["validation_threshold"],
                        lr_used=(history[epoch-1]["learning_rate_after_epoch"] if epoch else None),
                        lr_after=h["learning_rate_after_epoch"], task_loss=task, raw_alignment_batch_mean=raw,
                        weighted_alignment_batch_mean=weighted, logged_total_loss=total,
                        raw_alignment_example_mean=h.get("raw_alignment_loss_sample_weighted_mean"),
                        weighted_alignment_example_mean=h.get("weighted_alignment_loss_sample_weighted_mean")))
    return out


def weight_scope(epoch):
    return "arm" if epoch > 75 else ("parent" if epoch == 75 else "unavailable")


def readouts(curves):
    endpoints, trends = [], []
    for rows in curves:
        last = rows[-1]
        identity = {k: last[k] for k in ("dataset", "seed", "alignment_lambda", "policy")}
        for cap in (50, 75, 100, 115, 125):
            if cap >= len(rows):
                continue
            selected = peak(rows, cap)
            endpoints.append(dict(identity, cap=cap, cap_updates=rows[cap]["cumulative_optimizer_updates"],
                                  first_peak_epoch=selected["completed_epoch"], selected_f1=selected["validation_macro_f1"],
                                  selected_threshold=selected["validation_threshold"], last_f1=rows[cap]["validation_macro_f1"],
                                  last_threshold=rows[cap]["validation_threshold"],
                                  selected_minus_last=selected["validation_macro_f1"]-rows[cap]["validation_macro_f1"]))
        for start, end in ((75, 100), (100, 115), (115, 125), (100, 125), (75, 125)):
            if end >= len(rows):
                continue
            for field in ("validation_macro_f1", *LOSS):
                initial, terminal = rows[start][field], rows[end][field]
                trends.append(dict(identity, metric=field, from_epoch=start, to_epoch=end, start_value=initial,
                                   end_value=terminal, end_minus_start=terminal-initial))
    return endpoints, trends


def pair_contrasts(endpoints, positive=POSITIVE):
    index = {(r["dataset"], r["alignment_lambda"], r["policy"], r["cap"]): r for r in endpoints}
    rows = []
    for dataset, lam in positive.items():
        for cap in (100, 125):
            for name in ("selected", "last"):
                key = name + "_f1"
                ap, az = [index[dataset, c, "archived", 100][key] for c in (lam, 0.)]
                cp, cz = [index[dataset, c, "candidate", cap][key] for c in (lam, 0.)]
                rows.append(dict(dataset=dataset, seed=101, positive_lambda=lam, endpoint=name, candidate_cap=cap,
                                 archived_cap=100, additional_updates_per_arm=(cap-100)*BATCHES[dataset],
                                 archived_positive=ap, archived_zero=az, archived_contrast=ap-az,
                                 candidate_positive=cp, candidate_zero=cz, candidate_contrast=cp-cz,
                                 positive_arm_change=cp-ap, zero_arm_change=cz-az,
                                 contrast_change=(cp-cz)-(ap-az)))
    return rows


def check_row(row, history, dataset, coefficient):
    steps = BATCHES[dataset]
    e = len(history)
    require(row["completed_epoch"] == e and row["optimizer_updates"] == steps
            and row["full_batch_calls"] == steps-1 and row["tail_batch_calls"] == 1
            and row["alignment_loss_calls"] == steps and row["tail_pair_count"] == TRAIN_COUNT[dataset] % 64
            and row["training_sample_count"] == row["alignment_pair_count_total"] == TRAIN_COUNT[dataset]
            and row["validation_sample_count"] == VAL_COUNT[dataset], f"{dataset}/{e} batch accounting")
    require(row["validation_improved"] is (row["validation_macro_f1"] > peak(history, e-1)["validation_macro_f1"]),
            f"{dataset}/{e} strict improvement")
    require(row["learning_rate_before_epoch"] == history[-1]["learning_rate_after_epoch"], f"{dataset}/{e} LR continuity")
    close(row["learning_rate_before_epoch"], learning_rate(e-1), f"{dataset}/{e} LR used", 1e-18)
    close(row["learning_rate_after_epoch"], learning_rate(e), f"{dataset}/{e} LR after", 1e-18)
    for suffix in ("mean", "sample_weighted_mean"):
        raw = row["raw_alignment_loss_" + suffix]
        weighted = row["weighted_alignment_loss_" + suffix]
        require(0 <= row["raw_alignment_loss_min"] <= raw <= row["raw_alignment_loss_max"] < math.inf,
                f"{dataset}/{e} raw loss range")
        close(weighted, raw * coefficient, f"{dataset}/{e} weighted alignment {suffix}")
    require(row["task_training_loss"] >= 0 and row["total_training_loss"] >= 0, f"{dataset}/{e} training losses")
    close(row["total_training_loss"], row["task_training_loss"] + row["weighted_alignment_loss_sample_weighted_mean"],
          f"{dataset}/{e} sample-weighted objective", 2e-6)


def tensor_schema(state):
    return {k: (tuple(v.shape), str(v.dtype)) for k, v in state.items()}


def check_checkpoint(ck, identity, history, steps, schema):
    e = len(history)-1
    ctx = identity["context_id"]
    require(ck["schema"] == {"name": "d2_pilot_checkpoint", "version": 1}
            and ck["completed_epoch"] == e and ck["context_identity"] == identity and ck["history"] == history
            and ck["held_out_test_accessed"] is False, f"{ctx}/{e} checkpoint context, epoch or history")
    best = peak(history, e)
    require((ck["best_epoch"], ck["best_validation_macro_f1"], ck["best_threshold"]) ==
            (best["completed_epoch"], best["validation_macro_f1"], best["validation_threshold"]), f"{ctx}/{e} selection")
    rate = history[-1]["learning_rate_after_epoch"]
    require(ck["scheduler_state"] == {"name": "stretched_cosine_tail_v1", "last_epoch": e, "_last_lr": [rate]},
            f"{ctx}/{e} checkpoint scheduler")
    optimizer = ck["optimizer_state"]
    group, = optimizer["param_groups"]
    require((group["lr"], group["initial_lr"], tuple(group["betas"]), group["eps"], group["weight_decay"], group["amsgrad"])
            == (rate, 1e-4, (.9, .999), 1e-8, .01, False), f"{ctx}/{e} AdamW group")
    model = ck["model_state"]
    require(tensor_schema(model) == schema and len(model) == len(group["params"]) == 8
            and set(optimizer["state"]) == set(group["params"]), f"{ctx}/{e} parameter inventory")
    for p, tensor in zip(group["params"], model.values()):
        state = optimizer["state"][p]
        require(float(state["step"]) == e*steps and set(state) == {"step", "exp_avg", "exp_avg_sq"},
                f"{ctx}/{e} AdamW state")
        require(np.isfinite(tensor.numpy()).all(), f"{ctx}/{e} model weights")
        for name in ("exp_avg", "exp_avg_sq"):
            moment = state[name].numpy()
            require(moment.shape == tuple(tensor.shape) and np.isfinite(moment).all(), f"{ctx}/{e} {name}")
    rng = ck["rng_state"]
    require(set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"} and len(rng["torch_cuda"]) == 1
            and rng["torch_cpu"].numel() > 0 and rng["torch_cuda"][0].numel() > 0, f"{ctx}/{e} RNG")


def descriptor(arm, epoch, checkpoints):
    scope = weight_scope(epoch)
    if scope == "parent":
        path, digest = arm["parent_path"], arm["parent_sha256"]
    elif scope == "arm":
        path, digest = f"epochs/{epoch:03d}/checkpoint.pt", checkpoints[epoch]
    else:
        path, digest = None, None
    return dict(scope=scope, path=path, sha256=digest, completed_epoch=epoch)


def torch_payload(data):
    import torch
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def audit_arm(project, pilot, arm, frozen, contract_sha, gate_binding, complete_sha, reference):
    aid = arm["arm_id"]
    ctx, dataset, coefficient = arm["child_context_id"], arm["dataset"], arm["alignment_lambda"]
    steps = BATCHES[dataset]
    root = pilot / "runs" / aid
    history_path, parent_path = project / arm["history_path"], project / arm["parent_path"]
    require(parent_path.resolve().is_relative_to(project) and history_path.resolve().is_relative_to(project)
            and history_path.parent.name == frozen["source_records"].split("/")[-1]
            and (dataset, coefficient) == ROSTER[aid] and arm["seed"] == 101 and arm["steps_per_epoch"] == steps
            and ctx != frozen["source_context"] and arm["source_context"] == frozen["source_context"]
            and arm["parent_sha256"] == frozen["checkpoints"]["periodic/epoch_075.pt"]["sha256"],
            f"{aid} arm/parent binding")
    archive = json.loads(checked_bytes(history_path, frozen["history_sha256"]))
    raw_identity = json.loads(checked_bytes(history_path.with_name("context_identity.json"), frozen["context_identity_sha256"]))
    if not parent_path.is_file():
        if "cpu_inspection" in frozen:
            parent_path = pilot.parent / "d2_convergence_review" / frozen["cpu_inspection"]["local_file"]
        else:
            parent_path = project / "tmp/d2_pilot_parent_check" / f"{dataset}_epoch075.pt"
    parent = torch_payload(checked_bytes(parent_path, arm["parent_sha256"]))
    schema = tensor_schema(parent["model_state"])
    require(parent["completed_epoch"] == 75 and parent["history"] == archive[:76]
            and parent["context_identity"] == raw_identity and parent["held_out_test_accessed"] is False,
            f"{aid} parent physical checkpoint")
    require([r["completed_epoch"] for r in archive] == list(range(101)) and peak(archive, 100)["completed_epoch"]
            == frozen["best_epoch"], f"{aid} historical epochs and selection")
    identity = read(root / "identity.json")
    identity_sha = sha((root / "identity.json").read_bytes())
    require(identity["arm"] == arm and identity["context_id"] == ctx and identity["parent_context_identity"] == raw_identity
            and identity["parent_scheduler_state"] == parent["scheduler_state"] and identity["held_out_test_accessed"] is False
            and identity["execution_binding_sha256"] == gate_binding and identity["contract_sha256"] == contract_sha
            and identity["runner_sha256"] == sha((pilot / "pilot_runner.py").read_bytes()), f"{aid} child identity")
    history = json.loads(checked_bytes(root / "prefix_history.json", identity["prefix_history_sha256"]))
    require(history == archive[:76] and peak(history, 75)["completed_epoch"] ==
            (75 if dataset == "fashion" else (63 if coefficient == 0. else 66)), f"{aid} pre-fork maximum")
    del parent
    result = json.loads(checked_bytes(root / "result.json", complete_sha))
    require(result["context_identity_sha256"] == identity_sha and result["context_id"] == ctx, f"{aid} result identity")
    journal = root / "epochs"
    require({p.name for p in journal.iterdir()} == {f"{e:03d}" for e in range(76, 126)}, f"{aid} epoch inventory")
    chain, prediction_rows, commits, checkpoints = arm["parent_sha256"], [], [], {}
    for e in range(76, 126):
        directory = journal / f"{e:03d}"
        files = {"intent.json", "row.json", "validation.pt", "checkpoint.pt"}
        require({p.name for p in directory.iterdir()} == files | {"commit.json"}, f"{aid}/{e} file inventory")
        commit_bytes = (directory / "commit.json").read_bytes()
        commit = json.loads(commit_bytes)
        expected = dict(context_id=ctx, completed_epoch=e, identity_sha256=identity_sha, parent_sha256=arm["parent_sha256"],
                        previous_commit_sha256=chain, reserved_optimizer_updates=steps)
        require(set(commit["files"]) == files and {k:v for k,v in commit.items() if k != "files"} == expected,
                f"{aid}/{e} commit chain")
        digests = commit["files"]
        require(json.loads(checked_bytes(directory / "intent.json", digests["intent.json"])) == expected,
                f"{aid}/{e} update reservation")
        row = json.loads(checked_bytes(directory / "row.json", digests["row.json"]))
        check_row(row, history, dataset, coefficient)
        history.append(row)
        payload = torch_payload(checked_bytes(directory / "validation.pt", digests["validation.pt"]))
        require(payload["schema"] == {"name": "d2_pilot_validation_logits", "version": 1}, f"{aid}/{e} validation schema")
        scores = validate_predictions(payload, row, dataset, ctx, frozen["validation_order_sha256"], reference)
        prediction_rows.append(dict(arm_id=aid, epoch=e, validation_count=len(reference),
                                    validation_order_sha256=frozen["validation_order_sha256"],
                                    canonical_target_sha256=VAL_TARGET_SHA[dataset], label_map_sha256=LABEL_MAP_SHA[dataset],
                                    validation_macro_f1=row["validation_macro_f1"], threshold=row["validation_threshold"],
                                    **{f"macro_f1_at_{t}": s for t,s in zip(GRID, scores or [None]*5)}))
        ck = torch_payload(checked_bytes(directory / "checkpoint.pt", digests["checkpoint.pt"]))
        check_checkpoint(ck, identity, history, steps, schema)
        chain = sha(commit_bytes)
        checkpoints[e] = digests["checkpoint.pt"]
        commits.append(dict(arm_id=aid, epoch=e, commit_sha256=chain, **digests))
    best, last = peak(history, 125), history[-1]
    expected = dict(state="complete", dataset=dataset, seed=101, alignment_lambda=coefficient, completed_epoch=125,
                    optimizer_updates=50*steps, best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
                    selected_threshold=best["validation_threshold"], last_validation_macro_f1=last["validation_macro_f1"],
                    last_threshold=last["validation_threshold"], last_commit_sha256=chain,
                    selected_checkpoint=descriptor(arm, best["completed_epoch"], checkpoints),
                    last_checkpoint=descriptor(arm, 125, checkpoints), held_out_test_accessed=False)
    require(all(result.get(k) == v for k,v in expected.items()) and set(expected) <= set(result), f"{aid} final result")
    curves = [trajectory(h, dataset, coefficient, policy) for policy,h in (("archived", archive), ("candidate", history))]
    endpoints, trends = readouts(curves)
    # The authorized model-availability decision applies from the predeclared fork (75) onward.
    for r in endpoints:
        e = r["first_peak_epoch"]
        if r["policy"] == "candidate" and r["cap"] >= 75:
            d = descriptor(arm, e, checkpoints)
            r.update(selected_weight_scope=d["scope"], selected_weight_path=d["path"], selected_weight_sha256=d["sha256"])
        elif r["policy"] == "archived" and r["cap"] == 100:
            d = frozen["checkpoints"]["best.pt"]
            r.update(selected_weight_scope="archived inventory", selected_weight_path=d["path"], selected_weight_sha256=d["sha256"])
        else:
            r.update(selected_weight_scope="score only", selected_weight_path=None, selected_weight_sha256=None)
    return curves, endpoints, trends, prediction_rows, commits


def report(endpoints, comparisons, trends):
    names = {"fashion": "Fashion", "mmimdb": "MM-IMDb"}
    def signed(x):
        return f"{x:+.6f}"
    def table(rows):
        return "\n".join("| " + " | ".join(r) + " |" for r in rows)

    contrast_table = [["Dataset", "Candidate cap", "Endpoint", "Archived λ+ − 0", "Candidate λ+ − 0", "Change"],
                      ["---", "---:", "---", "---:", "---:", "---:"]]
    for r in comparisons:
        contrast_table.append([names[r["dataset"]], str(r["candidate_cap"]), r["endpoint"],
                               *[signed(r[k]) for k in ("archived_contrast", "candidate_contrast", "contrast_change")]])
    lines = ["# D2 late-budget validation pilot", "",
             "Four seed-101 branches completed the prespecified 50-epoch tail. Fashion λ = 0.01 and MM-IMDb λ = 1 "
             "each have their own matched λ = 0 control. All scores below are outer-validation Macro-F1.", "",
             "## Alignment versus zero", "",
             "At epoch 100 the two schedules have equal optimizer-update counts. The comparison at candidate epoch 125 "
             "includes 25 additional epochs, 8,750 extra updates per Fashion arm and 4,275 per MM-IMDb arm. "
             "Selection at 125 also considers 25 additional validation observations.", "", table(contrast_table), ""]
    for dataset in POSITIVE:
        subset = {(r["candidate_cap"], r["endpoint"]): r for r in comparisons if r["dataset"] == dataset}
        txt = []
        for cap in (100, 125):
            s, t = subset[cap,"selected"], subset[cap,"last"]
            txt.append(f"Through {cap}, the selected contrast changed by {signed(s['contrast_change'])} "
                       f"and the terminal contrast changed by {signed(t['contrast_change'])}.")
            if (s["candidate_contrast"] > 0) != (s["archived_contrast"] > 0):
                txt.append(f"The selected ordering {'favors the positive coefficient' if s['candidate_contrast'] > 0 else 'no longer favors the positive coefficient'} at that cap.")
        lines += [f"**{names[dataset]}.** " + " ".join(txt), ""]

    endpoint_table = [["Dataset", "λ", "Policy", "Cap", "Selected", "First peak", "Last", "Selected − last", "Best / last threshold", "Selected weights"],
                      ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---", "---"]]
    for r in endpoints:
        if (r["policy"] == "archived" and r["cap"] != 100) or r["cap"] == 50:
            continue
        threshold = "—" if r["selected_threshold"] is None else f"{r['selected_threshold']:.1f} / {r['last_threshold']:.1f}"
        endpoint_table.append([names[r["dataset"]], f"{r['alignment_lambda']:g}", r["policy"], str(r["cap"]),
                               f"{r['selected_f1']:.6f}", str(r["first_peak_epoch"]), f"{r['last_f1']:.6f}",
                               f"{r['selected_minus_last']:.6f}", threshold, r["selected_weight_scope"]])
    lines += ["## Checkpoint selection and late peaks", "", table(endpoint_table), "",
              "Selection includes the shared 0–75 prefix and retains the first maximum. Fashion's two prefix maxima "
              "have epoch-75 weights. The MM-IMDb prefix maxima at epochs 63 (λ = 0) and 66 (λ = 1) have "
              "recorded scores and thresholds only. The endpoint table records model availability at each candidate cap. "
              "The full endpoint CSV also includes descriptive scores through epoch 50. [Endpoint records](endpoints.csv)", ""]
    for dataset in POSITIVE:
        branches = [r for r in endpoints if r["dataset"] == dataset and r["policy"] == "candidate" and r["cap"] == 125]
        lines += [f"{names[dataset]} first attained its full-budget maxima " +
                  " and ".join(f"at epoch {r['first_peak_epoch']} for λ = {r['alignment_lambda']:g} "
                               f"({125-r['first_peak_epoch']} epochs before the cap)" for r in branches) + ".", ""]
    trend_table = [["Dataset", "λ", "Policy", "Epochs", "Δ F1", "Δ task", "Δ raw alignment", "Δ weighted alignment", "Δ logged total"],
                   ["---", "---:", "---", "---", "---:", "---:", "---:", "---:", "---:"]]
    data = {}
    for r in trends:
        key = tuple(r[k] for k in ("dataset", "alignment_lambda", "policy", "from_epoch", "to_epoch"))
        data.setdefault(key, {})[r["metric"]] = r["end_minus_start"]
    for (dataset, coefficient, policy, start, end), changes in data.items():
        if (start, end) in ((75,100), (100,125), (115,125)):
            trend_table.append([names[dataset], f"{coefficient:g}", policy, f"{start}–{end}",
                                *[signed(changes[k]) for k in ("validation_macro_f1", *LOSS)]])
    lines += ["## Training objective and validation movement", "", table(trend_table), "",
              "Loss changes use the logged per-epoch values. Task and total loss are example-weighted means. Raw and "
              "weighted alignment columns are means over batches, including the shorter final batch. New epochs also "
              "record example-weighted alignment for the independent total-objective check. The zero controls computed "
              "the genuine alignment loss at every update. [Full trajectories](trajectories.csv) · [Interval changes](late_changes.csv)", "",
              "## Scientific disposition", "",
              "**B3 and D2 are partially answered.** The equal-update comparison measures sensitivity to the prespecified "
              "tail schedule for these two seed-101 pairs. The longer-budget comparison measures the joint change in "
              "schedule, update count and validation-selection opportunities. Seed 101 contributed to the earlier recipe "
              "choice. A single pair per dataset cannot estimate across-seed variation or settle the mechanism behind "
              "the original protocol differences. General convergence across five seeds, other coefficients and schedules "
              "remains unresolved. N24News received no additional epochs.", "",
              "**D1 text convergence remains unresolved.** Its proposed cap-75 diagnostic needs a separate manager "
              "decision. C4 numerical evidence was previously accepted and Section 6.3 integration remains pending. "
              "The authorized pilot ends after these four branches and the persistence audit.", "",
              "All 200 new validation tensors and checkpoints were reopened. The audit independently checked ID order, "
              "projected targets, label maps, predictions, grid ties, selections, schedule, optimizer steps, first peaks "
              "and artifact SHA-256 links. [Prediction checks](validation_rescore.csv) · "
              "[Epoch file digests](epoch_commits.csv) · [Paired arm changes](paired_contrasts.csv)", ""]
    return "\n".join(lines)


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def publish(path, content):
    if path.exists():
        require(path.is_file() and path.read_bytes() == content, f"Existing immutable audit output differs: {path}")
        return
    # A failed write can be retried without leaving a partial final product.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    require(path.read_bytes() == content, f"Audit write verification failed: {path}")


def main(project, pilot):
    project, pilot = project.resolve(), pilot.resolve()
    require(pilot == (project/PILOT_REL).resolve(), "Audit writes require the designated pilot namespace")
    complete = read(pilot / "training_complete.json")
    require(complete["state"] == "complete" and complete["optimizer_updates"] == 52100
            and complete["held_out_test_accessed"] is False and set(complete["result_sha256"]) == set(ROSTER),
            "Four completed branches and 52,100 updates are required")
    contract = read(pilot / "contract.json")
    contract_sha = sha((pilot/"contract.json").read_bytes())
    preflight = read(pilot / "preflight.json")
    binding = preflight["execution_binding_sha256"]
    stable = {k:v for k,v in preflight.items() if k not in ("status", "execution_binding_sha256", "host_memory_bytes")}
    stable_sha = sha(json.dumps(stable, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    require(preflight["status"] == "PASS" and preflight["held_out_test_accessed"] is False
            and preflight["contract_sha256"] == contract_sha and complete["execution_binding_sha256"] == binding == stable_sha
            and set(preflight["parents"]) == set(ROSTER), 
            "Preflight binding")
    inventory = json.loads(checked_bytes(pilot/"authority/resume_inventory.json", REVIEW_INVENTORY_SHA))
    frozen = {r["source_context"]: r for r in inventory["runs"]}
    arms = contract["arms"]
    require(len(arms) == 4 and {a["arm_id"] for a in arms} == set(ROSTER)
            and len({a["child_context_id"] for a in arms}) == 4
            and {p.name for p in (pilot/"runs").iterdir()} == set(ROSTER), "Fixed four-arm roster")
    reference = {d: targets_for(project,d) for d in POSITIVE}
    endpoints, changes, validation, commits, trajectories = [], [], [], [], []
    for arm in sorted(arms, key=lambda a: a["arm_id"]):
        cid = arm["source_context"]
        archived = frozen[cid]
        token = arm["arm_id"].split("_lambda_")[-1]
        require(arm["logical_context"] == archived["logical_context"] == f"d2-sweep.v1::{arm['dataset']}::seed-101::lambda-{token}"
                and arm["history_sha256"] == archived["history_sha256"] and arm["identity_sha256"] == archived["context_identity_sha256"]
                and arm["pair_initialization_sha256"] == archived["pair_initialization_sha256"], f"{cid} physical source mapping")
        curve, caps, delta, scores, ledger = audit_arm(project, pilot, arm, archived, contract_sha, binding,
                                                       complete["result_sha256"][arm["arm_id"]], reference[arm["dataset"]])
        endpoints.extend(caps)
        changes.extend(delta)
        validation.extend(scores)
        commits.extend(ledger)
        for h in curve:
            trajectories.extend(h)
        print(f"Verified {arm['arm_id']}, epochs 76–125", flush=True)
    require(len(trajectories) == 908 and len(commits) == len(validation) == 200, "Incomplete trajectories or commits")
    comparisons = pair_contrasts(endpoints)
    products = {"trajectories.csv": csv_bytes(trajectories), "endpoints.csv": csv_bytes(endpoints),
                "late_changes.csv": csv_bytes(changes), "paired_contrasts.csv": csv_bytes(comparisons),
                "validation_rescore.csv": csv_bytes(validation), "epoch_commits.csv": csv_bytes(commits),
                "MANAGER_REPORT.md": report(endpoints, comparisons, changes).encode()}
    output = pilot / "audit"
    output.mkdir(exist_ok=True)
    require(not output.is_symlink() and output.resolve().parent == pilot, "Audit output namespace")
    for name, data in products.items():
        publish(output / name, data)
    manifest = dict(status="PASS", held_out_test_accessed=False, new_epochs_verified=200, optimizer_updates=52100,
                    candidate_curve_rows=504, archived_curve_rows=404, new_predictions_rescored=sum(VAL_COUNT.values())*100,
                    comparisons=len(comparisons), findings="MANAGER_REPORT.md",
                    source_sha256=sha(Path(__file__).read_bytes()), contract_sha256=contract_sha,
                    preflight_sha256=sha((pilot/"preflight.json").read_bytes()),
                    training_complete_sha256=sha((pilot/"training_complete.json").read_bytes()),
                    frozen_resume_inventory_sha256=REVIEW_INVENTORY_SHA, execution_binding_sha256=binding,
                    arm_result_sha256=complete["result_sha256"], label_map_sha256=LABEL_MAP_SHA,
                    canonical_validation_target_sha256=VAL_TARGET_SHA,
                    files={name: {"bytes":len(data), "sha256":sha(data)} for name,data in products.items()})
    publish(output/"audit_manifest.json", json_bytes(manifest))
    print(f"Verified {output/'audit_manifest.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--pilot-root", "--output-root", dest="pilot_root", type=Path)
    args = parser.parse_args()
    main(args.project_root, args.pilot_root or args.project_root/PILOT_REL)
