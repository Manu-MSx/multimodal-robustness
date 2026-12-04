"""Audit committed Fashion cap-75 evidence on CPU. No model fitting or inference."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


NS = Path("results/supervisor_revisions/2026-11-20/d1_text_budget_diagnostic_v1")
ORIGINAL = Path("results/supervisor_revisions/2026-11-18/priority4/d1_validation_training")
ARCHIVE_ID = "p4.d1::fashion::seed-17::text_unimodal::lr-1e-3::cap-50"
ARCHIVE_SHA = {
    "d1_validation_curves.csv": "4697aee8689622c38bc1a305473a5b950ef0f6ee4f4bd58ab7757a673ac2bd6e",
    "d1_context_results.csv": "3d419f20e833f232d463c6059762cf4d62a6562d5f79c73595acf7d2f2fc6866",
}
LABEL_MAP_SHA = "e41df3daa6efd2a6c1e3a1559a10219051f26ffebb21236aa38854c8b2f8ee08"
TARGET_SHA = "1b63ae98ddb763462e8d0b29b057060d0ce0e3059eaff220647fe23639fcc68b"
TRAIN_ORDER = "3ec32d40473c9fa5a1b7fe2313e519e9e9ff5de3f275a939d57732ebf7cbbc6b"
VALIDATION_ORDER = "0ad77114f0949ae6917894f3b5525196d6fa5c6fab669edca912f2d4d2f279b2"
PRIMARY = [i for i in range(142) if i not in (10, 26, 36, 46, 54, 61, 79, 93, 106, 123)]
HEAD = {"projection.weight": (256, 768), "projection.bias": (256,),
        "classifier.weight": (142, 256), "classifier.bias": (142,)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    data = path.read_bytes()
    require(sha(data) == digest, f"SHA-256 mismatch at {path}")
    return data


def read(path):
    return json.loads(path.read_bytes())


def close(a, b, name, atol=1e-12):
    require(math.isclose(a, b, rel_tol=0, abs_tol=atol), f"{name}: {a} versus {b}")


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def cosine(epoch, cap):
    return .0005 * (1 + math.cos(math.pi * epoch / cap))


def peak(history, cap):
    require(0 < cap <= len(history), "truncated history")
    return max(history[:cap], key=lambda r: r["validation_macro_f1"])


def archived(project):
    selected = {}
    for name, digest in ARCHIVE_SHA.items():
        stream = io.StringIO(checked(project / ORIGINAL / name, digest).decode())
        selected[name] = [r for r in csv.DictReader(stream) if r["context_id"] == ARCHIVE_ID]
    rows = []
    for epoch, r in enumerate(selected["d1_validation_curves.csv"], 1):
        require((r["family"], r["phase"], r["seed"], r["learning_rate"], r["epoch_cap"]) ==
                ("text_unimodal", "screen", "17", "0.001", "50"), "archive recipe")
        require(int(r["completed_epoch"]) == epoch and r["training_sample_count"] == "22398"
                and r["validation_sample_count"] == "8889", "archive epoch or sample count")
        close(float(r["learning_rate_after_epoch"]), cosine(epoch, 50), "archive LR")
        row = {key: float(r[key]) for key in ("training_loss", "validation_macro_f1", "learning_rate_after_epoch")}
        row.update(completed_epoch=epoch, validation_loss=None,
                   learning_rate_before_epoch=rows[-1]["learning_rate_after_epoch"] if rows else .001)
        require((r["validation_improved"] == "True") == (not rows or row["validation_macro_f1"] >
                peak(rows, len(rows))["validation_macro_f1"]), "archive selection flag")
        rows.append(row)
    require(len(rows) == 50 and len(selected["d1_context_results.csv"]) == 1, "archive count")
    result = selected["d1_context_results.csv"][0]
    best = peak(rows, 50)
    require(result["training_order_sha256"] == TRAIN_ORDER and result["validation_order_sha256"] == VALIDATION_ORDER
            and result["held_out_test_accessed"] == "False", "archive membership")
    require(int(result["best_epoch"]) == best["completed_epoch"] == 50, "archive winner")
    close(float(result["best_validation_macro_f1"]), best["validation_macro_f1"], "archive winner score")
    return rows


def reference(project):
    import pyarrow.parquet as pq
    folder = project / "data/processed/fashion"
    checked(folder / "label_map.json", LABEL_MAP_SHA)
    table = pq.read_table(folder / "metadata.parquet", columns=["sample_id", "label_index", "split"],
                          filters=[("split", "=", "validation")]).to_pydict()
    ids = table["sample_id"]
    y = np.asarray(table["label_index"], dtype=np.int64)
    require(len(ids) == len(set(ids)) == 8889 and set(table["split"]) == {"validation"}
            and set(y) == set(PRIMARY), "validation metadata population")
    require(sha(compact(ids) + b"\n") == VALIDATION_ORDER, "archived validation order")
    require(sha(compact(sorted(zip(ids, table["label_index"])))) == TARGET_SHA, "validation labels")
    return ids, y


def rescore(logits, targets):
    require(logits.shape == (len(targets), 142) and logits.dtype == np.float32 and
            np.isfinite(logits).all(), "invalid validation logits")
    pred = np.argmax(logits, axis=1)
    correct = targets == pred
    numerator = 2 * np.bincount(targets[correct], minlength=142)
    denominator = np.bincount(targets, minlength=142) + np.bincount(pred, minlength=142)
    per_class = np.divide(numerator, denominator, out=np.zeros(142), where=denominator > 0)
    stable = logits.astype(np.float64)
    stable -= stable.max(axis=1, keepdims=True)
    sample_ce = np.log(np.exp(stable).sum(axis=1)) - stable[np.arange(len(targets)), targets]
    return float(per_class[PRIMARY].mean()), float(sample_ce.mean())


def validate_prediction(pred, row, context, ids, y):
    require(pred["context_id"] == context and pred["completed_epoch"] == row["completed_epoch"]
            and pred["held_out_test_accessed"] is False, "validation prediction context")
    require(list(pred["sample_ids"]) == ids, "validation ID/order mismatch")
    saved_y = np.asarray(pred["targets"])
    require(saved_y.dtype == np.int64 and np.array_equal(y, saved_y), "validation targets mismatch")
    score, ce = rescore(np.asarray(pred["logits"]), y)
    close(score, pred["validation_macro_f1"], "saved validation metric")
    close(score, row["validation_macro_f1"], "validation Macro-F1")
    close(ce, row["validation_loss"], "validation cross-entropy", 1e-6)
    return score, ce


def check_state(checkpoint, identity, rows):
    row = rows[-1]
    epoch = row["completed_epoch"]
    winner = peak(rows, epoch)
    require(checkpoint["context_identity"] == identity and checkpoint["completed_epoch"] == epoch
            and checkpoint["held_out_test_accessed"] is False and checkpoint["history"] == rows,
            f"epoch {epoch} checkpoint context or history")
    require(checkpoint["best_epoch"] == winner["completed_epoch"]
            and checkpoint["best_validation_macro_f1"] == winner["validation_macro_f1"], "checkpoint selection")
    require(set(checkpoint["rng_state"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
            and len(checkpoint["rng_state"]["torch_cuda"]) > 0
            and checkpoint["batch_order_sha256"] == identity["training_order_sha256"] == TRAIN_ORDER,
            "RNG or training order")
    model = checkpoint["model_state"]
    require(set(model) == set(HEAD), "affine head parameters")
    opt = checkpoint["optimizer_state"]
    groups = opt["param_groups"]
    require(len(groups) == 1, "optimizer group count")
    group = groups[0]
    require(tuple(group["betas"]) == (.9, .999) and group["eps"] == 1e-8 and
            group["weight_decay"] == .01 and group["amsgrad"] is False and group["initial_lr"] == .001,
            "AdamW settings")
    require(len(group["params"]) == len(set(group["params"])) == 4
            and set(opt["state"]) == set(group["params"]), "optimizer parameter membership")
    close(group["lr"], cosine(epoch, 75), "checkpoint optimizer LR")
    for name, param in zip(HEAD, group["params"]):
        tensor = np.asarray(model[name])
        state = opt["state"][param]
        require(tensor.shape == HEAD[name] and tensor.dtype == np.float32 and np.isfinite(tensor).all(),
                f"head tensor {name}")
        require(float(state["step"]) == epoch * 350, "optimizer step count")
        for moment in ("exp_avg", "exp_avg_sq"):
            arr = np.asarray(state[moment])
            require(arr.shape == tensor.shape and arr.dtype == np.float32 and np.isfinite(arr).all(),
                    "AdamW state tensor")
    scheduler = checkpoint["scheduler_state"]
    require(scheduler["T_max"] == 75 and scheduler["eta_min"] == 0 and scheduler["last_epoch"] == epoch
            and scheduler["base_lrs"] == [.001], "75-epoch cosine scheduler")
    close(scheduler["_last_lr"][0], cosine(epoch, 75), "scheduler LR")


def summary(fresh, old):
    def point(row):
        return {k: row[k] for k in ("completed_epoch", "validation_macro_f1", "training_loss", "validation_loss")}
    endpoints = {str(c): point(peak(fresh, c)) for c in (50, 65, 75)}
    old_peak = point(peak(old, 50))
    old_f1 = old_peak["validation_macro_f1"]
    score = lambda cap: endpoints[str(cap)]["validation_macro_f1"]
    late = {}
    for start, end in ((50, 65), (65, 70), (70, 75), (65, 75)):
        a, b = fresh[start-1], fresh[end-1]
        window = fresh[start-1:end]
        late[f"{start}-{end}"] = {
            "endpoint_change": {k: b[k] - a[k] for k in ("training_loss", "validation_loss", "validation_macro_f1")},
            "improvement_over_prior_best": score_at(fresh, end) - score_at(fresh, start),
            "validation_macro_f1_range": [min(r["validation_macro_f1"] for r in window),
                                          max(r["validation_macro_f1"] for r in window)]}
    return dict(fresh_best_through=endpoints, fresh_last=point(fresh[-1]), archive_best=old_peak,
                archive_last=point(old[-1]), equal_17500_updates_endpoint_delta=fresh[49]["validation_macro_f1"] - old[-1]["validation_macro_f1"],
                equal_17500_updates_selected_delta=score(50) - old_f1,
                unequal_26250_vs_17500_updates_selected_delta=score(75) - old_f1,
                gain_after_50=score(75) - score(50), gain_after_65=score(75) - score(65),
                first_epoch_above_archived_peak=next((r["completed_epoch"] for r in fresh if r["validation_macro_f1"] > old_f1), None),
                late_windows=late)


def score_at(rows, cap):
    return peak(rows, cap)["validation_macro_f1"]


def audit_fresh(output, ids, y):
    import torch
    folder = output / "run"
    contract = read(output / "contract.json")
    gate = read(output / "preflight.json")
    identity_data = (folder / "identity.json").read_bytes()
    identity = json.loads(identity_data)
    context = identity["context_id"]
    recipe = identity["context"]
    require(recipe == contract["context"] and context == recipe["context_id"] and context != ARCHIVE_ID and recipe["seed"] == 17
            and recipe["family"] == "text_unimodal" and recipe["learning_rate"] == .001 and recipe["epoch_cap"] == 75
            and identity["training_order_sha256"] == TRAIN_ORDER and identity["validation_order_sha256"] == VALIDATION_ORDER
            and identity["held_out_test_accessed"] is False, "new-run context, order or recipe")
    require(gate["status"] == "PASS" and identity["execution_binding_sha256"] == gate["execution_binding_sha256"]
            and identity["initial_state_tensors"] == gate["initial_state_tensors"]
            and set(identity["initial_state_tensors"]) == set(HEAD)
            and contract["archive"]["context_id"] == ARCHIVE_ID, "preflight or initialization")
    checked(output / "runner.py", identity["runner_sha256"])
    checked(output / "contract.json", identity["contract_sha256"])
    identity_sha = sha(identity_data)
    previous = identity_sha
    history, scores = [], []
    evidence = folder / "epochs"
    require(sorted(p.name for p in evidence.iterdir()) == [f"{i:03d}" for i in range(1, 76)],
            "unexpected epoch roster")
    names = {"row.json", "intent.json", "validation.pt", "checkpoint.pt"}
    for epoch in range(1, 76):
        dest = evidence / f"{epoch:03d}"
        require(not dest.is_symlink() and {p.name for p in dest.iterdir()} == names | {"commit.json"}
                and all(p.is_file() and not p.is_symlink() for p in dest.iterdir()), "epoch files")
        commit_bytes = (dest / "commit.json").read_bytes()
        commit = json.loads(commit_bytes)
        expected = dict(context_id=context, completed_epoch=epoch, identity_sha256=identity_sha,
                        previous_commit_sha256=previous, reserved_optimizer_updates=350)
        require(set(commit["files"]) == names and commit == dict(expected, files=commit["files"]), "commit chain")
        payloads = {n: checked(dest / n, commit["files"][n]) for n in names}
        require(json.loads(payloads["intent.json"]) == expected, "epoch reservation")
        row = json.loads(payloads["row.json"])
        require((row["completed_epoch"], row["optimizer_updates"], row["training_sample_count"],
                 row["validation_sample_count"]) == (epoch, 350, 22398, 8889), "epoch counts")
        close(row["learning_rate_before_epoch"], cosine(epoch - 1, 75), "LR before epoch")
        close(row["learning_rate_after_epoch"], cosine(epoch, 75), "LR after epoch")
        require(math.isfinite(row["training_loss"]) and row["training_loss"] >= 0 and
                row["validation_improved"] is (not history or row["validation_macro_f1"] > score_at(history, epoch - 1)),
                "training loss or strict selection")
        pred = torch.load(io.BytesIO(payloads["validation.pt"]), map_location="cpu", weights_only=True)
        score, ce = validate_prediction(pred, row, context, ids, y)
        history.append(row)
        checkpoint = torch.load(io.BytesIO(payloads["checkpoint.pt"]), map_location="cpu", weights_only=False)
        check_state(checkpoint, identity, history)
        previous = sha(commit_bytes)
        scores.append(dict(epoch=epoch, examples=len(y), optimizer_steps_per_parameter=350*epoch,
                           commit_sha256=previous, validation_macro_f1=score, validation_ce_float64=ce,
                           absolute_f1_error=abs(score-row["validation_macro_f1"]),
                           absolute_ce_error=abs(ce-row["validation_loss"])))
        if epoch % 15 == 0:
            print(f"Verified {epoch}/75 checkpoint and validation records", flush=True)
    result = read(folder / "result.json")
    best = peak(history, 75)
    require(result == dict(context_id=context, state="complete", completed_epoch=75, optimizer_updates=26250,
                           best_epoch=best["completed_epoch"], best_validation_macro_f1=best["validation_macro_f1"],
                           last_validation_macro_f1=history[-1]["validation_macro_f1"], last_commit_sha256=previous,
                           context_identity_sha256=identity_sha, held_out_test_accessed=False), "final result")
    require(read(output / "training_complete.json") == dict(result, result_sha256=sha((folder/"result.json").read_bytes()),
            execution_binding_sha256=identity["execution_binding_sha256"]), "completion record")
    return history, scores, identity


def report(s, fresh, old):
    best = s["fresh_best_through"]["75"]
    ep = best["completed_epoch"]
    last = s["fresh_last"]
    old_best = s["archive_best"]
    first = s["first_epoch_above_archived_peak"]
    crossing = (f"The 75-epoch run first exceeded the archived peak at epoch {first} ({first * 350:,} updates)."
                if first is not None else "The archived peak exceeded or equalled every new epoch score.")
    if ep >= 65:
        interpretation = f"The validation maximum occurred at epoch {ep}, within the final 11 observations. A plateau beyond epoch 75 remains unestablished."
    else:
        interpretation = f"The final {75-ep} epochs did not improve upon the epoch-{ep} validation peak. This supports a selection plateau over that observed interval for seed 17."
    lines = ["# Fashion text-only budget diagnostic", "",
             f"The fresh seed-17 run selected epoch **{ep}** at validation Macro-F1 **{best['validation_macro_f1']:.6f}**. "
             f"The archived run selected epoch {old_best['completed_epoch']} at {old_best['validation_macro_f1']:.6f}. "
             f"The difference between their selected scores was **{s['unequal_26250_vs_17500_updates_selected_delta']:+.6f}** on the 0–1 scale. "
             f"The fresh run gained {s['gain_after_65']:+.6f} over its best through epoch 65.", "",
             "## Selection and update budget", "",
             "| Run | Selection window | Available updates | Earliest best epoch | Best validation Macro-F1 | F1 at window end |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, rows, cap in [("Archived cosine 50", old, 50)] + [("Fresh cosine 75", fresh, c) for c in (50, 65, 75)]:
        b = peak(rows, cap)
        lines.append(f"| {label} | 1–{cap} | {cap*350:,} | {b['completed_epoch']} | {b['validation_macro_f1']:.6f} | {rows[cap-1]['validation_macro_f1']:.6f} |")
    lines += ["", f"At the same 17,500 updates, the fresh run’s epoch-50 score differed from the archived endpoint by "
              f"{s['equal_17500_updates_endpoint_delta']:+.6f}. The difference in best scores available by then was "
              f"{s['equal_17500_updates_selected_delta']:+.6f}. {crossing} "
              f"The fresh run improved {s['gain_after_50']:+.6f} from its own best through 50 to its best through 75. "
              f"It ended {last['validation_macro_f1']-best['validation_macro_f1']:+.6f} from its peak.", "",
              "The fresh run reproduced the archived seed-17 initialization procedure. Independent CPU reconstruction verified its four initial parameter tensors. The archived evidence starts at epoch 1, so direct comparison with archived epoch-zero tensor bytes is unavailable. Both runs used LR 0.001 throughout epoch 1. "
              f"Epoch 2 used {old[1]['learning_rate_before_epoch']:.9f} under cosine 50 and "
              f"{fresh[1]['learning_rate_before_epoch']:.9f} under cosine 75. After epoch 50 those rates were zero "
              f"and {fresh[49]['learning_rate_after_epoch']:.8f}, respectively. The new schedule reached zero after epoch 75. "
              "The final selected contrast therefore measures sensitivity to both LR trajectory and training budget.", "",
              "Both executions used a Tesla T4 and PyTorch 2.11.0. The archived CUDA build was 13.0 and the accepted diagnostic build was 12.8. "
              f"At the first epoch, before the LRs diverged, fresh minus archived training CE was "
              f"{fresh[0]['training_loss']-old[0]['training_loss']:+.9f} and validation Macro-F1 was "
              f"{fresh[0]['validation_macro_f1']-old[0]['validation_macro_f1']:+.9f}. This observed check covers that epoch only.", "",
              "## Training and validation trajectories", "",
              "| Cosine horizon | Epoch | Training CE | Validation CE | Validation Macro-F1 |",
              "|---:|---:|---:|---:|---:|"]
    for rows, epochs in [(old, [1, 40, 45, 50]), (fresh, sorted(set([1, 40, 45, 50, 65, 70, 75, ep])))]:
        for epoch in epochs:
            r = rows[epoch-1]
            ce = "Unavailable" if r["validation_loss"] is None else f"{r['validation_loss']:.6f}"
            lines.append(f"| {len(rows)} | {epoch} | {r['training_loss']:.6f} | {ce} | {r['validation_macro_f1']:.6f} |")
    lines += ["", "Training CE is the sample-weighted mean of minibatch losses during the epoch. Validation CE scores the full validation set at the end of the epoch. The archived curve contains training CE and validation Macro-F1.", "",
              "| Fresh run interval | Change in training CE | Change in validation CE | Change in endpoint F1 | Gain over previous best |",
              "|---|---:|---:|---:|---:|"]
    for label, w in s["late_windows"].items():
        d = w["endpoint_change"]
        lines.append(f"| {label.replace('-', '–')} | {d['training_loss']:+.6f} | {d['validation_loss']:+.6f} | {d['validation_macro_f1']:+.6f} | {w['improvement_over_prior_best']:+.6f} |")
    late = s["late_windows"]["65-75"]["endpoint_change"]
    def direction(value):
        return "fell" if value < 0 else "rose" if value > 0 else "was unchanged"
    lines += ["", f"From epoch 65 to 75 training CE {direction(late['training_loss'])}, validation CE "
              f"{direction(late['validation_loss'])}, and endpoint validation Macro-F1 {direction(late['validation_macro_f1'])}. "
              + interpretation + " Each epoch reuses the same 8,889 validation examples. The diagnostic gives one paired outcome for seed 17.", "",
              "## Evidence and manager disposition", "",
              "The CPU audit checked all 75 hash-linked epoch records, checkpoint histories, all four AdamW parameter step counts and both learning-rate boundaries. "
              "Each epoch used 22,398 ordered head-fit examples in 350 batches, including the 62-example tail. The final checkpoint records 26,250 updates. "
              "For 666,675 saved predictions, the audit matched every ID and target to the ordered outer-validation metadata, took argmax over 142 logits, and averaged class F1s over the fixed 132 primary labels. "
              "It also recomputed validation cross-entropy from saved logits. The run and audit used training and outer validation only.", "",
              "| Supervisor question | Disposition at this review |", "|---|---|",
              "| D1 Fashion text budget for seed 17 | Answered for the two specified schedules and cutoffs. |",
              "| Remaining D1 adequacy | Partial. The other development seeds and broader head convergence require a separate manager disposition. |",
              "| B3 historical confounding and D2 convergence | Partial. The accepted D2 pilot addresses its four branches at one seed. Full-grid and five-seed convergence remain open. |",
              "| C4 evidence and Section 6.3 | Prior bounded evaluation accepted. Manuscript integration remains pending. |", "",
              "Execution stops at this boundary for manager review. All per-epoch measurements and full-precision contrasts accompany this report. "
              "[Trajectories](audit/trajectories.csv) · [Contrasts](audit/diagnostic_summary.json) · [Validation rescoring](audit/validation_rescore.csv) · [Figure](validation_curves.png)", ""]
    return "\n".join(lines)


def figure(fresh, old):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.7), constrained_layout=True)
    specifications = [
        ("Validation Macro-F1", "validation_macro_f1", 1, [old, fresh]),
        ("Validation Macro-F1 from epoch 40", "validation_macro_f1", 40, [old, fresh]),
        ("Training cross-entropy", "training_loss", 1, [old, fresh]),
        ("Outer-validation cross-entropy", "validation_loss", 1, [fresh])]
    for ax, (title, field, start, curves) in zip(axes.flat, specifications):
        for curve in curves:
            archive = len(curve) == 50
            color = "#975726" if archive else "#126487"
            data = curve[start-1:]
            ax.plot([r["completed_epoch"] for r in data], [r[field] for r in data], color=color,
                    linestyle="--" if archive else "-", linewidth=1.9,
                    label="Archived cosine 50" if archive else "Fresh cosine 75")
            if field == "validation_macro_f1":
                p = peak(curve, len(curve))
                if p["completed_epoch"] >= start:
                    ax.scatter([p["completed_epoch"]], [p[field]], s=42, edgecolors="white",
                               linewidth=.7, color=color, zorder=4)
        if start > 1:
            ax.axvline(65, color="#777777", lw=.85, ls=":")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Completed epoch")
        ax.set_xlim(start-.8, 76)
        ax.grid(axis="y", color="#dadada", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Fashion text-only head, seed 17", fontsize=16, fontweight="bold")
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=145)
    plt.close(fig)
    return stream.getvalue()


def to_csv(rows):
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return data.getvalue().encode()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def publish(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"existing audit product differs at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def main(project, output):
    require(output == project / NS, "unexpected output namespace")
    old = archived(project)
    ids, y = reference(project)
    fresh, scores, identity = audit_fresh(output, ids, y)
    comparison = summary(fresh, old)
    trajectory = []
    for label, curve in [("archived_cosine_50", old), ("fresh_cosine_75", fresh)]:
        for r in curve:
            row = dict(run=label, seed=17, epoch=r["completed_epoch"], cumulative_updates=r["completed_epoch"]*350)
            row.update({k: r[k] for k in ("learning_rate_before_epoch", "learning_rate_after_epoch", "training_loss",
                                           "validation_loss", "validation_macro_f1")})
            trajectory.append(row)
    audit = output / "audit"
    audit.mkdir(exist_ok=True)
    require(audit.resolve().parent == output and not audit.is_symlink(), "audit output directory")
    products = {"MANAGER_REPORT.md": report(comparison, fresh, old).encode(),
                "validation_curves.png": figure(fresh, old), "audit/diagnostic_summary.json": json_bytes(comparison),
                "audit/trajectories.csv": to_csv(trajectory), "audit/validation_rescore.csv": to_csv(scores)}
    for name, data in products.items():
        publish(output/name, data)
    manifest = dict(status="PASS", scientific_scope="Fashion outer validation; seed 17; selected LR 0.001",
                    held_out_test_accessed=False, new_epochs=75, verified_checkpoint_count=75,
                    checked_optimizer_updates=26250, ordered_validation_examples=8889, logits_per_example=142,
                    primary_labels=PRIMARY, sorted_validation_id_target_sha256=TARGET_SHA,
                    archived_validation_order_sha256=VALIDATION_ORDER, archived_training_order_sha256=TRAIN_ORDER,
                    archive_source_sha256=ARCHIVE_SHA, initial_state_tensors=identity["initial_state_tensors"],
                    validation_predictions_rescored=sum(r["examples"] for r in scores),
                    max_absolute_macro_f1_discrepancy=max(r["absolute_f1_error"] for r in scores),
                    max_absolute_cross_entropy_discrepancy=max(r["absolute_ce_error"] for r in scores),
                    execution_binding_sha256=identity["execution_binding_sha256"],
                    source_sha256=sha(Path(__file__).read_bytes()),
                    inputs={n: sha((output/n).read_bytes()) for n in ("contract.json", "preflight.json",
                            "run/identity.json", "run/result.json", "training_complete.json")},
                    products={n: {"bytes":len(b), "sha256":sha(b)} for n,b in products.items()})
    publish(audit/"audit_manifest.json", json_bytes(manifest))
    print(json.dumps({k:manifest[k] for k in ("status", "checked_optimizer_updates",
                     "validation_predictions_rescored", "max_absolute_macro_f1_discrepancy",
                     "max_absolute_cross_entropy_discrepancy")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    main(args.project_root.resolve(), (args.output_root or args.project_root/NS).resolve())
