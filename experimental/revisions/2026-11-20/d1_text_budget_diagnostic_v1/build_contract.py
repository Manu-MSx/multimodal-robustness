"""Freeze one D1 text-only context from the accepted D1 and D2 releases."""
import csv
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
D1 = Path("results/supervisor_revisions/2026-11-18/priority4/d1_validation_training")
D2 = Path("results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1")
NAMESPACE = Path("results/supervisor_revisions/2026-11-20/d1_text_budget_diagnostic_v1")
LEGACY = "p4.d1::fashion::seed-17::text_unimodal::lr-1e-3::cap-50"
CONTEXT = "d1-text-budget.v1::fashion::seed-17::text_unimodal::lr-1e-3::cap-75"
AUTHORITY = {
    "D1_TEXT.md": "ea8e7fc8093ac981c16cc93334e8690161896454442c4bfd558c61415d1ba1fe",
    "D2_PILOT_REVIEW_AND_D1_TEXT_DECISION_2026-11-20.md": "0678dd88558b2060c217009dc82145af171169200666f8c607c53ddc2cfa41ea",
    "ACTIVE_SUPERVISOR_REVISION_ORDER_2026-11-20.md": "81655f88bd69ddf39cee32c1f1accc3245cdb48e952cbc5ee7a80505a3711d08",
    "ACTIVE_SUPERVISOR_REVISION_ORDER_before_D1_text75_2026-11-20.md": "656e9fa4026f8942935916f5344314df56bcbe0bdba3062821f973bc594ad51d",
    "archive_context_identity.json": "647e07f83e7c650177c71cec1995809204c588f441f87d9dd2970e73fe3d544c",
    "archive_training_history.json": "7411ea5e12ca6cc209467caf51e843ab920b869acc513841798348c23be6efae",
}
D1_RELEASE = "275b7754cd53d3e415d8506d5960204d713126104ef6dab55ec224f145965129"
D2_RELEASE = "c1a198ddff31374f4c40595205f0fd9575e01e4a021c269a7b17ce38342a8340"


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked(path, pin):
    require(sha(path) == pin, f"SHA-256 mismatch: {path}")
    return pin


def csv_rows(path, context):
    with path.open(encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if row["context_id"] == context]


def archive_comparison(project, out):
    d = project / D1
    identity = read(out / "authority/archive_context_identity.json")
    context = identity["context"]
    history = read(out / "authority/archive_training_history.json")
    result, = csv_rows(d / "d1_context_results.csv", LEGACY)
    records = csv_rows(d / "d1_validation_curves.csv", LEGACY)
    require(len(history) == len(records) == 50, "archived epoch count")
    best = max(history, key=lambda r: r["validation_macro_f1"])
    require(context["context_id"] == LEGACY and context["family"] == "text_unimodal" and context["seed"] == 17
            and context["epoch_cap"] == 50 and context["learning_rate"] == .001, "archive context")
    for epoch, (r, flat) in enumerate(zip(history, records, strict=True), 1):
        require(r["completed_epoch"] == epoch and r["training_sample_count"] == 22398 and r["validation_sample_count"] == 8889,
                "archive epoch membership")
        for key, value in r.items():
            require(str(value) == flat[key], f"archived curve differs at epoch {epoch}: {key}")
        require(math.isclose(r["learning_rate_after_epoch"], .0005 * (1 + math.cos(math.pi * epoch / 50)),
                             rel_tol=1e-11, abs_tol=1e-18), "archived cosine")
    recipe = read(d / "selected_recipes.json")["selected_recipes"]["text_unimodal"]
    require(recipe["selected_seed17_context_id"] == LEGACY and int(result["best_epoch"]) == best["completed_epoch"] == 50
            and float(result["best_validation_macro_f1"]) == recipe["best_validation_macro_f1"] == best["validation_macro_f1"]
            and result["held_out_test_accessed"] == "False"
            and result["best_checkpoint_sha256"] == "6eb2f938b8526dc1a41ea38ef6ceab2da17cce163a42cec70d3cd56940226020"
            and result["history_sha256"] == sha(out / "authority/archive_training_history.json"), "archive score or source")
    return dict(context_id=LEGACY, context_identity=identity, curves_path=(D1 / "d1_validation_curves.csv").as_posix(),
                results_path=(D1 / "d1_context_results.csv").as_posix(), result=result, last=history[-1], earliest_best=best)


def build():
    inputs = {}
    def pin(path, h):
        inputs[Path(path).as_posix()] = checked(PROJECT / path, h)
    def manifest(folder, filename, checksum):
        pin(folder / filename, checksum)
        return {x["path"]: x["sha256"] for x in read(PROJECT / folder / filename)["entries"]}

    archive_release = manifest(NAMESPACE.parent / "d1_c4_evaluation_v1/authority", "d1_output_manifest.json", D1_RELEASE)
    pilot_release = manifest(D2, "artifact_manifest.json", D2_RELEASE)
    for name in ("execution_contract.json", "context_inventory.json", "d1_context_results.csv", "d1_validation_curves.csv",
                 "selected_recipes.json"):
        path = D1 / name
        pin(path, archive_release[path.as_posix()])
    pin(D1 / "production_preflight.json", "fdbe16e971d3da0f1378a49bf55019b795a46d2e55855479d5d81da79883555a")
    for name in ("preflight.json", "pilot_runner.py", "contract.json", "authority/roles/fashion.json"):
        pin(D2 / name, pilot_release[name])
    for name,h in AUTHORITY.items():
        checked(OUT / "authority" / name, h)
    archive = archive_comparison(PROJECT, OUT)
    # The reporting edition differs across mirrors. Preserve only the relevant
    # evidence from these accepted local inventories in the diagnostic contract.
    for name in ("d1_periodic_checkpoint_inventory.json", "d1_completion_audit.json"):
        checked(PROJECT / D1 / name, archive_release[(D1/name).as_posix()])
    inventory = read(PROJECT / D1 / "d1_periodic_checkpoint_inventory.json")
    periodic = [r for r in inventory["entries"] if r["context_id"] == LEGACY]
    require([r["epoch"] for r in periodic] == list(range(5,51,5)), "historical periodic evidence")
    omission = read(PROJECT / D1 / "d1_completion_audit.json")["epoch_zero_validation"]
    require(omission["first_recorded_epoch"] == 1 and omission["synthesized"] is False, "epoch-zero evidence")
    archive["periodic_checkpoints"] = periodic
    archive["epoch_zero_validation"] = omission
    execution = read(PROJECT / D1 / "execution_contract.json")
    original = read(PROJECT / D1 / "production_preflight.json")
    for path,h in execution["sources"].items():
        pin(path,h)
    pilot = read(PROJECT / D2 / "preflight.json")
    pilot_contract = read(PROJECT / D2 / "contract.json")
    installed = {x["path"]:x["sha256"] for x in read(PROJECT / "results/reproducibility/source_install_manifest.json")["files"]}
    imports = dict(pilot_contract["import_source_paths"])
    imports["robust_mm.models.unimodal"] = "src/robust_mm/models/unimodal.py"
    for mod in ["d1_training_runtime", "d1_validation_training"]:
        imports[mod] = (D1 / (mod + ".py")).as_posix()
    imports.update({m: m.replace(".", "/") + ".py" for m in
                    ["results.adaptive_fusion.packet057_production", "results.final_h1_h3.packet062b.packet062b_training"]})
    for path in imports.values():
        pin(path, execution["sources"].get(path) or installed.get(path) or pilot_contract["project_input_sha256"][path])
    dataset = {}
    for split in ("train","validation"):
        obs = pilot["actual_data"]["fashion"][split]
        feature = obs["cache_features"]["text"]
        key = feature["key"]
        require(key == original["bindings"]["cache_keys"][split+"_text"] == archive["context_identity"]["cache_keys"][split+"_text"],
                "original cache binding")
        man = f"authority/cache_manifests/{key}.json"
        require(feature["manifest_sha256"] == pilot_release[man], "accepted cache manifest")
        pin(D2 / man, feature["manifest_sha256"])
        dataset[split] = dict(text=feature, labels=obs["labels"], used_order_sha256=obs["used_order_sha256"],
                              used_rows=obs["used_rows"], manifest_path=(D2/man).as_posix())
    label_map = "data/processed/fashion/label_map.json"
    pin(label_map, pilot_contract["project_input_sha256"][label_map])
    d1_bindings = original["bindings"]
    dataset["role_path"] = "results/runs/role_manifests/fashion_production_roles_v1.json"
    dataset["role_sha256"] = pilot["actual_data"]["fashion"]["role_sha256"]
    dataset["d1_bindings"] = d1_bindings
    require(dataset["role_sha256"] == archive["context_identity"]["role_manifest_sha256"]
            and archive["result"]["training_order_sha256"] == d1_bindings["head_fit_ordered_ids_sha256"]
            and archive["result"]["validation_order_sha256"] == d1_bindings["validation_ordered_ids_sha256"], "D1 role/order")
    row = dict(archive["context_identity"]["context"], context_id=CONTEXT, epoch_cap=75, phase="budget_diagnostic")
    return dict(schema="d1_text_budget_diagnostic_v1", context=row, dataset=dataset, archive=archive,
                authority_sha256={"authority/"+n:h for n,h in AUTHORITY.items()}, project_input_sha256=inputs,
                import_source_paths=imports, historical_environment=original["runtime"], accepted_environment=pilot["environment"],
                protocol=dict(runs=1, epochs=75, cosine_horizon=75, eta_min=0, initial_lr=.001, batch_size=64,
                              shuffle=False, drop_last=False, updates_per_epoch=350, max_updates=26250, tail_size=62,
                              optimizer="AdamW", weight_decay=.01, betas=[.9,.999], eps=1e-8, amsgrad=False,
                              objective="cross_entropy", validation_batch_size=256, evaluation="original Fashion fixed-label Macro-F1",
                              selection="earliest strict maximum over outer validation epochs 1 through 75"),
                initialization=dict(archive_epoch_zero_tensor_digest=None, archive_epoch_zero_checkpoint=None,
                                    archived_records_start_epoch=1, first_periodic_checkpoint_epoch=5,
                                    method="D1 original CPU constructor: fork_rng(devices=[]), manual_seed(17), biased Linear(768,256), biased Linear(256,142). After model placement, AdamW and cosine construction, reseed Python, NumPy, Torch CPU and CUDA with 17.",
                                    comparison="Reproduce the archived procedure and verify all four initial tensors against an independent PyTorch reconstruction. Epoch-zero bytes were not persisted by D1."),
                readout=dict(caps=[50,65,75], report=["training and validation curves","earliest best","last",
                    "best through 50 and 75","best through 75 minus best through 65","versus archived seed-17 cap-50"],
                    interpretation="single-seed joint schedule and budget sensitivity", held_out_access=False,
                    stop="manager review of remaining D1 adequacy and broader D2 convergence"))


if __name__ == "__main__":
    payload = (json.dumps(build(), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = OUT / "contract.json"
    if path.exists():
        require(path.read_bytes() == payload, "existing immutable contract differs")
    else:
        path.write_bytes(payload)
    print(sha(path))
