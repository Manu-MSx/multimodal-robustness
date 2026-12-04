"""Check the archived H1/H3 fit design by executing the original metadata functions."""
import csv
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODULES = HERE / "results/final_h1_h3/packet062b"
MANIFESTS = HERE / "manifests"
COLUMNS = "binding_kind dataset seed architecture regime hypotheses fitting_role label_space_identity".split()
MODULE_HASHES = {
    "training": "af18b39da66c7d9472ae39a3f197e1ae26dbae25641876c98c727df811278f8e",
    "validation": "c0911c70d93a15b23f1bc5b19a58aa1bf6a65b9bc89809ec1b80ab87ee60c528",
    "heldout": "b2a8c3b522c8046194098a5a08699e3764ccfb0614a8576b3e8441d5f73bc353",
}


def equal(actual, expected, description):
    if actual != expected:
        raise ValueError(f"Mismatch in {description}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def historical_module(stage):
    path = MODULES / f"packet062b_{stage}.py"
    equal(digest(path), MODULE_HASHES[stage], f"{stage} source bytes")
    return runpy.run_path(str(path))


def sort_key(row):
    return row["dataset"], int(row["seed"]), row["architecture"], row["regime"]


def context_id(row):
    kind = {"new": "train", "reuse": "reuse"}[row["binding_kind"]]
    return (f"p062b.{kind}.v1::{row['dataset']}::seed-{row['seed']}::"
            f"{row['architecture']}::{row['regime']}")


def main():
    runpy.run_path(str(ROOT / "replay.py"))["verify_files"]()
    training = historical_module("training")
    validation = historical_module("validation")
    heldout = historical_module("heldout")
    inventory = training["expected_context_inventory"]()
    protocol = training["training_protocol"]()
    binding_path = MANIFESTS / "source_bindings.json"
    provenance = json.loads(binding_path.read_bytes())
    projection = provenance["projection"]
    inventory_digest = hashlib.sha256(training["canonical_json_bytes"](inventory)).hexdigest()
    equal(inventory_digest, validation["CONTEXT_INVENTORY_SHA256"], "original inventory")
    equal(projection["parent_sha256"], inventory_digest, "projection parent")
    equal(protocol["ordered_final_seeds"], [101, 211, 307, 401, 503], "seed order")
    equal(protocol["fitting_role"], "head_fit", "fitting role")
    equal(provenance["evaluation_roles"], {"selection": "validation", "frozen_evaluation": "test"}, "split assignment")
    pilot = provenance["training_editions"]["pilot"]
    equal(pilot["context"], training["ACCEPTED_PILOT_CONTEXT_ID"], "pilot context")
    equal(pilot["trainer_module_sha256"], training["ACCEPTED_PILOT_TRAINER_SHA256"], "pilot module identity")
    equal(pilot["source_record_sha256"], training["ACCEPTED_PILOT_SOURCE_FILE_SHA256"], "pilot source record")
    equal(pilot["source_bundle_identity"], training["ACCEPTED_PILOT_SOURCE_IDENTITY_SHA256"], "pilot source bundle")
    equal((pilot["context_count"], pilot["module_available"]), (1, False), "pilot coverage")
    production = provenance["training_editions"]["production"]
    equal((production["context_count"], production["trainer_module_sha256"]), (59, MODULE_HASHES["training"]), "production coverage")

    csv_path = MANIFESTS / "final_fit_design.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        equal(reader.fieldnames, COLUMNS, "manifest columns")
        saved = list(reader)
    generated = []
    for kind, group in (("new", "new_training_contexts"), ("reuse", "exact_reuse_bindings")):
        for record in inventory[group]:
            row = {k: str(record[k]) for k in COLUMNS if k not in ("binding_kind", "hypotheses")}
            row.update(binding_kind=kind, hypotheses="|".join(record["hypotheses"]))
            equal(context_id(row), record["context_id"], "fit identity")
            generated.append(row)
    equal(saved, sorted(generated, key=sort_key), "ordered fit rows, roles and label spaces")
    equal(digest(csv_path), projection["sha256"], "derivative digest")
    equal(digest(binding_path), "4c32b53483c203a2abcb392a9e3a6abba9070b444694123115580523b58ab19d", "source provenance")

    graded = tuple(f"{family}_{severity}" for family in (
        "gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "prefix_retention"
    ) for severity in ("mild", "medium", "severe"))
    conditions = {
        "h1": ("clean", "missing_image", "missing_text", *graded, "wrong_image", "wrong_text", "combined_medium"),
        "h3": ("clean", *graded),
    }
    test_ids = dict(zip(("h1", "h3"), heldout["expected_logical_ids"](inventory), strict=True))
    contexts = {}
    counts = {}
    for hypothesis, axis in conditions.items():
        ids = [context_id(r) for r in saved if hypothesis.upper() in r["hypotheses"].split("|")]
        contexts[hypothesis] = set(ids)
        equal(len(ids), len(set(ids)), f"unique {hypothesis} contexts")
        equal([r["context_id"] for r in validation[f"{hypothesis}_contexts"](inventory)], ids, f"{hypothesis} arms")
        for split, observed in (
            ("validation", validation[f"expected_{hypothesis}_logical_ids"](inventory)),
            ("test", test_ids[hypothesis]),
        ):
            expected = tuple(f"p062b.{split}.v1::{hypothesis}::{fit}::{c}" for fit in ids for c in axis)
            equal(observed, expected, f"{split} {hypothesis} ordered condition keys")
        counts[hypothesis] = len(ids) * len(axis)
    shared = {context_id(r) for r in saved if r["architecture"] == "early_fusion" and r["regime"] == "clean"}
    equal(contexts["h1"] & contexts["h3"], shared, "shared clean Early fits")
    new = sum(r["binding_kind"] == "new" for r in saved)
    h3 = counts["h3"]
    expected_counts = dict(physical_checkpoint_bindings=len(saved), new_checkpoint_bindings=new,
                           reuse_checkpoint_bindings=len(saved)-new, h1_contexts=len(contexts["h1"]),
                           h1_cells=counts["h1"], h3_contexts=len(contexts["h3"]), h3_condition_rows=h3,
                           h3_removal_states=2*h3, h3_forward_states=3*h3)
    equal(expected_counts, validation["expected_counts"](), "design totals")
    print(f"Physical fits: {new} new and {len(saved)-new} reused. Shared clean Early fits: {len(shared)}.")
    print(f"H1: {len(contexts['h1'])} arms x 21 conditions = {counts['h1']:,} cells per evaluation split.")
    print(f"H3: {len(contexts['h3'])} arms x 16 conditions = {h3} records per evaluation split.")
    print(f"H3 design per split: {2*h3} removal forwards and {3*h3:,} total forwards including intact states.")


if __name__ == "__main__":
    main()
