"""Restore the accepted Fashion LR-pair resources read-only for the cosine-40 run."""
import hashlib
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
PAIR = OUT.with_name("d3_fashion_small_lr_qualification_v1")
PAIR_MANIFEST = "c8905891479d1b490d3a8188720db00a055b802ba1e67bbaf7e6fb800cf34dbe"
DECISION = "344a9c060fc35d3956e939cc8e09e36d25f80697ede7f1b8388d42dd26651e4c"
CONTRACT_SHA = "008a03f7f420d4a7ca72646b3ab5945487f7aeb79d5b9e0f66812f9cda2556ed"
DECISION_PATH = "authority/D3_SMALL_LR_REVIEW_AND_HORIZON_DECISION_2026-11-20.md"
INITIAL_VALIDATION = "run/challenger/epochs/000/validation.pt"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def accepted_files(contract):
    manifest_path = PAIR / "artifact_manifest.json"
    require(digest(manifest_path) == PAIR_MANIFEST, "Accepted pair manifest differs")
    entries = {row["path"]: row for row in json.loads(manifest_path.read_bytes())["entries"]}
    files = ("resources.py", "runner.py", "preflight.json", "authority/downstream_initial.pt",
             "authority/downstream_initial_provenance.json", "run/challenger/membership.json", INITIAL_VALIDATION,
             "run/challenger/epochs/000/row.json",
             "calibration/logits.pt", "calibration/image_temperature.json", "calibration/text_temperature.json")
    pins = {}
    for rel in sorted(set(files) | contract["accepted_pair_files"].keys()):
        path = PAIR / rel
        entry = entries[rel]
        require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"],
                "Changed accepted pair file: " + rel)
        pins[rel] = entry["sha256"]
    require(all(pins[name] == h for name, h in contract["accepted_pair_files"].items())
            and pins[INITIAL_VALIDATION] == contract["accepted_first_twenty"]["0"]["validation.pt"],
            "Contract and accepted manifest disagree")
    return pins


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def restore_temperatures(old, ns, features, heads, roles, ids, prior, pins):
    contexts = {}
    artifacts = {}
    entries = []
    for m in old.MODALITIES:
        ctx = ns["CalibrationContext"].from_frozen_head(heads[m], training_regime="clean", run_seed=101,
                                                       role_manifest=roles)
        rel = f"calibration/{m}_temperature.json"
        expected = prior["calibration"][m]
        artifact = ns["load_temperature_artifact"](PAIR / rel, expected_context=ctx, expected_sha256=pins[rel])
        require(pins[rel] == artifact.sha256 == expected["artifact_sha256"]
                and artifact.sample_ids == tuple(sorted(ids)) and artifact.membership_sha256 == expected["membership_sha256"]
                and ctx.head_checkpoint_fingerprint == expected["head_fingerprint"]
                and (artifact.temperature, artifact.nll_before, artifact.nll_after) ==
                    tuple(expected[k] for k in ("temperature", "nll_before", "nll_after")),
                "Accepted branch calibration differs: " + m)
        contexts[m], artifacts[m] = ctx, artifact
        entries.append(old.manifest_entry(m, ctx, artifact))
    require(entries == prior["runtime_producers"], "Materialized producer identities differ")
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    manifest = features.ProducerManifest(tuple(entries), dict(expected=2, present=2, duplicates=0, missing=0, invalid=0),
                                         hashlib.sha256(encoded).hexdigest())
    for m in old.MODALITIES:
        manifest.require(context=contexts[m], artifact=artifacts[m], checkpoint_sha256=old.SELECTED)
    return contexts, artifacts, manifest


def check_initial_predictions(torch, val, payload, logits, f1, tensor_hash):
    require(payload["context_id"] == "challenger" and payload["completed_epoch"] == 0
            and payload["held_out_test_accessed"] is False and list(val[0]) == payload["sample_ids"]
            and payload["targets"].dtype == torch.int64 and torch.equal(val[3], payload["targets"]),
            "Accepted initial validation IDs or targets differ")
    require(logits.dtype == payload["logits"].dtype == torch.float32 and logits.shape == (len(val[0]), 142)
            and torch.equal(payload["logits"], logits) and tensor_hash(logits) == tensor_hash(payload["logits"])
            and f1 == payload["validation_macro_f1"], "Initial validation logits or Macro-F1 differ")
    return tensor_hash(logits)


def prepare(project, output):
    require(Path(project).resolve() == PROJECT and Path(output).resolve() == OUT and
            OUT.name == "d3_fashion_small_horizon_diagnostic_v1", "Unexpected horizon namespace")
    require(digest(OUT / DECISION_PATH) == DECISION, "Horizon decision changed")
    contract_sha = digest(OUT / "contract.json")
    require(contract_sha == CONTRACT_SHA, "Frozen horizon contract differs")
    horizon = json.loads((OUT / "contract.json").read_bytes())
    require(horizon["accepted_pair_manifest_sha256"] == PAIR_MANIFEST, "Wrong predecessor")
    for name, expected_sha in horizon["authority_sha256"].items():
        require(digest(OUT / "authority" / name) == expected_sha, "Frozen authority changed: " + name)
    pins = accepted_files(horizon)
    old = module(PAIR / "resources.py", "accepted_pair_resources")
    gate, contract, producer, ns, metrics, final, features, expected, imports = old.runtime()
    prior = gate.read(PAIR / "preflight.json")
    for key, prior_key in (("membership", "data"), ("selected_producer_sha256", "selected_checkpoint_sha256"),
                           ("frozen", "frozen_state_tensors"), ("init_trainable", "initial_state_tensors"),
                           ("runtime", "package_versions"), ("calibration", "calibration"),
                           ("primary_labels", "primary_labels"), ("feature_schema_sha256", "feature_schema_sha256"),
                           ("ordered_features", "feature_names")):
        require(horizon[key] == prior[prior_key], "Horizon resource contract differs: " + key)
    require(prior["execution_binding_sha256"] == gate.digest({k: v for k, v in prior.items() if k != "execution_binding_sha256"})
            and prior["implementation_sha256"] == pins["resources.py"] and prior["status"] == "PASS"
            and prior["producer_first_peak_at_cap"] is True and prior["calibration_logits_sha256"] == pins["calibration/logits.pt"]
            and set(prior["calibration"]) == set(old.MODALITIES), "Accepted pair preflight binding differs")
    torch = ns["torch"]
    torch.set_num_threads(1)
    env, versions = gate.numerical_environment(ns, contract)
    require(env == prior["environment"] and versions == prior["package_versions"] and imports == prior["actual_project_imports"],
            "Accepted pair runtime or imported files differ")
    require(tuple(prior["primary_labels"]) == tuple(metrics.FASHION_VALIDATION_PRIMARY_LABELS), "Primary classes differ")
    roles, data, facts, caches = old.data(gate, contract, producer, ns)
    require(facts == prior["data"] and caches == prior["caches"], "Accepted clean data or cache bindings differ")
    members = gate.read(PAIR / "run/challenger/membership.json")
    require(members == dict(train=list(data["train"][0]), validation=list(data["validation"][0]),
                            training_targets=data["train"][3].tolist()), "Accepted challenger memberships or targets differ")
    heads, frozen = old.selected_heads(gate, ns)
    require(frozen == prior["frozen_state_tensors"] and old.SELECTED == prior["selected_checkpoint_sha256"],
            "Frozen producer checkpoint or tensor identity differs")
    contexts, artifacts, manifest = restore_temperatures(old, ns, features, heads, roles, data.pop("calibration")[0], prior, pins)
    initial = old.load_export(gate, torch, expected)
    model = old.build_model(final, features, heads, artifacts, contexts, manifest)
    transfer = old.install(gate, torch, model, initial, expected, frozen, "cuda")
    require(transfer == prior["initial_tensor_transfer"] and transfer["loaded_cpu_tensors"] == prior["initial_state_tensors"]
            and model.feature_mask.name == prior["feature_mask"] == "full"
            and list(features.FEATURE_NAMES) == prior["feature_names"] and features.FEATURE_SCHEMA_SHA256 == prior["feature_schema_sha256"],
            "Adaptive initialization or feature identity differs")
    pair_runner = module(PAIR / "runner.py", "accepted_pair_resource_evaluation")
    ce, f1, logits = pair_runner.evaluate(torch, model, data["validation"], prior["primary_labels"], "cuda:0")
    row = gate.read(PAIR / "run/challenger/epochs/000/row.json")
    require(ce == row["validation_loss"] and f1 == row["validation_macro_f1"], "Accepted epoch-zero metrics differ")
    saved = torch.load(PAIR / INITIAL_VALIDATION, map_location="cpu", weights_only=True)
    logits_sha = check_initial_predictions(torch, data["validation"], saved, logits, f1, gate.tensor_hash)
    stable = dict(prior)
    del stable["execution_binding_sha256"]
    stable.update(authority_decision_sha256=DECISION, contract_sha256=contract_sha,
                  prior_pair_manifest_sha256=PAIR_MANIFEST, prior_preflight_sha256=pins["preflight.json"],
                  prior_execution_binding_sha256=prior["execution_binding_sha256"],
                  imported_pair_resources_sha256=pins["resources.py"], implementation_sha256=digest(Path(__file__)),
                  prior_initial_validation_sha256=pins[INITIAL_VALIDATION], initial_validation_logits_sha256=logits_sha,
                  initial_validation_ce=ce, initial_validation_macro_f1=f1, calibration_refits=0,
                  accepted_pair_files_sha256=pins)
    record = dict(stable, execution_binding_sha256=gate.digest(stable))
    old.write_record(OUT / "preflight.json", record)
    return dict(model=model, **data, primary_labels=tuple(prior["primary_labels"]), record=record)

