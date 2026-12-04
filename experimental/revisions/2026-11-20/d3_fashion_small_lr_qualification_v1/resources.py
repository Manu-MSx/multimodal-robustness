"""Frozen Fashion inputs, original downstream constructor and two scalar fits."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
PREVIOUS = OUT.with_name("d3_fashion_producer_qualification_v2")
MANIFEST = "ead4d6c5c0e3a650d43794dd0b3cae38a15c3e131e41e9c3618ec7389a0f9597"
SELECTED = "60d284d789f9e149769f8b9227bea280f2a2227c224e41db1e2fae8de1ea500a"
DECISION = "fca5cd7ad3ddd4c7d10cc8263a4395b8278bdb073defe9f64bd078f31a9a65b5"
FINAL = "results/final/packet061_production.py"
ADAPTIVE = "src/robust_mm/models/adaptive_fusion.py"
EXTRA = {FINAL: "2c675835876563c8de0b32b41f6c8854c95bc1c9db5d4bd92a0ec3f864d0cc14",
         ADAPTIVE: "f90447b1af12d0e46e620d0433b1806ab344f2260555599a09a46f0fd8327351"}
PAYLOAD = "authority/downstream_initial.pt"
PROVENANCE = "authority/downstream_initial_provenance.json"
PROVENANCE_SHA = "e95df372afc9360eb9820594b747db360c159693bb79ac7834599faae904c17f"
DECISION_PATH = "authority/D3_PRODUCER_REVIEW_AND_SMALL_LR_DECISION_2026-11-20.md"
MODALITIES = ("image", "text")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(file_sha(path) == expected, "Byte identity mismatch: " + str(path))


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def runtime(*, exporting=False):
    checked(PREVIOUS / "artifact_manifest.json", MANIFEST)
    entries = {r["path"]: r["sha256"] for r in json.loads((PREVIOUS / "artifact_manifest.json").read_bytes())["entries"]}
    refs = ["gate.py", "contract.json", "authority/initialization_reference.json"]
    if not exporting:
        refs += ["authority/fashion_roles.csv", "authority/role_evidence.json", "run/result.json", "run/identity.json",
                 "run/epochs/020/checkpoint.pt"]
    for name in refs:
        checked(PREVIOUS / name, entries[name])
    checked(OUT / DECISION_PATH, DECISION)
    gate = load_source(PREVIOUS / "gate.py", "d3_accepted_producer_gate")
    contract = gate.read(PREVIOUS / "contract.json")
    pins = {**contract["project_input_sha256"], **EXTRA}
    for name, pin in pins.items():
        if not exporting or name.startswith(("src/", "configs/")) or name.endswith(".py"):
            checked(PROJECT / name, pin)
    ns_producer, ns, metrics = gate.load_original(PROJECT)
    final = load_source(PROJECT / FINAL, "d3_scoped_packet061_constructor")
    from robust_mm.models import adaptive_features, adaptive_fusion
    imports = gate.source_modules(PROJECT)
    for name, rel in imports.items():
        require(rel in pins, "Unbound imported project source: " + name)
        checked(PROJECT / rel, pins[rel])
    require(imports["robust_mm.models.adaptive_fusion"] == ADAPTIVE and
            final.__file__ == str(PROJECT / FINAL), "Wrong Adaptive constructor or class")
    expected = gate.read(PREVIOUS / "authority/initialization_reference.json")["contexts"]["fashion/adaptive"]
    return gate, contract, ns_producer, ns, metrics, final, adaptive_features, expected, imports


def joint_model(ns):
    config = ns["load_late_fusion_config"](PROJECT / "configs/models/late_fusion.yaml", dataset_id="fashion")
    return ns["AvailabilityAwareLateFusion"](config, seed=101)


def build_model(final, features, heads, artifacts, contexts, manifest):
    return final.construct_final_adaptive_exact(
        image_pathway=heads["image"], text_pathway=heads["text"],
        image_temperature=artifacts["image"], text_temperature=artifacts["text"],
        image_context=contexts["image"], text_context=contexts["text"],
        producer_manifest=manifest, image_checkpoint_sha256=SELECTED, text_checkpoint_sha256=SELECTED,
        feature_mask=features.ABLATION_MASKS["full"], run_seed=101)


def verify_trainable(gate, torch, state, expected, device):
    require(set(state) == set(expected) and len(expected) == 8, "Trainable keys differ")
    for name, tensor in state.items():
        ref = expected[name]
        require(tensor.device.type == device and tensor.dtype == torch.float32 and ref["dtype"] == "float32"
                and list(tensor.shape) == ref["shape"] and gate.tensor_hash(tensor) == ref["sha256"],
                "Trainable tensor differs: " + name)
    return {name: ref["sha256"] for name, ref in expected.items()}


def load_export(gate, torch, expected):
    checked(OUT / PROVENANCE, PROVENANCE_SHA)
    provenance = gate.read(OUT / PROVENANCE)
    checked(OUT / "export_initial.py", provenance["exporter_sha256"])
    checked(OUT / PAYLOAD, provenance["sha256"])
    require(provenance["state"] == expected and provenance["path"] == PAYLOAD
            and provenance["decision_sha256"] == DECISION and provenance["source_sha256"][FINAL] == EXTRA[FINAL],
            "Invalid initial transfer provenance")
    state = torch.load(OUT / PAYLOAD, weights_only=True, map_location="cpu")
    verify_trainable(gate, torch, state, expected, "cpu")
    return state


def install(gate, torch, model, state, expected, frozen, device):
    verify_trainable(gate, torch, state, expected, "cpu")
    for name in ("gate", "classifier"):
        part = {k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name + ".")}
        getattr(model, name).load_state_dict(part, strict=True)

    def check_model(location):
        trainable = dict(model.named_trainable_parameters())
        trained = verify_trainable(gate, torch, trainable, expected, location)
        actual = {k: gate.tensor_hash(v) for k, v in model.named_parameters() if not v.requires_grad}
        require(actual == frozen and set(model.state_dict()) == set(actual) | set(trained)
                and all(v.device.type == location and v.dtype == torch.float32 for v in model.parameters()),
                "Frozen model or transferred device differs")
        return trained, actual

    cpu, frozen_cpu = check_model("cpu")
    model.to(device)
    final, frozen_final = check_model(device)
    return dict(loaded_cpu_tensors=cpu, t4_readback_tensors=final, frozen_cpu_tensors=frozen_cpu,
                frozen_t4_readback_tensors=frozen_final, strict_load=True, provenance_sha256=PROVENANCE_SHA,
                artifact_sha256=file_sha(OUT / PAYLOAD))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def write_record(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == raw, "Existing binding changed: " + str(path))
    else:
        atomic(path, lambda stream: stream.write(raw))

def data(gate, contract, producer, ns):
    torch = ns["torch"]
    rows = {s: gate.split_targets(ns, PROJECT, s) for s in ("train", "validation")}
    require(not (rows["train"].keys() & rows["validation"].keys()), "Overlapping outer splits")
    producer_ids = gate.fit_members(PREVIOUS, PROJECT, rows["train"])
    with (PREVIOUS / "authority/fashion_roles.csv").open(encoding="utf-8", newline="") as stream:
        assignments = list(csv.DictReader(stream))
    roles = ns["load_training_role_manifest"](PROJECT / gate.ROLE,
                                              expected_sha256=contract["project_input_sha256"][gate.ROLE])
    groups = {key: tuple(row["sample_id"] for row in assignments if row["role"] == role)
              for key, role in (("calibration", "calibration"), ("train", "fusion_small"))}
    for key, old_role in (("calibration", "temperature_fit"), ("train", "gate_fit")):
        require(groups[key] == producer._selected_ids({"roles": roles}, old_role), "Role order differs: " + key)
    groups["validation"] = tuple(rows["validation"])
    require(tuple(map(len, (groups["calibration"], groups["train"], groups["validation"]))) == (3200, 6399, 8889),
            "Incorrect calibration, small or validation count")
    require(sorted(set(rows["validation"].values())) == contract["primary_labels"], "Validation label support differs")
    parts, facts, cache_facts = {}, {}, {}
    for split, label_map in rows.items():
        ids = tuple(label_map)
        old = producer_ids if split == "train" else ids
        membership = dict(used_rows=len(old), used_order_sha256=gate.order_digest(old),
                          all_order_sha256=gate.order_digest(ids),
                          all_ordered_labels_sha256=gate.digest(list(label_map.values())),
                          used_ordered_labels_sha256=gate.digest([label_map[k] for k in old]))
        require(membership == contract["memberships"][split], "Prior producer identity differs: " + split)
        indices = {k: i for i, k in enumerate(ids)}
        keys = ("calibration", "train") if split == "train" else ("validation",)
        views = {key: [] for key in keys}
        cache_facts[split] = {}
        for modality, width in (("image", 2048), ("text", 768)):
            pin = contract["caches"][split][modality]
            require(pin["key"] == producer.dataset_cache_identity("fashion", modality)[split], "Wrong cache key")
            root = PROJECT / "cache/embeddings/fashion" / pin["key"]
            shards = gate.check_manifest(root, pin, ids)
            cache = producer._open_bound_cache(PROJECT, "fashion", modality, split, ids, ns)
            full = cache.embeddings
            require(tuple(cache.sample_ids) == ids and full.shape == (len(ids), width)
                    and full.device.type == "cpu" and full.dtype == torch.float32
                    and cache.availability_mask.dtype == torch.bool and bool(cache.availability_mask.all())
                    and gate.tensor_hash(full) == pin["cache_order_feature_sha256"], "Feature/availability mismatch")
            cache_facts[split][modality] = dict(pin, actual_shards=shards)
            for key in keys:
                selection = torch.tensor([indices[k] for k in groups[key]], dtype=torch.int64)
                view = full.index_select(0, selection)
                require(bool(torch.isfinite(view).all()), "Nonfinite cached embedding")
                views[key].append(view)
            del cache, full
        for key in keys:
            selected = groups[key]
            labels = [label_map[k] for k in selected]
            parts[key] = (selected, *views[key], torch.tensor(labels, dtype=torch.int64))
            facts[key] = dict(used_rows=len(selected), used_order_sha256=gate.order_digest(selected),
                              used_ordered_labels_sha256=gate.digest(labels),
                              feature_sha256={m: gate.tensor_hash(t) for m, t in zip(MODALITIES, views[key])})
    return roles, parts, facts, cache_facts


def selected_heads(gate, ns):
    torch = ns["torch"]
    result = gate.read(PREVIOUS / "run/result.json")
    require(result["state"] == "complete" and result["best_epoch"] == 20 and result["selected_checkpoint"] ==
            dict(completed_epoch=20, path="epochs/020/checkpoint.pt", sha256=SELECTED), "Wrong selected checkpoint")
    path = PREVIOUS / "run" / result["selected_checkpoint"]["path"]
    checked(path, SELECTED)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    identity_path = PREVIOUS / "run/identity.json"
    checked(identity_path, result["context_identity_sha256"])
    require(checkpoint["completed_epoch"] == checkpoint["best_epoch"] == 20
            and checkpoint["context_identity"] == gate.read(identity_path), "Producer context mismatch")
    state = checkpoint["model_state"]
    hashes = {k: gate.tensor_hash(v) for k, v in state.items()}
    gate.verify_tensors(torch, state, hashes)
    joint = joint_model(ns)
    joint.load_state_dict(state, strict=True)
    heads = {m: getattr(joint, m + "_head").freeze() for m in MODALITIES}
    actual = {m + "_pathway." + k: gate.tensor_hash(v) for m, head in heads.items() for k, v in head.state_dict().items()}
    require(actual == {k.replace("_head.", "_pathway."): v for k, v in hashes.items()}, "Frozen branch load differs")
    return heads, actual


def calibration_logits(gate, torch, directory, batch, heads, contexts, binding):
    ids, image, text, targets = batch
    path = directory / "logits.pt"
    receipt = directory / "logits_binding.json"
    if receipt.is_file():
        existing = gate.read(receipt)
        require(existing["inputs"] == binding, "Calibration inputs changed since logits were saved")
        checked(path, existing["archive_sha256"])
        saved = torch.load(path, map_location="cpu", weights_only=True)
    else:
        require(not any(directory.glob("*_intent.json")), "Calibration input receipt missing after fit reservation")
        # Packet 059B performs one CPU FP32 forward for the entire unchanged role per branch.
        mask = torch.ones((len(ids), 2), dtype=torch.bool)
        with torch.no_grad():
            saved = {m: heads[m](x, availability_mask=mask).logits.detach().contiguous()
                     for m, x in zip(MODALITIES, (image, text))}
        saved.update(sample_ids=list(ids), targets=targets)
        atomic(path, lambda stream: torch.save(saved, stream))
        write_record(receipt, dict(inputs=binding, archive_sha256=file_sha(path)))
    require(set(saved) == {"sample_ids", "targets", *MODALITIES} and tuple(saved["sample_ids"]) == ids
            and saved["targets"].dtype == torch.int64 and torch.equal(saved["targets"], targets),
            "Saved calibration order or targets differ")
    for m in MODALITIES:
        logits = saved[m]
        require(logits.shape == (len(ids), contexts[m].output_dimension) and logits.dtype == torch.float32
                and logits.device.type == "cpu" and bool(torch.isfinite(logits).all()), "Invalid raw branch logits")
    return saved, file_sha(path)


def calibrate_branch(gate, ns, directory, modality, head, context, roles, saved, logits_sha, binding):
    torch = ns["torch"]
    ids, targets, logits = tuple(saved["sample_ids"]), saved["targets"], saved[modality]
    path = directory / (modality + "_temperature.json")
    reservation = directory / (modality + "_intent.json")
    intent = dict(inputs_sha256=gate.digest(binding), calibration_logits_sha256=logits_sha,
                  context=context.to_payload(), branch=modality, producer_first_peak_at_cap=True)
    if reservation.is_file():
        require(gate.read(reservation) == intent, "Prior scalar fit input differs")
        require(path.is_file(), "Interrupted scalar fit has no completed artifact; stop before any refit")
    else:
        require(not path.exists(), "Unreserved scalar artifact")
        write_record(reservation, intent)
        artifact = ns["fit_temperature"](head=head, logits=logits, targets=targets, sample_ids=ids,
                                         role_manifest=roles, context=context)
        ns["write_temperature_artifact"](artifact, path)
    artifact = ns["load_temperature_artifact"](path, expected_context=context)
    require(artifact.sha256 == file_sha(path) and artifact.sample_ids == tuple(sorted(ids))
            and artifact.nll_after <= artifact.nll_before, "Temperature identity or objective differs")
    double = logits.double()
    before = torch.nn.functional.cross_entropy(double, targets).item()
    after = torch.nn.functional.cross_entropy(double / artifact.temperature, targets).item()
    require((before, after) == (artifact.nll_before, artifact.nll_after), "Calibration NLL replay differs")
    facts = dict(artifact_sha256=artifact.sha256, head_fingerprint=context.head_checkpoint_fingerprint,
                 temperature=artifact.temperature, nll_before=before, nll_after=after,
                 membership_sha256=artifact.membership_sha256, logits_sha256=gate.tensor_hash(logits))
    write_record(directory / (modality + "_receipt.json"), dict(intent_sha256=file_sha(reservation), **facts))
    return artifact, facts


def manifest_entry(modality, context, artifact):
    return dict(dataset_id="fashion", seed=101, modality=modality, training_regime="clean",
                role_manifest_sha256=context.role_manifest_sha256,
                auxiliary_checkpoint=dict(sha256=SELECTED, head_checkpoint_fingerprint=context.head_checkpoint_fingerprint),
                temperature_artifact=dict(sha256=artifact.sha256, fit_role=artifact.fit_role),
                output_contract=dict(label_space_identity=context.label_space_identity, target_kind=context.target_kind,
                                     output_dimension=context.output_dimension))


def prepare(project, output):
    require(Path(project).resolve() == PROJECT and Path(output).resolve() == OUT and
            OUT.name == "d3_fashion_small_lr_qualification_v1", "Unexpected resource namespace")
    gate, contract, producer, ns, metrics, final, features, expected, imports = runtime()
    torch = ns["torch"]
    torch.set_num_threads(1)
    env, versions = gate.numerical_environment(ns, contract)
    require(tuple(metrics.FASHION_VALIDATION_PRIMARY_LABELS) == tuple(contract["primary_labels"])
            and len(contract["primary_labels"]) == 132, "Validation metric identity")
    initial = load_export(gate, torch, expected)
    roles, parts, data_facts, caches = data(gate, contract, producer, ns)
    heads, frozen = selected_heads(gate, ns)
    contexts = {m: ns["CalibrationContext"].from_frozen_head(heads[m], training_regime="clean", run_seed=101,
                                                             role_manifest=roles) for m in MODALITIES}
    directory = OUT / "calibration"
    preflight = OUT / "preflight.json"
    if preflight.exists():
        prior = gate.read(preflight)
        checked(directory / "logits.pt", prior["calibration_logits_sha256"])
        for m in MODALITIES:
            checked(directory / (m + "_temperature.json"), prior["calibration"][m]["artifact_sha256"])
    inputs = dict(selected_checkpoint_sha256=SELECTED, data=data_facts["calibration"],
                  head_fingerprints={m: c.head_checkpoint_fingerprint for m, c in contexts.items()},
                  roles_sha256=roles.sha256, source_sha256=contract["project_input_sha256"], seed=101,
                  producer_first_peak_at_cap=True, environment=env, cpu_threads=torch.get_num_threads())
    saved, logits_sha = calibration_logits(gate, torch, directory, parts.pop("calibration"), heads, contexts, inputs)
    artifacts, calibration = {}, {}
    for m in MODALITIES:
        artifacts[m], calibration[m] = calibrate_branch(
            gate, ns, directory, m, heads[m], contexts[m], roles, saved, logits_sha, inputs)
    entries = tuple(manifest_entry(m, contexts[m], artifacts[m]) for m in MODALITIES)
    manifest = features.ProducerManifest(entries, dict(expected=2, present=2, duplicates=0, missing=0, invalid=0),
                                         gate.digest(entries))
    for m in MODALITIES:
        manifest.require(context=contexts[m], artifact=artifacts[m], checkpoint_sha256=SELECTED)

    def create():
        model = build_model(final, features, copy.deepcopy(heads), artifacts, contexts, manifest)
        receipt = install(gate, torch, model, initial, expected, frozen, "cuda")
        return model, receipt

    model, transfer = create()
    stable = dict(status="PASS", producer_first_peak_at_cap=True, producer_manifest_sha256=MANIFEST,
                  producer_contract_sha256=gate.CONTRACT_SHA256, selected_checkpoint_sha256=SELECTED,
                  authority_decision_sha256=DECISION, applied_source_sha256={**contract["project_input_sha256"], **EXTRA},
                  actual_project_imports=imports, producer_memberships=contract["memberships"], data=data_facts,
                  caches=caches, calibration=calibration, calibration_logits_sha256=logits_sha,
                  calibration_algorithm="scalar_temperature_golden_section_v1", calibration_cpu_threads=1,
                  initial_state_tensors=transfer["loaded_cpu_tensors"], frozen_state_tensors=frozen,
                  initial_tensor_transfer=transfer, runtime_producers=entries, feature_names=list(features.FEATURE_NAMES),
                  feature_schema_sha256=features.FEATURE_SCHEMA_SHA256, feature_mask=model.feature_mask.name,
                  primary_labels=contract["primary_labels"], environment=env, package_versions=versions,
                  implementation_sha256=file_sha(Path(__file__)), held_out_test_accessed=False)
    record = dict(stable, execution_binding_sha256=gate.digest(stable))
    write_record(preflight, record)

    def factory():
        other, other_transfer = create()
        require(other_transfer == transfer, "Pair initial or frozen transfer differs")
        return other

    return dict(model=model, model_factory=factory, **parts, primary_labels=tuple(contract["primary_labels"]), record=record)


