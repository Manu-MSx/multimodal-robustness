"""Priority 4 D1 Fashion validation-only execution support.

The module keeps pure contract and preflight logic importable without PyTorch.
Runtime training imports are intentionally deferred until a production command
is invoked in the verified Colab environment.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence


FAMILIES = (
    "image_unimodal",
    "text_unimodal",
    "early_fusion",
    "adaptive_fusion",
)
LEARNING_RATES = (1e-4, 3e-4, 1e-3)
EPOCH_CAPS = (20, 50)
CONFIRMATION_SEEDS = (23, 42)
ROLE_BY_FAMILY = {
    "image_unimodal": "head_fit",
    "text_unimodal": "head_fit",
    "early_fusion": "head_fit",
    "adaptive_fusion": "gate_fit",
}
MODEL_BY_FAMILY = {
    "image_unimodal": "robust_mm.models.unimodal.UnimodalProjectionClassifier",
    "text_unimodal": "robust_mm.models.unimodal.UnimodalProjectionClassifier",
    "early_fusion": "robust_mm.models.early_fusion.EarlyFusionClassifier",
    "adaptive_fusion": "robust_mm.models.adaptive_fusion.AdaptiveFusionClassifier",
}
CACHE_KEYS = {
    "train_image": "c9ed8f38faf4979ec52e9cd29916d0be6349b7a9404cf80a9992f74e355de476",
    "train_text": "c763b4e8e881729caba6d29258ff0e56e724be4a46f814f7c166be49105850b2",
    "validation_image": "c0c39b276794defbfea1b4b174701d13e5891cd71849abee06ebae0f8ca9c159",
    "validation_text": "c53b433371064191c2614610fd1b1b3db9c41410bed65432a4e932323793e87c",
}
CACHE_MANIFEST_HASHES = {
    "clean_train_image_manifest.json": "d66420ef5070d9ac82b4887bad2e615d5822bc32628075168329fc5e05fc1929",
    "clean_train_text_manifest.json": "b2a49aa94038e4b891091726deb860a93d62f49cbb39f2b79134ed2d27e39057",
    "clean_validation_image_manifest.json": "04202da95416f958a07518ea401448e224835ab8ac1cfD80c1714570836db47a".lower(),
    "clean_validation_text_manifest.json": "6312c1133ec79281021c1d3de9c3655e2ba5e0efc13bd1a0de057d4b34078102",
}
ROLE_MANIFEST_SHA256 = "753197b41fe7fe059377d75d3fb89f7087f9f231c71e3a4f3749b5840692805f"
SPLIT_MANIFEST_SHA256 = "8108fa69d56be62b76e6d8c84e59c8fe11825682bd3d47d3d0fc9e7ec4af1994"
RESOURCE_MANIFEST_SHA256 = "0722018c853c84374eedf73444f3a9f0f181d92bdb90c148c10a3da303515677"
EXPECTED_ROLE_COUNTS = {"head_fit": 22_398, "temperature_fit": 3_200, "gate_fit": 6_399}
PRODUCER_REGISTRY_PATH = Path("results/runs/packet056_adaptive_feature_producers.json")
PRODUCER_REGISTRY_SHA256 = "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
FASHION_LABEL_SPACE_IDENTITY = "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c"
TEMPERATURE_MEMBERSHIP_SHA256 = "528cdf37565d476326ed2d2c97c4a99281fb5dcb2f3786a544073940c880fd24"
SOURCE_HASHES = {
    "configs/models/unimodal.yaml": "60f235acfff0ef875441c422d9a46a1b48bcef13b518c75d8fff476507cbdcbe",
    "configs/models/early_fusion.yaml": "5da9deb434f35ad19d3d9c9ab81e20a5e62022f4cdecfec9995409ffa1e86276",
    "configs/models/adaptive_fusion.yaml": "76acf7fe4875d4047db678a5dafa80569a4d7dd661cca8abd9ecb77ac29159ea",
    "src/robust_mm/models/unimodal.py": "a4f45df77067b68cadf8cb1605e89a133cf4268965aa9a8f1fd7624c9a82ec7d",
    "src/robust_mm/models/early_fusion.py": "a6de364a61398e73670914d52c6cff5c5abd0c422c1cc95cf9d86c2de6c12d09",
    "src/robust_mm/models/adaptive_fusion.py": "f90447b1af12d0e46e620d0433b1806ab344f2260555599a09a46f0fd8327351",
    "src/robust_mm/evaluation/task_metrics.py": "e94c4b0e837fef4121cdaa13d44420c2f3c1d6fdd0082fa34853cac9d3a5186b",
    "src/robust_mm/training/roles.py": "6dbf0dc9a34f6920911b574f4374dde94aa6dbbd2a465f941b52c7b674eeeba4",
    "src/robust_mm/encoders/cache.py": "b093cdbb89b8139f08bf6535ca3ae60817168186f5ca51816968bdd169381fb8",
    "results/adaptive_fusion/packet057_production.py": "30fe31c42c38eac15f9965d7e26f785a22a9a2132fc3180831be942bf43fe80a",
    "results/final_h1_h3/packet062b/packet062b_training.py": "af18b39da66c7d9472ae39a3f197e1ae26dbae25641876c98c727df811278f8e",
    "results/reproducibility/environment-lock.txt": "3c5a06a5b77860fb1ce17f96b40c3f446b77a5c8a67c549aae9626480d07cc8f",
    "results/reproducibility/source_install_manifest.json": "873f4c3d5dbb05a6874f1083e7984d25a64ec5aa3b57502ed0d64aae787d395a",
}
D1_SOURCE_PATHS = (
    "results/supervisor_revisions/2026-11-18/priority4/d1_validation_training/d1_validation_training.py",
    "results/supervisor_revisions/2026-11-18/priority4/d1_validation_training/d1_training_runtime.py",
)

REFERENCE_HASHES = {
    "unimodal_image_seed17_config.yaml": "30538ecfcebbb9399d9b4df4aceb42853394fd2d15a8828bfb5ac4df3bfe4963",
    "unimodal_image_seed17_training_history.parquet": "7ce11cae1de4e379fab1ff96cb56a8d82a73d07de915af387d9ad20e37a1f970",
    "unimodal_text_seed17_config.yaml": "6e0700e88542f4bdd7357d410b54263bac9cfa55b82ae7a7869f46ba27a87e98",
    "unimodal_text_seed17_training_history.parquet": "b1de2d3cdc7960875d2d91023a253ac9a0768c7c4c2652c1eb2fcfc0db42f41c",
    "early_fusion_seed17_config.yaml": "9baf319a8a80ebb20d9de2f39f446d73ae76b4afd5b9fb5334a0985081457c26",
    "early_fusion_seed17_training_history.parquet": "e7c7b3e1c12373f2d3a338256d4456c90c4f68916074e8bf9470bfcB9dc703f5".lower(),
    "adaptive_seed17_training_history.json": "ff428b0ccbe7df6f0d6ed98d32c1bd7b37521f6e3e4319c9894e7dd3fd24201e",
    "adaptive_seed17_scientific_identity.json": "d75f3673408354d94c346272ebb40ff31dffc6c023de2c3873f540222c2fc523",
    "adaptive_seed17_result.json": "cc02ecac7d8a1852976d31b11c9c9b12c09eac2cf4ef65821759dfbb8e138d3d",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def ordered_text_sha256(values: Sequence[str]) -> str:
    return hashlib.sha256(canonical_json_bytes(list(values))).hexdigest()


def build_context_inventory() -> dict[str, object]:
    contexts: list[dict[str, object]] = []
    for family in FAMILIES:
        for learning_rate in LEARNING_RATES:
            for epoch_cap in EPOCH_CAPS:
                token = f"lr-{learning_rate:.0e}".replace("e-0", "e-")
                contexts.append(
                    {
                        "context_id": f"p4.d1::fashion::seed-17::{family}::{token}::cap-{epoch_cap}",
                        "phase": "screen",
                        "dataset": "fashion",
                        "family": family,
                        "seed": 17,
                        "learning_rate": learning_rate,
                        "epoch_cap": epoch_cap,
                        "fitting_role": ROLE_BY_FAMILY[family],
                        "model_implementation": MODEL_BY_FAMILY[family],
                        "objective": "cross_entropy",
                    }
                )
    for family in FAMILIES:
        for seed in CONFIRMATION_SEEDS:
            contexts.append(
                {
                    "context_id": f"p4.d1::fashion::seed-{seed}::{family}::selected-seed17-recipe",
                    "phase": "confirmation",
                    "dataset": "fashion",
                    "family": family,
                    "seed": seed,
                    "learning_rate": None,
                    "epoch_cap": None,
                    "recipe_source": f"p4.d1::fashion::seed-17::{family}",
                    "fitting_role": ROLE_BY_FAMILY[family],
                    "model_implementation": MODEL_BY_FAMILY[family],
                    "objective": "cross_entropy",
                }
            )
    payload: dict[str, object] = {
        "schema": {"name": "priority4_d1_context_inventory", "version": 1},
        "dataset": "fashion",
        "screen_seed": 17,
        "confirmation_seeds": list(CONFIRMATION_SEEDS),
        "contexts": contexts,
    }
    payload["inventory_identity_sha256"] = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return payload


def select_seed17_recipe(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    if not rows:
        raise ValueError("no completed seed-17 screen rows")
    best = max(float(row["best_validation_macro_f1"]) for row in rows)
    eligible = [row for row in rows if best - float(row["best_validation_macro_f1"]) <= 1e-4]
    return min(
        eligible,
        key=lambda row: (
            int(row["epoch_cap"]),
            float(row["learning_rate"]),
            str(row["context_id"]),
        ),
    )


def resolve_confirmation_contexts(
    inventory: Mapping[str, object], screen_results: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    contexts = inventory.get("contexts")
    if not isinstance(contexts, list):
        raise ValueError("context inventory is malformed")
    screens = [row for row in contexts if row.get("phase") == "screen"]
    confirmations = [row for row in contexts if row.get("phase") == "confirmation"]
    expected_ids = {str(row["context_id"]) for row in screens}
    observed_ids = [str(row.get("context_id", "")) for row in screen_results]
    if set(observed_ids) != expected_ids or len(observed_ids) != len(set(observed_ids)):
        raise ValueError("screen result roster is incomplete, duplicate, or extra")
    indexed = {str(row["context_id"]): row for row in screen_results}
    resolved: list[dict[str, object]] = [dict(row) for row in screens]
    selections: dict[str, dict[str, object]] = {}
    for family in FAMILIES:
        expected_family = [row for row in screens if row["family"] == family]
        rows = [indexed[str(row["context_id"])] for row in expected_family]
        if any(str(row.get("family")) != family for row in rows):
            raise ValueError(f"screen result family mismatch: {family}")
        winner = select_seed17_recipe(rows)
        selections[family] = {
            "selected_seed17_context_id": str(winner["context_id"]),
            "learning_rate": float(winner["learning_rate"]),
            "epoch_cap": int(winner["epoch_cap"]),
            "best_validation_macro_f1": float(winner["best_validation_macro_f1"]),
        }
    for row in confirmations:
        output = dict(row)
        selection = selections[str(row["family"])]
        output.update(selection)
        resolved.append(output)
    payload: dict[str, object] = {
        "schema": {"name": "priority4_d1_resolved_context_inventory", "version": 1},
        "base_inventory_identity_sha256": inventory.get("inventory_identity_sha256"),
        "selection_rule": {
            "metric": "best outer-validation Macro-F1",
            "tolerance": 1e-4,
            "tie_breaks": ["shorter_epoch_cap", "lower_learning_rate", "lexical_context_id"],
        },
        "selected_recipes": selections,
        "contexts": resolved,
    }
    payload["resolved_inventory_identity_sha256"] = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return payload


def validate_cache_manifest(
    manifest: Mapping[str, object], *, expected_key: str, expected_dimension: int
) -> tuple[str, ...]:
    if manifest.get("cache_key") != expected_key:
        raise ValueError("cache key mismatch")
    if int(manifest.get("representation_dimension", -1)) != expected_dimension:
        raise ValueError("representation dimension mismatch")
    identity = manifest.get("identity")
    if not isinstance(identity, Mapping) or identity.get("dtype") != "float32":
        raise ValueError("cache dtype must be float32")
    sample_ids = tuple(str(value) for value in manifest.get("ordered_sample_ids", ()))
    cursor = 0
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("cache shard inventory is empty")
    for expected_index, shard in enumerate(shards):
        if int(shard["index"]) != expected_index:
            raise ValueError("cache shard indices are not contiguous")
        start, stop = int(shard["start"]), int(shard["stop"])
        count = int(shard["sample_count"])
        if start != cursor or stop - start != count:
            raise ValueError("cache shard sample ranges are not contiguous")
        if list(shard["embedding_shape"]) != [count, expected_dimension]:
            raise ValueError("cache shard embedding shape mismatch")
        if shard.get("dtype") != "float32":
            raise ValueError("cache shard dtype mismatch")
        cursor = stop
    if cursor != len(sample_ids):
        raise ValueError("cache shards do not cover the complete ordered sample list")
    return sample_ids


def _read_split_ids(path: Path) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result[str(row["split"])].append(str(row["sample_id"]))
    return {key: tuple(values) for key, values in result.items()}


def verify_validation_reference_inventory(reference_dir: Path) -> dict[str, object]:
    forbidden = [
        path.name
        for path in reference_dir.iterdir()
        if path.is_file() and ("metric" in path.name.casefold() or "test" in path.name.casefold())
    ]
    for path in reference_dir.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        if '"test"' in text.casefold() or '"held_out"' in text.casefold():
            forbidden.append(path.name)
    if forbidden:
        raise ValueError(f"held-out/test exports are forbidden validation references: {sorted(set(forbidden))}")
    verified: dict[str, str] = {}
    for name, expected in REFERENCE_HASHES.items():
        path = reference_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"authoritative validation reference missing: {name}")
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"authoritative validation reference hash mismatch: {name}")
        verified[name] = observed
    return {"status": "PASS", "records_verified": len(verified), "records": verified}


def verify_fashion_bindings(project_root: Path, reference_dir: Path) -> dict[str, object]:
    split_path = project_root / "manifests/splits/fashion_split.csv"
    role_path = project_root / "results/runs/role_manifests/fashion_production_roles_v1.json"
    resource_path = reference_dir / "packet062b_training_resource_manifest.json"
    for path, expected, label in (
        (split_path, SPLIT_MANIFEST_SHA256, "Fashion split manifest"),
        (role_path, ROLE_MANIFEST_SHA256, "Fashion role manifest"),
        (resource_path, RESOURCE_MANIFEST_SHA256, "Packet 062B resource manifest"),
    ):
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")

    manifests: dict[str, Mapping[str, object]] = {}
    for name, expected in CACHE_MANIFEST_HASHES.items():
        path = reference_dir / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"clean cache manifest SHA-256 mismatch: {name}")
        manifests[name] = json.loads(path.read_text(encoding="utf-8"))

    train_image = validate_cache_manifest(manifests["clean_train_image_manifest.json"], expected_key=CACHE_KEYS["train_image"], expected_dimension=2048)
    train_text = validate_cache_manifest(manifests["clean_train_text_manifest.json"], expected_key=CACHE_KEYS["train_text"], expected_dimension=768)
    validation_image = validate_cache_manifest(manifests["clean_validation_image_manifest.json"], expected_key=CACHE_KEYS["validation_image"], expected_dimension=2048)
    validation_text = validate_cache_manifest(manifests["clean_validation_text_manifest.json"], expected_key=CACHE_KEYS["validation_text"], expected_dimension=768)
    if train_image != train_text:
        raise ValueError("clean train modality order mismatch")
    if validation_image != validation_text:
        raise ValueError("outer-validation modality order mismatch")

    split_ids = _read_split_ids(split_path)
    if train_image != split_ids["train"]:
        raise ValueError("clean training cache order differs from frozen train split")
    if validation_image != split_ids["validation"]:
        raise ValueError("outer-validation cache order differs from frozen validation split")

    role_payload = json.loads(role_path.read_text(encoding="utf-8"))
    assignments = role_payload["assignments"]
    assignment_ids = tuple(str(row["sample_id"]) for row in assignments)
    if assignment_ids != train_image:
        raise ValueError("role assignment order differs from frozen training order")
    counts = Counter(str(row["role"]) for row in assignments)
    if dict(counts) != EXPECTED_ROLE_COUNTS:
        raise ValueError("Fashion role counts mismatch")
    overlap = set(train_image).intersection(validation_image)
    if overlap:
        raise ValueError("outer validation overlaps training membership")

    reference = verify_validation_reference_inventory(reference_dir)
    return {
        "status": "PASS",
        "train_sample_count": len(train_image),
        "validation_sample_count": len(validation_image),
        "role_counts": dict(counts),
        "validation_training_overlap": len(overlap),
        "train_ordered_ids_sha256": ordered_text_sha256(train_image),
        "validation_ordered_ids_sha256": ordered_text_sha256(validation_image),
        "head_fit_ordered_ids_sha256": ordered_text_sha256(tuple(str(row["sample_id"]) for row in assignments if row["role"] == "head_fit")),
        "gate_fit_ordered_ids_sha256": ordered_text_sha256(tuple(str(row["sample_id"]) for row in assignments if row["role"] == "gate_fit")),
        "cache_keys": dict(CACHE_KEYS),
        "validation_reference_records_verified": reference["records_verified"],
    }


def verify_adaptive_producer_bindings(project_root: Path) -> dict[str, object]:
    registry_path = project_root / PRODUCER_REGISTRY_PATH
    if not registry_path.is_file() or sha256_file(registry_path) != PRODUCER_REGISTRY_SHA256:
        raise ValueError("producer registry SHA-256 mismatch")
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if payload.get("schema") != {"name": "packet056_adaptive_feature_producers", "version": 1}:
        raise ValueError("producer registry schema mismatch")
    roles = payload.get("role_contract")
    expected_roles = {
        "auxiliary_head_fit_role": "head_fit",
        "feature_extraction_uses_targets": False,
        "future_adaptive_gate_fit_role": "gate_fit",
        "held_out_application_refits_calibration": False,
        "temperature_fit_role": "temperature_fit",
    }
    if roles != expected_roles:
        raise ValueError("producer role contract mismatch")

    rows = [row for row in payload.get("producers", ()) if row.get("dataset_id") == "fashion"]
    roster = [(int(row["seed"]), str(row["modality"])) for row in rows]
    expected_roster = [(seed, modality) for seed in (17, 23, 42) for modality in ("image", "text")]
    if Counter(roster) != Counter(expected_roster) or len(roster) != len(set(roster)):
        raise ValueError("Fashion producer roster is missing, duplicate, or cross-seed")

    verified: list[dict[str, object]] = []
    for row in sorted(rows, key=lambda item: (int(item["seed"]), str(item["modality"]))):
        seed, modality = int(row["seed"]), str(row["modality"])
        checkpoint = row.get("auxiliary_checkpoint")
        temperature = row.get("temperature_artifact")
        caches = row.get("cache_identity")
        output = row.get("output_contract")
        if not all(isinstance(value, Mapping) for value in (checkpoint, temperature, caches, output)):
            raise ValueError(f"incomplete producer record for seed {seed} {modality}")
        if row.get("training_regime") != "clean":
            raise ValueError(f"non-clean producer record for seed {seed} {modality}")
        if row.get("role_manifest_sha256") != ROLE_MANIFEST_SHA256:
            raise ValueError(f"producer role manifest mismatch for seed {seed} {modality}")
        if checkpoint.get("training_role") != "head_fit":
            raise ValueError(f"producer checkpoint role mismatch for seed {seed} {modality}")
        if checkpoint.get("head_implementation") != MODEL_BY_FAMILY[f"{modality}_unimodal"]:
            raise ValueError(f"producer implementation mismatch for seed {seed} {modality}")
        if f"seed-{seed}" not in str(checkpoint.get("run_id", "")) or f"seed-{seed}" not in str(checkpoint.get("path", "")):
            raise ValueError(f"producer checkpoint cross-seed substitution for seed {seed} {modality}")
        if temperature.get("fit_role") != "temperature_fit" or int(temperature.get("sample_count", -1)) != 3_200:
            raise ValueError(f"temperature role/count mismatch for seed {seed} {modality}")
        if temperature.get("membership_sha256") != TEMPERATURE_MEMBERSHIP_SHA256:
            raise ValueError(f"temperature membership mismatch for seed {seed} {modality}")
        if f"seed-{seed}" not in str(temperature.get("path", "")):
            raise ValueError(f"temperature cross-seed substitution for seed {seed} {modality}")
        if caches.get("train") != CACHE_KEYS[f"train_{modality}"] or caches.get("validation") != CACHE_KEYS[f"validation_{modality}"]:
            raise ValueError(f"producer cache identity mismatch for seed {seed} {modality}")
        if output != {
            "label_space_identity": FASHION_LABEL_SPACE_IDENTITY,
            "output_dimension": 142,
            "target_kind": "multiclass",
        }:
            raise ValueError(f"producer output contract mismatch for seed {seed} {modality}")
        verified.append(
            {
                "seed": seed,
                "modality": modality,
                "run_id": str(checkpoint["run_id"]),
                "checkpoint_path": str(checkpoint["path"]),
                "checkpoint_sha256": str(checkpoint["sha256"]),
                "checkpoint_training_role": str(checkpoint["training_role"]),
                "head_checkpoint_fingerprint": str(checkpoint["head_checkpoint_fingerprint"]),
                "temperature_path": str(temperature["path"]),
                "temperature_sha256": str(temperature["sha256"]),
                "temperature_fit_role": str(temperature["fit_role"]),
                "train_cache_key": str(caches["train"]),
                "validation_cache_key": str(caches["validation"]),
                "output_dimension": int(output["output_dimension"]),
                "label_space_identity": str(output["label_space_identity"]),
            }
        )
    return {
        "status": "PASS",
        "registry_path": PRODUCER_REGISTRY_PATH.as_posix(),
        "registry_sha256": PRODUCER_REGISTRY_SHA256,
        "producer_count": len(verified),
        "producers": verified,
    }


def _verify_source_hashes(project_root: Path) -> dict[str, str]:
    verified: dict[str, str] = {}
    for relative, expected in SOURCE_HASHES.items():
        path = project_root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"production source SHA-256 mismatch: {relative}")
        verified[relative] = expected
    for relative in D1_SOURCE_PATHS:
        path = project_root / relative
        if not path.is_file():
            raise ValueError(f"D1 source is missing: {relative}")
        verified[relative] = sha256_file(path)
    return verified


def build_execution_contract(project_root: Path, reference_dir: Path) -> dict[str, object]:
    inventory = build_context_inventory()
    contexts = inventory["contexts"]
    bindings = verify_fashion_bindings(project_root, reference_dir)
    producers = verify_adaptive_producer_bindings(project_root)
    sources = _verify_source_hashes(project_root)
    contract: dict[str, object] = {
        "schema": {"name": "priority4_d1_execution_contract", "version": 1},
        "status": "PASS",
        "scientific_scope": {
            "dataset": "fashion",
            "split": "outer_validation",
            "held_out_test_access": "forbidden",
            "permitted_outputs": "priority4/d1_validation_training only",
        },
        "inventory": {
            "identity_sha256": inventory["inventory_identity_sha256"],
            "context_count": len(contexts),
            "screen_count": sum(row["phase"] == "screen" for row in contexts),
            "confirmation_count": sum(row["phase"] == "confirmation" for row in contexts),
        },
        "training_protocol": {
            "objective": "cross_entropy",
            "batch_size": 64,
            "shuffle": False,
            "drop_last": False,
            "optimizer": {"name": "AdamW", "weight_decay": 0.01},
            "scheduler": {"name": "CosineAnnealingLR", "T_max": "epoch_cap"},
            "checkpoint_selection": "strict highest outer-validation Macro-F1",
            "last_checkpoint_every_epochs": 1,
            "periodic_checkpoint_every_epochs": 5,
            "seed17_selection_tolerance": 1e-4,
            "seed17_tiebreak": ["shorter_epoch_cap", "lower_learning_rate", "lexical_context_id"],
        },
        "runtime_contract": {
            "platform": "Google Colab",
            "gpu_model": "Tesla T4",
            "precision": "unmodified PyTorch defaults",
            "heavy_writers": 1,
            "runtime_probe_required_before_launch": True,
            "python": "3.12",
            "verified_environment_authority": "results/reproducibility/environment-lock.txt",
            "expected_packages": {"torch": "2.11.0", "numpy": "2.5.4", "pyarrow": "23.0.1"},
        },
        "bindings": bindings,
        "adaptive_producers": producers,
        "sources": sources,
        "reference_records": dict(REFERENCE_HASHES),
    }
    contract["execution_contract_identity_sha256"] = hashlib.sha256(canonical_json_bytes(contract)).hexdigest()
    return contract


def _atomic_write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_json_bytes(payload))
    temporary.replace(path)
    reopened = json.loads(path.read_text(encoding="utf-8"))
    if reopened != payload:
        raise RuntimeError(f"published JSON failed reopen verification: {path}")
    return sha256_file(path)


def publish_preflight_contracts(project_root: Path, reference_dir: Path, output_dir: Path) -> dict[str, str]:
    inventory = build_context_inventory()
    contract = build_execution_contract(project_root, reference_dir)
    return {
        "context_inventory.json": _atomic_write_json(output_dir / "context_inventory.json", inventory),
        "execution_contract.json": _atomic_write_json(output_dir / "execution_contract.json", contract),
    }
