"""Fail-closed, resumable D2 held-out evaluation driver.

The access contract is published and re-opened before any held-out payload is
loaded.  Production inference is intentionally separated from the small,
dependency-free contract/persistence API tested on Windows.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
import socket
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EXPECTED_CONTEXTS = 75
EXPECTED_CONDITIONS = 21
EXPECTED_TASK_CELLS = 1575
EXPECTED_ALIGNMENT_RECORDS = 75
EXPECTED_MMIMDB_THRESHOLDS = 25
SPLIT_FILES = {
    "fashion": ("fashion_split.csv", "8108fa69d56be62b76e6d8c84e59c8fe11825682bd3d47d3d0fc9e7ec4af1994"),
    "mmimdb": ("mmimdb_split.csv", "dc631674eb992ebf3617715a0ac395c76ecb2048859b834c68afb9c198f5d422"),
    "n24news": ("n24news_project_split.csv", "3668ca841c469959437357adde268f7e32eb1526d90cca6fa169f5fa6383f6d4"),
}
N24_SPLIT_LOGICAL_SHA256 = "62295d4020c52332f3682e717d9459805ace7eb3b000f2ba3ecc6fd9e94b8ca9"
FROZEN_INPUT_HASHES = {
    "src/robust_mm/evaluation/robustness.py": "a7e8bc7bd4ad20435eb2cd7a43cef8d954fa2261a3637520f55000b3ebaa84e9",
    "src/robust_mm/evaluation/task_metrics.py": "e94c4b0e837fef4121cdaa13d44420c2f3c1d6fdd0082fa34853cac9d3a5186b",
    "src/robust_mm/models/early_fusion.py": "a6de364a61398e73670914d52c6cff5c5abd0c422c1cc95cf9d86c2de6c12d09",
    "configs/models/early_fusion.yaml": "5da9deb434f35ad19d3d9c9ab81e20a5e62022f4cdecfec9995409ffa1e86276",
    "data/processed/fashion/label_map.json": "e41df3daa6efd2a6c1e3a1559a10219051f26ffebb21236aa38854c8b2f8ee08",
    "data/processed/mmimdb/label_map.json": "6b396700e9df16bebc78547e535f8eccd7c076ddb4dc1783bb501a4dcc0c145c",
    "data/processed/n24news/label_map.json": "7beae9421a7bfd1f90542eececb4d40eb9c3892d5208a70062e275c62eb3c0e3",
}
PACKET049_TEST_CONTRACT_SHA256 = "8fae25fede71260b2dcf383a0941dc5bdfefea5f3183bdfa43852c1354c13702"
PACKET049_CACHE_ADOPTION_SHA256 = "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625"
ALIGNMENT_HELPER_SHA256 = "0dcd5dba9f27db64971e4d9fc205c45ec29302d2465c434e071e0d2bb8c615fb"
PACKET049_DRIVER_SHA256 = "18df615a5c4ba1d00edfb770bf94a42be22ccf95c77c4e1355c8473a4fadfaa0"
LABEL_IDENTITIES = [
    {"dataset": "fashion", "class_count": 142, "target_kind": "single_label", "targets_dtype": "int64",
     "label_order_sha256": "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c"},
    {"dataset": "mmimdb", "class_count": 23, "target_kind": "multilabel_binary", "targets_dtype": "float32",
     "label_order_sha256": "400c1215146944d412fd5999f9b259788318dcdef3a462afdf6cc0dbbae024ec"},
    {"dataset": "n24news", "class_count": 24, "target_kind": "single_label", "targets_dtype": "int64",
     "label_order_sha256": "e86a42f8f2a371a3f629ccc15d1e00732ab59821ce2af55b583d2ec836401ea8"},
]
DATASETS = ("fashion", "mmimdb", "n24news")
SEEDS = (101, 211, 307, 401, 503)
LAMBDAS = ((0.0, "0"), (0.01, "0p01"), (0.1, "0p1"), (0.3, "0p3"), (1.0, "1"))
CONDITIONS = (
    "clean", "missing_image", "missing_text",
    "gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe",
    "gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe",
    "jpeg_mild", "jpeg_medium", "jpeg_severe",
    "token_deletion_mild", "token_deletion_medium", "token_deletion_severe",
    "truncation_mild", "truncation_medium", "truncation_severe",
    "wrong_image", "wrong_text", "combined_medium",
)


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def ordered_ids_sha256(values: Sequence[str]) -> str:
    """Packet 049 producer convention: SHA-256 of the compact JSON ID list."""
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ordered_targets_sha256(values: Sequence[Any]) -> str:
    """Identity of already type-normalised targets in frozen sample order."""
    return canonical_sha256(list(values))


def _expected_context_metadata() -> dict[str, dict[str, object]]:
    return {
        f"d2-sweep.v1::{dataset}::seed-{seed}::lambda-{token}": {
            "dataset": dataset,
            "seed": seed,
            "alignment_lambda": value,
        }
        for dataset in DATASETS
        for seed in SEEDS
        for value, token in LAMBDAS
    }


def expected_context_ids() -> tuple[str, ...]:
    return tuple(_expected_context_metadata())


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_after_hash(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, observed {observed}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not a JSON object")
    return value


def verify_packet049_authorities(authority_root: Path | str) -> dict[str, Any]:
    """Hash authorities before parsing and enforce the frozen test/cache gates."""
    root = Path(authority_root)
    contract = _load_json_after_hash(
        root / "packet049_test_phase_contract.json",
        PACKET049_TEST_CONTRACT_SHA256,
        "Packet 049 test contract",
    )
    adoption = _load_json_after_hash(
        root / "packet049_cache_adoption_summary.json",
        PACKET049_CACHE_ADOPTION_SHA256,
        "Packet 049 cache-adoption summary",
    )
    if contract.get("split") != "test" or contract.get("condition_count") != EXPECTED_CONDITIONS:
        raise ValueError("Packet 049 test contract split/condition gate failed")
    if tuple(contract.get("conditions") or ()) != CONDITIONS:
        raise ValueError("Packet 049 test contract condition roster changed")
    expected_memberships = {
        "fashion": (3555, "bb3c69a902dd609bc6f7e3d9b2801b3fd4ef75ca7208434a8fe210401780c157"),
        "mmimdb": (7799, "e0b578d226e9f3aaba39ee9cd1fded7abf93010091f719bd20ea1871b0fe744b"),
        "n24news": (6096, "3ce5b6dbb0832b7e7c911d088bff1564b4bf0f52a7d05c2879c24a8442915513"),
    }
    memberships = {str(row.get("dataset")): row for row in contract.get("test_memberships") or []}
    if set(memberships) != set(expected_memberships):
        raise ValueError("Packet 049 test membership dataset roster changed")
    for dataset, (count, digest) in expected_memberships.items():
        row = memberships[dataset]
        if row.get("sample_count") != count or row.get("ordered_id_digest") != digest:
            raise ValueError(f"Packet 049 test membership changed: {dataset}")
        _require_sha256(row.get("manifest_sha256"), f"{dataset} test manifest sha256")
    expected_gates = {
        "total_gate": (102, 102), "stress_gate": (90, 90), "clean_gate": (12, 12),
    }
    for name, (complete, required) in expected_gates.items():
        gate = adoption.get(name) or {}
        if gate != {"complete": complete, "passed": True, "required": required}:
            raise ValueError(f"Packet 049 cache-adoption {name} failed")
    preflight = adoption.get("production_preflight") or {}
    if preflight.get("status") != "passed":
        raise ValueError("Packet 049 cache-adoption production preflight is not passed")
    if preflight.get("classification_counts", {}).get("CONFLICT — STOP") != 0:
        raise ValueError("Packet 049 cache-adoption contains conflicts")
    return {
        "test_contract": contract,
        "test_contract_sha256": PACKET049_TEST_CONTRACT_SHA256,
        "cache_adoption": adoption,
        "cache_adoption_sha256": PACKET049_CACHE_ADOPTION_SHA256,
    }


def verify_fashion_label_authority(project_root: Path | str) -> dict[str, Any]:
    """Bind the 142-output Fashion task to its frozen label-map identity."""
    project = Path(project_root).resolve()
    path = project / "data/processed/fashion/label_map.json"
    if not path.is_file():
        raise FileNotFoundError(f"Fashion label-map authority is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    fashion = next(row for row in LABEL_IDENTITIES if row["dataset"] == "fashion")
    if (
        value.get("dataset") != "fashion"
        or value.get("class_count") != 142
        or len(value.get("labels") or []) != 142
        or len(value.get("label_to_index") or {}) != 142
        or value.get("mapping_sha256") != fashion["label_order_sha256"]
    ):
        raise ValueError("Fashion label-map authority does not bind the frozen 142-class output")
    return {
        "path": path.relative_to(project).as_posix(),
        "sha256": sha256_file(path),
        "class_count": 142,
        "label_order_sha256": value["mapping_sha256"],
    }


def _project_relative_checkpoint_path(project_root: Path, source_run: str) -> Path:
    normalised = source_run.replace("\\", "/")
    marker = "/results/"
    if marker not in normalised:
        raise ValueError(f"reuse source run is not under the project results namespace: {source_run}")
    return project_root / ("results/" + normalised.split(marker, 1)[1]) / "checkpoints" / "best.pt"


def build_checkpoint_and_threshold_bindings(
    project_root: Path | str,
    sweep_root: Path | str,
    *,
    verify_checkpoint_files: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve the accepted 72 trained plus three reuse checkpoints and 25 thresholds."""
    project = Path(project_root).resolve()
    sweep = Path(sweep_root).resolve()
    contexts_record = json.loads((sweep / "context_inventory.json").read_text(encoding="utf-8"))
    contexts = list(contexts_record.get("contexts") or [])
    if [row.get("context_id") for row in contexts] != list(expected_context_ids()):
        raise ValueError("accepted sweep context inventory differs from the canonical roster")
    checkpoint_inventory = json.loads((sweep / "checkpoint_inventory.json").read_text(encoding="utf-8"))
    if checkpoint_inventory.get("status") != "PASS":
        raise ValueError("accepted checkpoint inventory is not PASS")
    trained_best = {
        str(row.get("context_id")): row
        for row in checkpoint_inventory.get("entries") or []
        if row.get("kind") == "best"
    }
    small = json.loads((sweep / "small_record_inventory.json").read_bytes())
    accepted = {row["path"]: row["sha256"] for row in small["entries"]}
    checkpoint_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for context in contexts:
        context_id = str(context["context_id"])
        metadata = _expected_context_metadata()[context_id]
        run_dir = sweep / "runs" / context_id.replace("::", "__")
        execution = str(context.get("execution"))
        if execution == "train":
            inventory_row = trained_best.get(context_id)
            if inventory_row is None:
                raise ValueError(f"best checkpoint inventory row is missing: {context_id}")
            checkpoint_path = sweep / str(inventory_row["path"])
            checkpoint_sha = _require_sha256(inventory_row.get("sha256"), "best checkpoint sha256")
            result_path = run_dir / "result.json"
            result = _load_json_after_hash(result_path, accepted[result_path.relative_to(sweep).as_posix()], context_id)
            if result.get("best_checkpoint_sha256") != checkpoint_sha or result.get("state") != "complete":
                raise ValueError(f"accepted result/checkpoint binding mismatch: {context_id}")
        elif execution == "reuse":
            reuse_path = run_dir / "reuse_binding.json"
            reuse = _load_json_after_hash(reuse_path, accepted[reuse_path.relative_to(sweep).as_posix()], context_id)
            if reuse.get("status") != "PASS" or reuse.get("logical_context", {}).get("context_id") != context_id:
                raise ValueError(f"reuse binding is invalid: {context_id}")
            checkpoint_sha = _require_sha256(reuse.get("best_checkpoint_sha256"), "reuse checkpoint sha256")
            checkpoint_path = _project_relative_checkpoint_path(project, str(reuse.get("source_run")))
            result_path = checkpoint_path.parent.parent / "result.json"
            result = _load_json_after_hash(result_path, reuse["source_result_sha256"], context_id)
            if result.get("best_checkpoint_sha256") != checkpoint_sha or result.get("state") != "complete":
                raise ValueError(f"reuse result/checkpoint binding mismatch: {context_id}")
        else:
            raise ValueError(f"unsupported context execution mode: {context_id}: {execution}")
        if verify_checkpoint_files:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"accepted best checkpoint is missing: {checkpoint_path}")
            observed = sha256_file(checkpoint_path)
            if observed != checkpoint_sha:
                raise ValueError(f"accepted best checkpoint SHA-256 mismatch: {context_id}")
        try:
            relative_path = checkpoint_path.relative_to(project).as_posix()
        except ValueError:
            relative_path = checkpoint_path.as_posix()
        checkpoint_rows.append({
            "context_id": context_id,
            **metadata,
            "execution": execution,
            "path": relative_path,
            "sha256": checkpoint_sha,
        })
        if metadata["dataset"] == "mmimdb":
            threshold = result.get("selected_threshold")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
                raise ValueError(f"MM-IMDb selected threshold is invalid: {context_id}")
            threshold_rows.append({
                "context_id": context_id,
                **metadata,
                "threshold": float(threshold),
                "source_result_path": result_path.relative_to(project).as_posix(),
                "source_result_sha256": sha256_file(result_path),
            })
    if len(checkpoint_rows) != EXPECTED_CONTEXTS or len(threshold_rows) != EXPECTED_MMIMDB_THRESHOLDS:
        raise ValueError("accepted checkpoint/threshold roster is incomplete")
    return checkpoint_rows, threshold_rows


def build_condition_cache_bindings(
    project_root: Path | str,
    authority_bundle: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Bind every dataset/condition to Packet 049 manifests, caches, and donors."""
    from robust_mm.data.corruption_manifest import validate_condition_manifest
    project = Path(project_root).resolve()
    contract = authority_bundle.get("test_contract") or {}
    adoption = authority_bundle.get("cache_adoption") or {}
    memberships = {str(row["dataset"]): row for row in contract.get("test_memberships") or []}
    preflight = adoption.get("production_preflight") or {}
    clean_rows = {
        (str(row.get("dataset")), str(row.get("modality"))): row
        for row in preflight.get("clean_rows") or []
        if row.get("split") == "test"
    }
    stress_rows = {
        (str(row.get("dataset")), str(row.get("condition"))): row
        for row in preflight.get("rows") or []
        if row.get("split") == "test"
    }
    if len(clean_rows) != 6 or len(stress_rows) != 45:
        raise ValueError(
            f"Packet 049 test cache roster must contain 6 clean and 45 stress resources; "
            f"observed {len(clean_rows)} and {len(stress_rows)}"
        )
    image_conditions = {
        condition for condition in CONDITIONS
        if condition.startswith(("gaussian_noise_", "gaussian_blur_", "jpeg_"))
    }
    text_conditions = {
        condition for condition in CONDITIONS
        if condition.startswith(("token_deletion_", "truncation_"))
    }
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        membership = memberships[dataset]
        clean_image = clean_rows[(dataset, "image")]["cache_key"]
        clean_text = clean_rows[(dataset, "text")]["cache_key"]
        for condition in CONDITIONS:
            manifest_relative = (
                f"manifests/corruption_manifests/{dataset}/"
                f"{dataset}__test__{condition}__seed-42.json"
            )
            manifest_path = project / manifest_relative
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Packet 049 condition manifest is missing: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_condition_manifest(manifest)
            expected_split = N24_SPLIT_LOGICAL_SHA256 if dataset == "n24news" else SPLIT_FILES[dataset][1]
            if manifest.get("split_identity_sha256") != expected_split:
                raise ValueError(f"condition split identity mismatch: {dataset}/{condition}")
            condition_metadata = manifest.get("condition") or {}
            if (
                manifest.get("dataset") != dataset
                or manifest.get("base_split") != "test"
                or manifest.get("split_role") != "evaluation"
                or manifest.get("global_corruption_seed") != 42
                or manifest.get("row_count") != membership["sample_count"]
                or condition_metadata.get("condition_id") != condition
            ):
                raise ValueError(f"Packet 049 condition manifest metadata mismatch: {dataset}/{condition}")
            manifest_rows = manifest.get("rows") or []
            sample_ids = [str(row.get("sample_id")) for row in manifest_rows]
            if len(sample_ids) != membership["sample_count"] or ordered_ids_sha256(sample_ids) != membership["ordered_id_digest"]:
                raise ValueError(f"Packet 049 condition membership/order mismatch: {dataset}/{condition}")
            image_cache = clean_image
            text_cache = clean_text
            if condition in image_conditions:
                cache_row = stress_rows[(dataset, condition)]
                if cache_row.get("corruption_fingerprint") != manifest.get("corruption_fingerprint_sha256"):
                    raise ValueError(f"Packet 049 image cache fingerprint mismatch: {dataset}/{condition}")
                image_cache = cache_row["cache_key"]
            elif condition in text_conditions:
                cache_row = stress_rows[(dataset, condition)]
                if cache_row.get("corruption_fingerprint") != manifest.get("corruption_fingerprint_sha256"):
                    raise ValueError(f"Packet 049 text cache fingerprint mismatch: {dataset}/{condition}")
                text_cache = cache_row["cache_key"]
            elif condition == "combined_medium":
                image_cache = stress_rows[(dataset, "gaussian_noise_medium")]["cache_key"]
                text_cache = stress_rows[(dataset, "token_deletion_medium")]["cache_key"]
            donor_mapping_sha256 = None
            if condition in {"wrong_image", "wrong_text"}:
                donor_pairs = [
                    [row.get("sample_id"), row.get("source_sample_id_if_swapped")]
                    for row in manifest_rows
                ]
                membership_ids = set(sample_ids)
                if any(donor not in membership_ids or donor == target for target, donor in donor_pairs):
                    raise ValueError(f"Packet 049 donor mapping is incomplete: {dataset}/{condition}")
                donor_mapping_sha256 = canonical_sha256(donor_pairs)
            rows.append({
                "dataset": dataset,
                "condition": condition,
                "condition_manifest_path": manifest_relative,
                "condition_manifest_sha256": sha256_file(manifest_path),
                "corruption_fingerprint_sha256": manifest.get("corruption_fingerprint_sha256"),
                "ordered_id_digest": membership["ordered_id_digest"],
                "sample_count": membership["sample_count"],
                "availability": condition_metadata.get("availability"),
                "image_cache_key": image_cache,
                "text_cache_key": text_cache,
                "donor_mapping_sha256": donor_mapping_sha256,
            })
    if len(rows) != len(DATASETS) * len(CONDITIONS):
        raise AssertionError("condition/cache binding roster is incomplete")
    return rows


def _require_sha256(value: object, name: str) -> str:
    text = str(value or "")
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text.lower()):
        raise ValueError(f"{name} must be a 64-character SHA-256")
    return text.lower()


def atomic_publish_json(path: Path | str, payload: object) -> str:
    """Publish once, permit byte-identical resume, reject conflicting state."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    digest = hashlib.sha256(encoded).hexdigest()
    if target.is_file():
        existing = target.read_bytes()
        if existing != encoded:
            raise ValueError(f"conflicting durable record: {target}")
        return hashlib.sha256(existing).hexdigest()
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(encoded)
    os.replace(temporary, target)
    if sha256_file(target) != digest:
        raise IOError(f"atomic publication verification failed: {target}")
    return digest


class SingleWriterLock:
    """Small O_EXCL lock whose stale state is never silently overwritten."""

    def __init__(self, path: Path | str, *, owner: str):
        self.path = Path(path)
        self.owner = owner
        self._owned = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({
            "owner": self.owner,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }, sort_keys=True).encode("utf-8") + b"\n"
        try:
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError as exc:
            raise RuntimeError(f"writer lock already exists: {self.path}") from exc
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        self._owned = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._owned:
            self.path.unlink(missing_ok=True)
            self._owned = False
        return False


def validate_access_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("status") != "PASS":
        raise ValueError("held-out access contract is not PASS")
    contexts = list(contract.get("contexts") or [])
    conditions = list(contract.get("conditions") or [])
    task_ids = list(contract.get("task_cell_ids") or [])
    alignment_ids = list(contract.get("alignment_record_ids") or [])
    checkpoints = list(contract.get("checkpoint_bindings") or [])
    model_configurations = list(contract.get("model_configurations") or [])
    thresholds = list(contract.get("mmimdb_threshold_bindings") or [])
    memberships = list(contract.get("membership_bindings") or [])
    condition_bindings = list(contract.get("condition_cache_bindings") or [])
    labels = list(contract.get("label_bindings") or [])
    checks = [
        ("contexts", contexts, EXPECTED_CONTEXTS),
        ("conditions", conditions, EXPECTED_CONDITIONS),
        ("task cells", task_ids, EXPECTED_TASK_CELLS),
        ("alignment records", alignment_ids, EXPECTED_ALIGNMENT_RECORDS),
        ("checkpoint bindings", checkpoints, EXPECTED_CONTEXTS),
        ("model configurations", model_configurations, EXPECTED_CONTEXTS),
        ("MM-IMDb threshold bindings", thresholds, EXPECTED_MMIMDB_THRESHOLDS),
        ("membership bindings", memberships, 3),
        ("condition/cache bindings", condition_bindings, 63),
        ("label bindings", labels, 3),
    ]
    for name, values, expected in checks:
        if len(values) != expected:
            raise ValueError(f"{name} inventory must contain exactly {expected}; observed {len(values)}")
        identities = [canonical_sha256(v) if isinstance(v, Mapping) else str(v) for v in values]
        if len(set(identities)) != expected:
            raise ValueError(f"{name} inventory contains duplicates")
    expected_metadata = _expected_context_metadata()
    expected_contexts = tuple(expected_metadata)
    if tuple(contexts) != expected_contexts:
        raise ValueError("contexts do not match the canonical dataset/seed/lambda roster")
    if tuple(conditions) != CONDITIONS:
        raise ValueError("conditions do not match the frozen 21-condition roster")
    expected_task_ids = {f"{context}::{condition}" for context in contexts for condition in conditions}
    if set(task_ids) != expected_task_ids:
        raise ValueError("task cell inventory does not equal the 75 x 21 Cartesian product (1575)")
    expected_alignment_ids = {f"{context}::clean-alignment" for context in expected_contexts}
    if set(alignment_ids) != expected_alignment_ids:
        raise ValueError("alignment record inventory does not match the canonical context roster")

    checkpoint_by_context = {str(row.get("context_id")): row for row in checkpoints}
    if set(checkpoint_by_context) != set(expected_contexts):
        raise ValueError("checkpoint binding context roster does not match the canonical context roster")
    for row in checkpoints:
        _require_sha256(row.get("sha256"), "checkpoint binding sha256")
        expected = expected_metadata[str(row["context_id"])]
        if any(row.get(field) != value for field, value in expected.items()):
            raise ValueError(f"checkpoint binding metadata mismatch: {row['context_id']}")
    configuration_by_context = {str(row.get("context_id")): row for row in model_configurations}
    if set(configuration_by_context) != set(expected_contexts):
        raise ValueError("model configuration context roster does not match the canonical context roster")
    for context_id, row in configuration_by_context.items():
        expected = expected_metadata[context_id]
        required = {
            **expected,
            "recipe": "B",
            "projection_dimension": 256,
            "fitting_role": "head_fit",
            "batch_size": 64,
            "epoch_cap": 100,
            "shuffle": False,
            "temperature": 0.07,
        }
        if any(row.get(field) != value for field, value in required.items()):
            raise ValueError(f"model configuration mismatch: {context_id}")

    expected_threshold_contexts = {
        context for context, metadata in expected_metadata.items()
        if metadata["dataset"] == "mmimdb"
    }
    threshold_by_context = {str(row.get("context_id")): row for row in thresholds}
    if set(threshold_by_context) != expected_threshold_contexts:
        raise ValueError("threshold binding context roster does not match the 25 MM-IMDb contexts")
    for row in thresholds:
        value = row.get("threshold")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise ValueError("MM-IMDb threshold binding is invalid")
        expected = expected_metadata[str(row["context_id"])]
        if any(row.get(field) != expected_value for field, expected_value in expected.items()):
            raise ValueError(f"threshold binding metadata mismatch: {row['context_id']}")
    membership_by_dataset = {str(row.get("dataset")): row for row in memberships}
    expected_memberships = {
        "fashion": (3555, "bb3c69a902dd609bc6f7e3d9b2801b3fd4ef75ca7208434a8fe210401780c157"),
        "mmimdb": (7799, "e0b578d226e9f3aaba39ee9cd1fded7abf93010091f719bd20ea1871b0fe744b"),
        "n24news": (6096, "3ce5b6dbb0832b7e7c911d088bff1564b4bf0f52a7d05c2879c24a8442915513"),
    }
    if set(membership_by_dataset) != set(expected_memberships):
        raise ValueError("membership binding dataset roster changed")
    for dataset, (sample_count, digest) in expected_memberships.items():
        row = membership_by_dataset[dataset]
        if row.get("sample_count") != sample_count or row.get("ordered_id_digest") != digest:
            raise ValueError(f"membership binding changed: {dataset}")
        _require_sha256(row.get("manifest_sha256"), f"{dataset} membership manifest sha256")
    if {(str(row.get("dataset")), str(row.get("condition"))) for row in condition_bindings} != {
        (dataset, condition) for dataset in DATASETS for condition in CONDITIONS
    }:
        raise ValueError("condition/cache binding roster changed")
    for row in condition_bindings:
        _require_sha256(row.get("condition_manifest_sha256"), "condition manifest sha256")
        _require_sha256(row.get("image_cache_key"), "image cache key")
        _require_sha256(row.get("text_cache_key"), "text cache key")
    if labels != LABEL_IDENTITIES:
        raise ValueError("label binding roster changed")
    helper = contract.get("alignment_helper") or {}
    if helper != {
        "path": "src/robust_mm/evaluation/alignment.py",
        "sha256": ALIGNMENT_HELPER_SHA256,
        "shuffle_protocol": "alignment-shuffle-v1",
        "cka_protocol": "cka-v1",
        "cka_max_samples": 2000,
    }:
        raise ValueError("accepted alignment helper binding changed")
    packet049 = contract.get("packet049_driver")
    if packet049 is not None and packet049 != {
        "path": "results/stress_tests/packet049_validation_driver.py",
        "sha256": PACKET049_DRIVER_SHA256,
    }:
        raise ValueError("accepted Packet 049 evaluation driver binding changed")
    if contract.get("protected_hashes_verified") is not True:
        raise ValueError("protected hashes were not verified")
    if contract.get("heldout_access_authorized") is not True:
        raise ValueError("held-out access is not authorized")


def require_access_freeze(contract_path: Path | str, audit_path: Path | str) -> dict[str, Any]:
    contract_file, audit_file = Path(contract_path), Path(audit_path)
    if not contract_file.is_file() or not audit_file.is_file():
        raise RuntimeError("held-out access freeze is incomplete")
    contract = json.loads(contract_file.read_text(encoding="utf-8"))
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    validate_access_contract(contract)
    if audit.get("status") != "PASS":
        raise RuntimeError("pre-access audit is not PASS")
    if audit.get("contract_file_sha256") != sha256_file(contract_file):
        raise RuntimeError("pre-access audit contract hash mismatch")
    return contract


def _matrix_shape(value: object) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("raw logits must be a two-dimensional sequence")
    rows = list(value)
    if not rows:
        raise ValueError("raw logits are empty")
    if not all(isinstance(row, Sequence) and not isinstance(row, (str, bytes)) for row in rows):
        raise ValueError("raw logits must be a two-dimensional sequence")
    widths = {len(row) for row in rows}
    if len(widths) != 1 or next(iter(widths)) < 1:
        raise ValueError("raw logits have inconsistent row widths")
    return len(rows), next(iter(widths))


def _normalise_targets(
    targets: object, *, target_kind: str, targets_dtype: str,
    sample_count: int, class_count: int,
) -> list[Any]:
    if not isinstance(targets, list) or len(targets) != sample_count:
        raise ValueError("targets are missing or incomplete")
    if target_kind == "single_label":
        if targets_dtype != "int64":
            raise ValueError("single-label targets_dtype must be int64")
        normalised: list[int] = []
        for value in targets:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < class_count:
                raise ValueError("single-label target is not an integer in the frozen class range")
            normalised.append(int(value))
        return normalised
    if target_kind == "multilabel_binary":
        if targets_dtype != "float32":
            raise ValueError("multilabel targets_dtype must be float32")
        normalised_rows: list[list[float]] = []
        for row in targets:
            if not isinstance(row, list) or len(row) != class_count:
                raise ValueError("multilabel target shape differs from the frozen label space")
            normalised_row: list[float] = []
            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) not in (0.0, 1.0):
                    raise ValueError("multilabel target must contain only finite binary values")
                normalised_row.append(float(value))
            normalised_rows.append(normalised_row)
        return normalised_rows
    raise ValueError(f"unsupported target_kind: {target_kind}")


def validate_task_payload(payload: Mapping[str, Any], binding: Mapping[str, Any]) -> None:
    if payload.get("schema") != {"name": "d2_heldout_task_cell", "version": 1}:
        raise ValueError("task payload schema mismatch")
    for field in (
        "logical_id", "context_id", "dataset", "condition", "checkpoint_sha256",
        "threshold", "decision_rule", "ordered_ids_sha256", "label_order_sha256",
        "cache_identity_sha256", "sample_count", "class_count", "target_kind",
        "targets_dtype", "ordered_targets_sha256",
    ):
        if payload.get(field) != binding.get(field):
            raise ValueError(f"{field} binding mismatch")
    if "logits" not in payload:
        raise ValueError("raw logits are mandatory")
    rows, columns = _matrix_shape(payload["logits"])
    if [rows, columns] != list(payload.get("logits_shape") or []):
        raise ValueError("logits_shape mismatch")
    if rows != int(binding["sample_count"]) or columns != int(binding["class_count"]):
        raise ValueError("raw logits shape differs from frozen binding")
    if payload.get("logits_dtype") != "float32":
        raise ValueError("logits_dtype must be float32")
    for row in payload["logits"]:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in row):
            raise ValueError("raw logits contain non-finite values")
    sample_ids = payload.get("sample_ids")
    targets = payload.get("targets")
    if not isinstance(sample_ids, list) or len(sample_ids) != rows or len(set(sample_ids)) != rows:
        raise ValueError("sample IDs are missing, duplicate, or incomplete")
    if not all(isinstance(value, str) and value for value in sample_ids):
        raise ValueError("sample IDs must be non-empty strings")
    authoritative_ids = binding.get("authoritative_sample_ids")
    if not isinstance(authoritative_ids, list) or not all(isinstance(value, str) and value for value in authoritative_ids):
        raise ValueError("authoritative ordered sample IDs are absent from the binding")
    if ordered_ids_sha256(authoritative_ids) != binding["ordered_ids_sha256"]:
        raise ValueError("authoritative ordered sample IDs do not match the bound digest")
    if sample_ids != authoritative_ids or ordered_ids_sha256(sample_ids) != binding["ordered_ids_sha256"]:
        raise ValueError("ordered sample IDs differ from the authoritative bound membership")

    target_kind = str(binding.get("target_kind"))
    targets_dtype = str(binding.get("targets_dtype"))
    dataset_target_contract = {
        "fashion": ("single_label", "int64"),
        "mmimdb": ("multilabel_binary", "float32"),
        "n24news": ("single_label", "int64"),
    }
    expected_target_contract = dataset_target_contract.get(str(binding.get("dataset")))
    if expected_target_contract is None or (target_kind, targets_dtype) != expected_target_contract:
        raise ValueError(
            f"dataset target contract mismatch: {binding.get('dataset')} requires "
            f"{expected_target_contract}, observed {(target_kind, targets_dtype)}"
        )
    normalised = _normalise_targets(
        targets, target_kind=target_kind, targets_dtype=targets_dtype,
        sample_count=rows, class_count=columns,
    )
    authoritative = _normalise_targets(
        binding.get("authoritative_targets"), target_kind=target_kind,
        targets_dtype=targets_dtype, sample_count=rows, class_count=columns,
    )
    if ordered_targets_sha256(authoritative) != binding["ordered_targets_sha256"]:
        raise ValueError("authoritative ordered targets do not match the bound target identity")
    if normalised != authoritative or ordered_targets_sha256(normalised) != binding["ordered_targets_sha256"]:
        raise ValueError("ordered targets differ from the authoritative evaluation bundle")
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("task metrics are missing")
    for name, value in metrics.items():
        if (
            not isinstance(name, str)
            or not name
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"task metric {name!r} contains a non-finite or invalid value")
    primary_metric = payload.get("primary_metric")
    if not isinstance(primary_metric, str) or primary_metric not in metrics:
        raise ValueError("task primary_metric is absent from the finite metric payload")


def load_and_validate_task_payload(
    path: Path | str, binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Reopen a durable task cell and repeat every scientific binding check."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"durable task payload is missing: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"durable task payload is not an object: {source}")
    validate_task_payload(payload, binding)
    return payload


def load_indexed_task_payload(
    path: Path | str,
    binding: Mapping[str, Any],
    recorded_sha256: str,
) -> dict[str, Any]:
    """Grant resume credit only to the exact payload bytes recorded at publication."""
    source = Path(path)
    expected = _require_sha256(recorded_sha256, "recorded payload sha256")
    if not source.is_file():
        raise FileNotFoundError(f"durable task payload is missing: {source}")
    observed = sha256_file(source)
    if observed != expected:
        raise ValueError(
            f"recorded payload SHA-256 mismatch: expected {expected}, observed {observed}: {source}"
        )
    return load_and_validate_task_payload(source, binding)


def validate_and_publish_task_payload(
    path: Path | str, payload: Mapping[str, Any], binding: Mapping[str, Any],
) -> str:
    """Validate before publication, then reopen and validate before resume credit."""
    validate_task_payload(payload, binding)
    digest = atomic_publish_json(path, payload)
    load_and_validate_task_payload(path, binding)
    if sha256_file(path) != digest:
        raise IOError(f"durable task payload hash changed after publication: {path}")
    return digest


def atomic_replace_json(path: Path | str, payload: object) -> str:
    """Atomically replace a mutable ledger and verify the published bytes."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    digest = hashlib.sha256(encoded).hexdigest()
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(encoded)
    os.replace(temporary, target)
    if sha256_file(target) != digest:
        raise IOError(f"atomic ledger publication verification failed: {target}")
    return digest


def _task_payload_relative_path(logical_id: str) -> str:
    if not logical_id or any(part in {"", ".", ".."} for part in logical_id.split("::")):
        raise ValueError("task logical_id is not a safe canonical identifier")
    return f"task_cells/{logical_id.replace('::', '__')}.json"


def _load_task_index(output_root: Path) -> dict[str, Any]:
    path = output_root / "task_cell_index.json"
    if not path.is_file():
        return {
            "schema": {"name": "d2_heldout_task_cell_index", "version": 1},
            "entry_count": 0,
            "entries": [],
        }
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != {"name": "d2_heldout_task_cell_index", "version": 1}:
        raise ValueError("task cell index schema mismatch")
    entries = list(value.get("entries") or [])
    if value.get("entry_count") != len(entries):
        raise ValueError("task cell index entry_count mismatch")
    identities = [str(row.get("logical_id")) for row in entries]
    if len(set(identities)) != len(identities):
        raise ValueError("task cell index contains duplicate logical IDs")
    return value


def publish_indexed_task_payload(
    output_root: Path | str,
    payload: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish one immutable task payload and atomically bind its exact bytes in the index."""
    root = Path(output_root)
    logical_id = str(binding.get("logical_id") or "")
    if payload.get("logical_id") != logical_id:
        raise ValueError("logical_id binding mismatch")
    relative = _task_payload_relative_path(logical_id)
    target = root / relative
    index = _load_task_index(root)
    by_id = {str(row["logical_id"]): dict(row) for row in index["entries"]}
    existing = by_id.get(logical_id)
    if existing is not None:
        if existing.get("path") != relative:
            raise ValueError(f"task index path mismatch: {logical_id}")
        load_indexed_task_payload(target, binding, str(existing.get("sha256")))
        return existing
    if target.exists():
        raise ValueError(f"unindexed task payload already exists: {target}")
    digest = validate_and_publish_task_payload(target, payload, binding)
    entry = {
        "logical_id": logical_id,
        "context_id": str(binding["context_id"]),
        "dataset": str(binding["dataset"]),
        "condition": str(binding["condition"]),
        "path": relative,
        "bytes": target.stat().st_size,
        "sha256": digest,
    }
    entries = list(index["entries"]) + [entry]
    updated = {
        "schema": {"name": "d2_heldout_task_cell_index", "version": 1},
        "entry_count": len(entries),
        "entries": entries,
    }
    atomic_replace_json(root / "task_cell_index.json", updated)
    reopened = _load_task_index(root)
    if reopened != updated:
        raise IOError("task cell index changed after publication")
    load_indexed_task_payload(target, binding, digest)
    return entry


def reconcile_task_index(
    output_root: Path | str,
    bindings_by_logical_id: Mapping[str, Mapping[str, Any]],
    expected_logical_ids: Sequence[str],
    *,
    require_complete: bool = True,
) -> list[dict[str, Any]]:
    """Reopen every indexed payload by its recorded hash and reject orphans/conflicts."""
    root = Path(output_root)
    index = _load_task_index(root)
    entries = [dict(row) for row in index["entries"]]
    expected = list(expected_logical_ids)
    if len(set(expected)) != len(expected):
        raise ValueError("expected task logical-ID roster contains duplicates")
    actual = {str(row.get("logical_id")) for row in entries}
    expected_set = set(expected)
    if not actual.issubset(expected_set) or (require_complete and actual != expected_set):
        raise ValueError(
            f"task index logical-ID set mismatch: expected {len(expected_set)}, observed {len(actual)}"
        )
    indexed_paths: set[str] = set()
    for row in entries:
        logical_id = str(row.get("logical_id"))
        binding = bindings_by_logical_id.get(logical_id)
        if binding is None:
            raise ValueError(f"task index has no scientific binding: {logical_id}")
        relative = str(row.get("path") or "")
        if relative != _task_payload_relative_path(logical_id):
            raise ValueError(f"task index path mismatch: {logical_id}")
        if any(row.get(key) != binding[key] for key in ("context_id", "dataset", "condition")):
            raise ValueError(f"task index scientific identity mismatch: {logical_id}")
        indexed_paths.add(relative)
        source = root / relative
        load_indexed_task_payload(source, binding, str(row.get("sha256")))
        if row.get("bytes") != source.stat().st_size:
            raise ValueError(f"task index byte count mismatch: {logical_id}")
    task_root = root / "task_cells"
    actual_files = {
        path.relative_to(root).as_posix()
        for path in task_root.glob("*.json")
    } if task_root.is_dir() else set()
    if actual_files != indexed_paths:
        raise ValueError("task payload namespace contains missing or orphaned files")
    return entries


def _alignment_record_relative_path(logical_id: str) -> str:
    if not logical_id or any(part in {"", ".", ".."} for part in logical_id.split("::")):
        raise ValueError("alignment logical_id is not a safe canonical identifier")
    return f"alignment_clean/{logical_id.replace('::', '__')}.json"


def _alignment_raw_relative_path(logical_id: str) -> str:
    if not logical_id or any(part in {"", ".", ".."} for part in logical_id.split("::")):
        raise ValueError("alignment logical_id is not a safe canonical identifier")
    return f"alignment_clean/raw/{logical_id.replace('::', '__')}.pt"


def _load_alignment_index(output_root: Path) -> dict[str, Any]:
    path = output_root / "alignment_index.json"
    if not path.is_file():
        return {
            "schema": {"name": "d2_heldout_alignment_index", "version": 1},
            "entry_count": 0,
            "entries": [],
        }
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != {"name": "d2_heldout_alignment_index", "version": 1}:
        raise ValueError("alignment index schema mismatch")
    entries = list(value.get("entries") or [])
    if value.get("entry_count") != len(entries):
        raise ValueError("alignment index entry_count mismatch")
    identities = [str(row.get("logical_id")) for row in entries]
    if len(set(identities)) != len(identities):
        raise ValueError("alignment index contains duplicate logical IDs")
    return value


def validate_alignment_record(
    record: Mapping[str, Any], binding: Mapping[str, Any],
) -> None:
    if record.get("schema") != {"name": "d2_heldout_clean_alignment", "version": 1}:
        raise ValueError("alignment record schema mismatch")
    for field in (
        "logical_id", "context_id", "dataset", "checkpoint_sha256",
        "ordered_ids_sha256", "condition_manifest_sha256", "sample_count",
        "projection_dimension",
    ):
        if record.get(field) != binding.get(field):
            raise ValueError(f"alignment {field} binding mismatch")
    sample_ids = record.get("sample_ids")
    if (
        not isinstance(sample_ids, list)
        or len(sample_ids) != int(binding["sample_count"])
        or len(set(sample_ids)) != len(sample_ids)
        or not all(isinstance(value, str) and value for value in sample_ids)
        or ordered_ids_sha256(sample_ids) != binding["ordered_ids_sha256"]
    ):
        raise ValueError("alignment ordered sample IDs differ from the frozen binding")
    expected_shape = [int(binding["sample_count"]), int(binding["projection_dimension"])]
    if record.get("raw_representation_shape") != expected_shape:
        raise ValueError("alignment raw representation shape mismatch")
    if record.get("raw_representation_dtype") != "float32":
        raise ValueError("alignment raw representation dtype must be float32")
    def require_finite_metric(value: object, *, name: str) -> None:
        if value is None or isinstance(value, str):
            return
        if isinstance(value, bool):
            raise ValueError(f"alignment {name} metric contains an invalid boolean")
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise ValueError(f"alignment {name} metric contains a non-finite value")
            return
        if isinstance(value, Mapping):
            for key, nested in value.items():
                require_finite_metric(nested, name=f"{name}.{key}")
            return
        if isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                require_finite_metric(nested, name=f"{name}[{index}]")
            return
        raise ValueError(f"alignment {name} metric contains an unsupported value")

    for field in ("cosine_gap", "retrieval", "linear_cka"):
        metric = record.get(field)
        if not isinstance(metric, Mapping) or not isinstance(metric.get("status"), str):
            raise ValueError(f"alignment {field} metric status is invalid")
        require_finite_metric(metric, name=field)
    raw = record.get("raw_representations")
    if not isinstance(raw, Mapping):
        raise ValueError("alignment raw representation binding is missing")
    _require_sha256(raw.get("sha256"), "alignment raw representation sha256")
    if not isinstance(raw.get("bytes"), int) or int(raw["bytes"]) <= 0:
        raise ValueError("alignment raw representation byte count is invalid")
    if raw.get("path") != _alignment_raw_relative_path(str(binding["logical_id"])):
        raise ValueError("alignment raw representation path mismatch")


def _load_indexed_alignment_record(
    output_root: Path,
    entry: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    logical_id = str(binding["logical_id"])
    record_path = output_root / str(entry.get("path") or "")
    expected_record_sha = _require_sha256(entry.get("sha256"), "alignment record sha256")
    if not record_path.is_file() or sha256_file(record_path) != expected_record_sha:
        raise ValueError(f"alignment record SHA-256 mismatch: {logical_id}")
    if entry.get("bytes") != record_path.stat().st_size:
        raise ValueError(f"alignment record byte count mismatch: {logical_id}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    validate_alignment_record(record, binding)
    raw = record["raw_representations"]
    raw_path = output_root / str(raw["path"])
    if not raw_path.is_file() or sha256_file(raw_path) != str(raw["sha256"]):
        raise ValueError(f"raw representation SHA-256 mismatch: {logical_id}")
    if raw_path.stat().st_size != int(raw["bytes"]):
        raise ValueError(f"raw representation byte count mismatch: {logical_id}")
    return record


def publish_indexed_alignment_record(
    output_root: Path | str,
    record: Mapping[str, Any],
    binding: Mapping[str, Any],
    raw_representations: bytes,
) -> dict[str, Any]:
    """Publish an immutable clean-alignment record and its exact raw representations."""
    root = Path(output_root)
    logical_id = str(binding.get("logical_id") or "")
    if record.get("logical_id") != logical_id:
        raise ValueError("alignment logical_id binding mismatch")
    if not isinstance(raw_representations, bytes) or not raw_representations:
        raise ValueError("raw representations must be non-empty bytes")
    record_relative = _alignment_record_relative_path(logical_id)
    raw_relative = _alignment_raw_relative_path(logical_id)
    index = _load_alignment_index(root)
    by_id = {str(row["logical_id"]): dict(row) for row in index["entries"]}
    existing = by_id.get(logical_id)
    if existing is not None:
        _load_indexed_alignment_record(root, existing, binding)
        return existing
    record_path = root / record_relative
    raw_path = root / raw_relative
    if record_path.exists() or raw_path.exists():
        raise ValueError(f"unindexed alignment artifact already exists: {logical_id}")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw_path.with_name(f".{raw_path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(raw_representations)
    published_record = dict(record)
    published_record["raw_representations"] = {
        "path": raw_relative,
        "bytes": temporary.stat().st_size,
        "sha256": sha256_file(temporary),
    }
    try:
        validate_alignment_record(published_record, binding)
        validate_alignment_raw_identity(load_torch_alignment_raw_identity(temporary), binding)
        os.replace(temporary, raw_path)
    finally:
        temporary.unlink(missing_ok=True)
    record_digest = atomic_publish_json(record_path, published_record)
    entry = {
        "logical_id": logical_id,
        "context_id": str(binding["context_id"]),
        "dataset": str(binding["dataset"]),
        "path": record_relative,
        "bytes": record_path.stat().st_size,
        "sha256": record_digest,
    }
    entries = list(index["entries"]) + [entry]
    updated = {
        "schema": {"name": "d2_heldout_alignment_index", "version": 1},
        "entry_count": len(entries),
        "entries": entries,
    }
    atomic_replace_json(root / "alignment_index.json", updated)
    if _load_alignment_index(root) != updated:
        raise IOError("alignment index changed after publication")
    _load_indexed_alignment_record(root, entry, binding)
    return entry


def reconcile_alignment_index(
    output_root: Path | str,
    bindings_by_logical_id: Mapping[str, Mapping[str, Any]],
    expected_logical_ids: Sequence[str],
    *,
    require_complete: bool = True,
) -> list[dict[str, Any]]:
    """Reopen alignment records and raw tensors, rejecting omissions and orphans."""
    root = Path(output_root)
    index = _load_alignment_index(root)
    entries = [dict(row) for row in index["entries"]]
    expected = list(expected_logical_ids)
    if len(set(expected)) != len(expected):
        raise ValueError("expected alignment logical-ID roster contains duplicates")
    actual = {str(row.get("logical_id")) for row in entries}
    expected_set = set(expected)
    if not actual.issubset(expected_set) or (require_complete and actual != expected_set):
        raise ValueError(
            f"alignment index logical-ID set mismatch: expected {len(expected_set)}, observed {len(actual)}"
        )
    record_paths: set[str] = set()
    raw_paths: set[str] = set()
    for entry in entries:
        logical_id = str(entry.get("logical_id"))
        binding = bindings_by_logical_id.get(logical_id)
        if binding is None:
            raise ValueError(f"alignment index has no scientific binding: {logical_id}")
        if entry.get("path") != _alignment_record_relative_path(logical_id):
            raise ValueError(f"alignment index path mismatch: {logical_id}")
        if any(entry.get(key) != binding[key] for key in ("context_id", "dataset")):
            raise ValueError(f"alignment index scientific identity mismatch: {logical_id}")
        record = _load_indexed_alignment_record(root, entry, binding)
        record_paths.add(str(entry["path"]))
        raw_paths.add(str(record["raw_representations"]["path"]))
    alignment_root = root / "alignment_clean"
    actual_records = {
        path.relative_to(root).as_posix() for path in alignment_root.glob("*.json")
    } if alignment_root.is_dir() else set()
    raw_root = alignment_root / "raw"
    actual_raw = {
        path.relative_to(root).as_posix() for path in raw_root.glob("*.pt")
    } if raw_root.is_dir() else set()
    if actual_records != record_paths or actual_raw != raw_paths:
        raise ValueError("alignment namespace contains missing or orphaned files")
    return entries


def validate_alignment_raw_identity(
    identity: Mapping[str, Any], binding: Mapping[str, Any],
) -> None:
    """Validate scientific identities extracted from one persisted raw tensor payload."""
    expected_ids = binding.get("authoritative_sample_ids")
    observed_ids = identity.get("sample_ids")
    if not isinstance(observed_ids, list) or not all(
        isinstance(value, str) and value for value in observed_ids
    ):
        raise ValueError("raw alignment sample_ids are missing or invalid")
    if expected_ids is not None and observed_ids != list(expected_ids):
        raise ValueError("raw alignment ordered sample IDs differ from the authoritative binding")
    if (
        len(observed_ids) != int(binding["sample_count"])
        or ordered_ids_sha256(observed_ids) != binding["ordered_ids_sha256"]
    ):
        raise ValueError("raw alignment ordered sample IDs differ from the frozen identity")
    if identity.get("checkpoint_sha256") != binding.get("checkpoint_sha256"):
        raise ValueError("raw alignment checkpoint_sha256 binding mismatch")
    expected_projection = [int(binding["sample_count"]), int(binding["projection_dimension"])]
    if identity.get("image_shape") != expected_projection or identity.get("text_shape") != expected_projection:
        raise ValueError("raw alignment representation shape mismatch")
    if identity.get("availability_shape") != [int(binding["sample_count"]), 2]:
        raise ValueError("raw alignment availability shape mismatch")
    if identity.get("availability_dtype") != "bool":
        raise ValueError("raw alignment availability_dtype must be bool")
    for field in ("image_dtype", "text_dtype"):
        if identity.get(field) != "float32":
            raise ValueError(f"raw alignment {field} must be float32")
    if identity.get("all_finite") is not True:
        raise ValueError("raw alignment tensors contain non-finite values")


def load_torch_alignment_raw_identity(path: Path | str) -> dict[str, Any]:
    """Open one persisted torch payload and return its independently checked identity."""
    import torch

    source = Path(path)
    value = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(value, Mapping):
        raise ValueError(f"raw alignment payload is not a mapping: {source}")
    image = value.get("image_representations")
    text = value.get("text_representations")
    availability = value.get("availability_mask")
    if not all(isinstance(tensor, torch.Tensor) for tensor in (image, text, availability)):
        raise ValueError(f"raw alignment tensor payload is incomplete: {source}")
    all_finite = all(bool(torch.isfinite(tensor).all().item()) for tensor in (image, text, availability))
    if not bool(torch.all(availability == 1).item()):
        raise ValueError("CLEAN alignment requires both modalities on every row")
    dtype_name = lambda tensor: str(tensor.dtype).removeprefix("torch.")
    return {
        "sample_ids": list(value.get("sample_ids") or []),
        "checkpoint_sha256": value.get("checkpoint_sha256"),
        "image_shape": list(image.shape),
        "text_shape": list(text.shape),
        "availability_shape": list(availability.shape),
        "image_dtype": dtype_name(image),
        "text_dtype": dtype_name(text),
        "availability_dtype": dtype_name(availability),
        "all_finite": all_finite,
    }


def audit_indexed_inventory(
    output_root: Path | str,
    task_bindings_by_logical_id: Mapping[str, Mapping[str, Any]],
    alignment_bindings_by_logical_id: Mapping[str, Mapping[str, Any]],
    expected_task_ids: Sequence[str],
    expected_alignment_ids: Sequence[str],
    *,
    alignment_raw_identity_loader=load_torch_alignment_raw_identity,
) -> dict[str, Any]:
    """Reopen and verify a complete immutable task/alignment inventory."""
    root = Path(output_root)
    expected_tasks = list(expected_task_ids)
    expected_alignments = list(expected_alignment_ids)
    if set(task_bindings_by_logical_id) != set(expected_tasks):
        raise ValueError("task scientific-binding roster differs from the expected logical IDs")
    if set(alignment_bindings_by_logical_id) != set(expected_alignments):
        raise ValueError("alignment scientific-binding roster differs from the expected logical IDs")
    task_entries = reconcile_task_index(
        root, task_bindings_by_logical_id, expected_tasks, require_complete=True,
    )
    alignment_entries = reconcile_alignment_index(
        root, alignment_bindings_by_logical_id, expected_alignments, require_complete=True,
    )
    raw_verified = 0
    for entry in alignment_entries:
        logical_id = str(entry["logical_id"])
        binding = alignment_bindings_by_logical_id[logical_id]
        record = _load_indexed_alignment_record(root, entry, binding)
        raw_path = root / str(record["raw_representations"]["path"])
        identity = alignment_raw_identity_loader(raw_path)
        validate_alignment_raw_identity(identity, binding)
        raw_verified += 1
    return {
        "schema": {"name": "d2_heldout_integrity_audit", "version": 1},
        "status": "PASS",
        "task_cells_expected": len(expected_tasks),
        "task_cells_verified": len(task_entries),
        "alignment_records_expected": len(expected_alignments),
        "alignment_records_verified": len(alignment_entries),
        "raw_alignment_payloads_verified": raw_verified,
        "task_cell_index_sha256": sha256_file(root / "task_cell_index.json"),
        "alignment_index_sha256": sha256_file(root / "alignment_index.json"),
    }


def _transpose(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    return [list(column) for column in zip(*matrix)]


def _matmul(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> list[list[float]]:
    rt = _transpose(right)
    return [[sum(float(a) * float(b) for a, b in zip(row, column)) for column in rt] for row in left]


def _frobenius(matrix: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(float(value) ** 2 for row in matrix for value in row))


def centered_linear_cka(x: Sequence[Sequence[float]], y: Sequence[Sequence[float]]) -> float:
    """Feature-column centered linear CKA using the Frobenius-product denominator."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("CKA requires paired matrices with at least two rows")
    if not x or not x[0] or not y or not y[0]:
        raise ValueError("CKA matrices must be nonempty")
    if len({len(row) for row in x}) != 1 or len({len(row) for row in y}) != 1:
        raise ValueError("CKA matrices must be rectangular")
    def center(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
        means = [sum(float(row[j]) for row in matrix) / len(matrix) for j in range(len(matrix[0]))]
        return [[float(value) - means[j] for j, value in enumerate(row)] for row in matrix]
    xc, yc = center(x), center(y)
    xty = _matmul(_transpose(xc), yc)
    xtx = _matmul(_transpose(xc), xc)
    yty = _matmul(_transpose(yc), yc)
    denominator = _frobenius(xtx) * _frobenius(yty)
    if denominator <= 0 or not math.isfinite(denominator):
        raise ValueError("CKA denominator is non-positive or non-finite")
    value = _frobenius(xty) ** 2 / denominator
    if not math.isfinite(value):
        raise ValueError("CKA is non-finite")
    return value


def _protected_file_map(project_root: Path, sweep_root: Path) -> dict[str, Path]:
    return {
        "accepted_plan_markdown": sweep_root / "next_step_review_2026-11-20/D2_NEXT_STEP_MANAGER_REVIEW.md",
        "accepted_plan_progress": sweep_root / "next_step_review_2026-11-20/progress.json",
        "accepted_sweep_manifest": sweep_root / "artifact_manifest.json",
        "accepted_sweep_manager_report": sweep_root / "MANAGER_REPORT.md",
        "results/final_traceability_report.json": project_root / "results/final_traceability_report.json",
        "thesis/packet070_supervisor_review.pdf": project_root / "thesis/packet070_supervisor_review.pdf",
    }


def _verify_production_sources(project, sweep):
    for path, digest in FROZEN_INPUT_HASHES.items():
        if sha256_file(project / path) != digest:
            raise ValueError(f"frozen model, metric or label source changed: {path}")
    manifest = _load_json_after_hash(sweep / "artifact_manifest.json",
        "362a25f8d54e1b6281a5886d4a56e90fbc8955304b7b4e61d7a69580f8109de5", "accepted sweep")
    for row in manifest["artifacts"]:
        path = sweep / row["path"]
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise ValueError(f"accepted sweep artifact changed: {path}")


def _clean_references(project, memberships):
    helper = _import_verified_module(project / "src/robust_mm/evaluation/alignment.py",
                                     ALIGNMENT_HELPER_SHA256, "d2_preflight_alignment")
    references = {}
    for row in memberships:
        dataset = row["dataset"]
        manifest = _load_json_after_hash(project / row["manifest_path"], row["manifest_sha256"], dataset)
        split_name, digest = SPLIT_FILES[dataset]
        if sha256_file(project / "manifests/splits" / split_name) != digest:
            raise ValueError(f"accepted dataset split file changed: {dataset}")
        ids = [item["sample_id"] for item in manifest["rows"]]
        if ordered_ids_sha256(ids) != row["ordered_id_digest"]:
            raise ValueError(f"clean membership mismatch: {dataset}")
        shuffle = helper.build_shuffle_reference(ids, dataset_id=dataset, split_manifest_sha256=digest)
        cka = helper.build_cka_membership(ids, dataset_id=dataset, split_manifest_sha256=digest)
        references[dataset] = {
            "split_manifest_sha256": digest,
            "shuffle_identity_sha256": shuffle.shuffle_identity_sha256,
            "ordered_membership_sha256": shuffle.ordered_membership_sha256,
            "cka_identity_sha256": cka.membership_identity_sha256,
            "cka_selected_sha256": cka.selected_membership_sha256,
            "cka_count": len(cka.selected_sample_ids),
        }
    return references


def _cache_metadata(project, authorities):
    from robust_mm.encoders.cache import EmbeddingCache, EmbeddingCacheKey, _registered_records
    driver = _import_verified_module(project / "results/stress_tests/packet049_validation_driver.py",
                                     PACKET049_DRIVER_SHA256, "d2_packet049_cache")
    ids = {}
    for row in authorities["test_contract"]["test_memberships"]:
        manifest = _load_json_after_hash(project / row["manifest_path"], row["manifest_sha256"], row["dataset"])
        ids[row["dataset"]] = tuple(driver.frozen_sample_ids(manifest))
    records = {}
    for entry in driver.build_cache_index(authorities["cache_adoption"], split="test").values():
        folder = project / "cache/embeddings" / entry.dataset / entry.cache_key
        path = folder / "manifest.json"
        manifest = json.loads(path.read_bytes())
        key = EmbeddingCacheKey(**manifest["identity"])
        if (key.digest != entry.cache_key or manifest["cache_key"] != entry.cache_key or
                key.split != "test" or key.dataset != entry.dataset or key.dtype != entry.dtype or
                not key.representation_kind.startswith(entry.modality + "_") or
                (entry.corruption_fingerprint and key.corruption_fingerprint != entry.corruption_fingerprint) or
                manifest["representation_dimension"] != entry.dimension or
                tuple(manifest["ordered_sample_ids"]) != ids[entry.dataset]):
            raise ValueError(f"cache metadata differs: {path}")
        layout = manifest["storage"]
        if layout["shards_directory"] != "shards" or type(layout["shard_size"]) is not int or layout["shard_size"] < 1:
            raise ValueError(f"invalid cache storage layout: {path}")
        cache = EmbeddingCache(key, folder, path, folder / "shards", ids[entry.dataset], layout["shard_size"])
        shards = _registered_records(cache, manifest, verify_files=False)
        expected_paths = {s.file_name for s in shards}
        if (len(shards) != cache.shard_count or
                {p.name for p in cache.shards_dir.glob("*.pt")} != expected_paths):
            raise ValueError(f"missing or orphaned cache shards: {folder}")
        for shard in shards:
            if ((cache.shards_dir / shard.file_name).stat().st_size != shard.size_bytes or
                    shard.embedding_shape != (shard.sample_count, entry.dimension) or shard.dtype != entry.dtype):
                raise ValueError(f"cache shard metadata differs: {shard.file_name}")
        records[entry.cache_key] = sha256_file(path)
    return records


def _runtime_identity(project):
    runtime_path = project / "results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification/d2_qualification_runtime.py"
    runtime = _import_verified_module(runtime_path, "da1bdb282675b68e99f25fb49f5a5dc479369f0a70de2feeaaac6af68e5a88e3", "d2_frozen_runtime")
    probe = runtime.runtime_probe(project, require_cuda=True)
    return {k: value for k, value in probe.items() if k != "host_memory_bytes"}


def production_preflight(
    project_root: Path | str,
    output_root: Path | str,
    *,
    authority_root: Path | str | None = None,
) -> dict[str, Any]:
    with SingleWriterLock(Path(output_root) / "d2_heldout.writer.lock", owner="d2-heldout-preflight-v1"):
        return _production_preflight_locked(project_root, output_root, authority_root)


def _production_preflight_locked(project_root, output_root, authority_root):
    """Freeze and reopen the complete metadata contract before held-out payload access."""
    project = Path(project_root).resolve()
    output = Path(output_root).resolve()
    authority = Path(authority_root).resolve() if authority_root is not None else output / "authority"
    scope_path = output / "SCOPE.json"
    if not scope_path.is_file():
        raise FileNotFoundError(f"D2 held-out scope is missing: {scope_path}")
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if scope.get("heldout_evaluation_authorized") is not True or scope.get("training_authorized") is not False:
        raise ValueError("D2 held-out scope does not authorize this preflight")

    sweep = project / (
        "results/supervisor_revisions/2026-11-18/priority4/"
        "d2_alignment_qualification/five_seed_alignment_sweep_v1"
    )
    expected_protected = dict(scope.get("protected_hashes") or {})
    protected_paths = _protected_file_map(project, sweep)
    if set(expected_protected) != set(protected_paths):
        raise ValueError("scope protected-hash roster differs from the production preflight roster")
    protected_records: list[dict[str, Any]] = []
    for name, path in protected_paths.items():
        observed = sha256_file(path)
        expected = _require_sha256(expected_protected[name], f"protected hash {name}")
        if observed != expected:
            raise ValueError(f"protected file SHA-256 mismatch: {name}: expected {expected}, observed {observed}")
        protected_records.append({
            "name": name,
            "path": path.relative_to(project).as_posix(),
            "sha256": observed,
            "bytes": path.stat().st_size,
        })

    _verify_production_sources(project, sweep)
    authorities = verify_packet049_authorities(authority)
    fashion_label_authority = verify_fashion_label_authority(project)
    checkpoint_bindings, threshold_bindings = build_checkpoint_and_threshold_bindings(
        project, sweep, verify_checkpoint_files=True,
    )
    condition_bindings = build_condition_cache_bindings(project, authorities)
    context_inventory_path = sweep / "context_inventory.json"
    context_inventory = json.loads(context_inventory_path.read_text(encoding="utf-8"))
    model_configurations = [dict(row) for row in context_inventory.get("contexts") or []]
    helper_path = project / "src/robust_mm/evaluation/alignment.py"
    if sha256_file(helper_path) != ALIGNMENT_HELPER_SHA256:
        raise ValueError("accepted alignment helper SHA-256 mismatch")
    packet049_path = project / "results/stress_tests/packet049_validation_driver.py"
    if sha256_file(packet049_path) != PACKET049_DRIVER_SHA256:
        raise ValueError("accepted Packet 049 evaluation driver SHA-256 mismatch")
    contexts = list(expected_context_ids())
    evaluator_path = Path(__file__).resolve()
    evaluator_source = {
        "path": evaluator_path.relative_to(project).as_posix(),
        "sha256": sha256_file(evaluator_path),
        "packet049_driver_sha256": PACKET049_DRIVER_SHA256,
        "alignment_helper_sha256": ALIGNMENT_HELPER_SHA256,
    }
    evaluator_source["source_identity_sha256"] = canonical_sha256(evaluator_source)
    contract = {
        "schema": {"name": "d2_heldout_access_contract", "version": 1},
        "status": "PASS",
        "scope_sha256": sha256_file(scope_path),
        "contexts": contexts,
        "conditions": list(CONDITIONS),
        "task_cell_ids": [f"{context}::{condition}" for context in contexts for condition in CONDITIONS],
        "alignment_record_ids": [f"{context}::clean-alignment" for context in contexts],
        "checkpoint_bindings": checkpoint_bindings,
        "mmimdb_threshold_bindings": threshold_bindings,
        "model_configurations": model_configurations,
        "membership_bindings": [dict(row) for row in authorities["test_contract"]["test_memberships"]],
        "clean_references": _clean_references(project, authorities["test_contract"]["test_memberships"]),
        "model_metric_label_sources": FROZEN_INPUT_HASHES,
        "cache_manifest_hashes": _cache_metadata(project, authorities),
        "runtime": _runtime_identity(project),
        "condition_cache_bindings": condition_bindings,
        "label_bindings": LABEL_IDENTITIES,
        "fashion_label_authority": fashion_label_authority,
        "alignment_helper": {
            "path": "src/robust_mm/evaluation/alignment.py",
            "sha256": ALIGNMENT_HELPER_SHA256,
            "shuffle_protocol": "alignment-shuffle-v1",
            "cka_protocol": "cka-v1",
            "cka_max_samples": 2000,
        },
        "packet049_driver": {
            "path": "results/stress_tests/packet049_validation_driver.py",
            "sha256": PACKET049_DRIVER_SHA256,
        },
        "evaluation_source": evaluator_source,
        "authority_files": [
            {"path": "authority/packet049_test_phase_contract.json", "sha256": authorities["test_contract_sha256"]},
            {"path": "authority/packet049_cache_adoption_summary.json", "sha256": authorities["cache_adoption_sha256"]},
            {"path": context_inventory_path.relative_to(project).as_posix(), "sha256": sha256_file(context_inventory_path)},
        ],
        "protected_files": protected_records,
        "protected_hashes_verified": True,
        "heldout_access_authorized": True,
        "training_authorized": False,
        "stress_alignment_authorized": False,
        "test_driven_lambda_selection_forbidden": True,
    }
    validate_access_contract(contract)
    contract_path = output / "heldout_access_contract.json"
    contract_sha = atomic_publish_json(contract_path, contract)
    audit = {
        "schema": {"name": "d2_heldout_pre_access_audit", "version": 1},
        "status": "PASS",
        "contract_path": "heldout_access_contract.json",
        "contract_file_sha256": contract_sha,
        "contexts_verified": len(checkpoint_bindings),
        "conditions_verified": len(CONDITIONS),
        "task_cells_expected": EXPECTED_TASK_CELLS,
        "alignment_records_expected": EXPECTED_ALIGNMENT_RECORDS,
        "mmimdb_thresholds_verified": len(threshold_bindings),
        "condition_cache_bindings_verified": len(condition_bindings),
        "protected_files_verified": len(protected_records),
        "exclusive_preflight_ownership": True,
        "heldout_payloads_opened": False,
    }
    audit_path = output / "pre_access_audit.json"
    audit_sha = atomic_publish_json(audit_path, audit)
    require_access_freeze(contract_path, audit_path)
    progress = {
        "schema": {"name": "d2_heldout_progress", "version": 1},
        "state": "PRE_ACCESS_FROZEN",
        "task_cells_complete": 0,
        "task_cells_expected": EXPECTED_TASK_CELLS,
        "alignment_records_complete": 0,
        "alignment_records_expected": EXPECTED_ALIGNMENT_RECORDS,
        "contract_sha256": contract_sha,
        "pre_access_audit_sha256": audit_sha,
    }
    if not (output / "progress.json").exists():
        atomic_publish_json(output / "progress.json", progress)
    return {"status": "PASS", "contract_sha256": contract_sha, "pre_access_audit_sha256": audit_sha}


def _import_verified_module(path: Path, expected_sha256: str, module_name: str):
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"verified module SHA-256 mismatch: {path}")
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot import verified module: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    return module


def _context_from_contract(packet049: Any, contract: Mapping[str, Any], context_id: str):
    checkpoint = next(
        row for row in contract["checkpoint_bindings"] if row["context_id"] == context_id
    )
    threshold_by_context = {
        row["context_id"]: float(row["threshold"])
        for row in contract["mmimdb_threshold_bindings"]
    }
    return packet049.ModelContext(
        dataset=str(checkpoint["dataset"]),
        regime="d2_alignment_recipe_b",
        model="early_fusion",
        seed=int(checkpoint["seed"]),
        run_id=context_id,
        run_dir=str(Path(str(checkpoint["path"])).parent.parent),
        selected_checkpoint=str(checkpoint["path"]),
        selected_checkpoint_sha256=str(checkpoint["sha256"]),
        threshold=threshold_by_context.get(context_id),
        source_late_run_id=None,
        temperature_artifacts=(),
        derived=False,
        source_packet="D2-five-seed-alignment-sweep-v1",
        raw={"context_id": context_id},
    )


def _target_rows(targets: Any) -> list[Any]:
    values = targets.detach().cpu().tolist()
    return values if isinstance(values, list) else list(values)


def _task_binding(
    contract: Mapping[str, Any], context_id: str, condition: str,
    sample_ids: Sequence[str], targets: Any, manifest_sha256: str,
    image_cache_key: str, text_cache_key: str,
) -> dict[str, Any]:
    checkpoint = next(row for row in contract["checkpoint_bindings"] if row["context_id"] == context_id)
    label = next(row for row in contract["label_bindings"] if row["dataset"] == checkpoint["dataset"])
    thresholds = {row["context_id"]: row["threshold"] for row in contract["mmimdb_threshold_bindings"]}
    target_rows = _target_rows(targets)
    threshold = thresholds.get(context_id)
    cache_identity = canonical_sha256({
        "condition_manifest_sha256": manifest_sha256,
        "image_cache_key": image_cache_key,
        "text_cache_key": text_cache_key,
    })
    return {
        "logical_id": f"{context_id}::{condition}",
        "context_id": context_id,
        "dataset": checkpoint["dataset"],
        "condition": condition,
        "checkpoint_sha256": checkpoint["sha256"],
        "threshold": threshold,
        "decision_rule": "threshold" if checkpoint["dataset"] == "mmimdb" else "argmax",
        "ordered_ids_sha256": ordered_ids_sha256(sample_ids),
        "label_order_sha256": label["label_order_sha256"],
        "cache_identity_sha256": cache_identity,
        "sample_count": len(sample_ids),
        "class_count": label["class_count"],
        "target_kind": label["target_kind"],
        "targets_dtype": label["targets_dtype"],
        "ordered_targets_sha256": ordered_targets_sha256(target_rows),
        "authoritative_sample_ids": list(sample_ids),
        "authoritative_targets": target_rows,
    }


def _alignment_binding(
    contract: Mapping[str, Any], context_id: str, sample_ids: Sequence[str],
    manifest_sha256: str,
) -> dict[str, Any]:
    checkpoint = next(row for row in contract["checkpoint_bindings"] if row["context_id"] == context_id)
    return {
        "logical_id": f"{context_id}::clean-alignment",
        "context_id": context_id,
        "dataset": checkpoint["dataset"],
        "checkpoint_sha256": checkpoint["sha256"],
        "ordered_ids_sha256": ordered_ids_sha256(sample_ids),
        "condition_manifest_sha256": manifest_sha256,
        "sample_count": len(sample_ids),
        "projection_dimension": 256,
    }


def _metric_dict(value: Any) -> dict[str, Any]:
    result = dataclasses.asdict(value)
    def normalise(item: Any) -> Any:
        if hasattr(item, "value"):
            return item.value
        if isinstance(item, dict):
            return {str(key): normalise(nested) for key, nested in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalise(nested) for nested in item]
        return item
    return normalise(result)


def _infer_early_fusion(
    model: Any, tensors: Any, *, device: Any, capture_representations: bool,
    batch_size: int = 256,
) -> tuple[Any, Any | None, Any | None]:
    import torch
    model = model.to(device).eval()
    logits: list[Any] = []
    image: list[Any] = []
    text: list[Any] = []
    with torch.inference_mode():
        for start in range(0, tensors.image.shape[0], batch_size):
            stop = min(start + batch_size, tensors.image.shape[0])
            output = model(
                tensors.image[start:stop].to(device=device, non_blocking=True),
                tensors.text[start:stop].to(device=device, non_blocking=True),
                availability_mask=tensors.availability[start:stop].to(device=device, non_blocking=True),
            )
            logits.append(output.logits.detach().cpu().to(dtype=torch.float32))
            if capture_representations:
                image.append(output.z_image.detach().cpu().to(dtype=torch.float32))
                text.append(output.z_text.detach().cpu().to(dtype=torch.float32))
    joined_logits = torch.cat(logits, dim=0)
    if not torch.isfinite(joined_logits).all().item():
        raise ValueError("model emitted non-finite held-out logits")
    if not capture_representations:
        return joined_logits, None, None
    joined_image, joined_text = torch.cat(image, dim=0), torch.cat(text, dim=0)
    if not torch.isfinite(joined_image).all().item() or not torch.isfinite(joined_text).all().item():
        raise ValueError("model emitted non-finite projected representations")
    return joined_logits, joined_image, joined_text


def _alignment_metrics(
    project_root: Path, contract: Mapping[str, Any], binding: Mapping[str, Any],
    sample_ids: Sequence[str], availability: Any, image: Any, text: Any, device: Any,
) -> dict[str, Any]:
    helper_binding = contract["alignment_helper"]
    helper = _import_verified_module(
        project_root / helper_binding["path"], helper_binding["sha256"],
        "d2_verified_alignment_helper",
    )
    image_device = image.to(device)
    text_device = text.to(device)
    availability_device = availability.to(device)
    split_sha = contract["clean_references"][binding["dataset"]]["split_manifest_sha256"]
    cosine = helper.compute_cosine_gap(
        image_device, text_device, image_sample_ids=sample_ids, text_sample_ids=sample_ids,
        availability_mask=availability_device, dataset_id=str(binding["dataset"]),
        split_manifest_sha256=split_sha, condition_id="clean",
    )
    retrieval = helper.compute_bidirectional_retrieval(
        image_device, text_device, image_sample_ids=sample_ids, text_sample_ids=sample_ids,
        availability_mask=availability_device, condition_id="clean", chunk_size=1024,
    )
    membership = helper.build_cka_membership(
        sample_ids, dataset_id=str(binding["dataset"]), split_manifest_sha256=split_sha,
    )
    cka = helper.compute_linear_cka(
        image_device, text_device, image_sample_ids=sample_ids, text_sample_ids=sample_ids,
        availability_mask=availability_device, membership=membership, condition_id="clean",
    )
    return {"cosine_gap": _metric_dict(cosine), "retrieval": _metric_dict(retrieval),
            "linear_cka": _metric_dict(cka), "cka_membership": _metric_dict(membership)}


def _alignment_record_from_representations(project_root, contract, binding, sample_ids,
                                            availability, image, text, device):
    import torch
    metrics = _alignment_metrics(project_root, contract, binding, sample_ids, availability, image, text, device)
    raw_buffer = io.BytesIO()
    torch.save({
        "sample_ids": list(sample_ids),
        "image_representations": image,
        "text_representations": text,
        "availability_mask": availability.detach().cpu(),
        "checkpoint_sha256": binding["checkpoint_sha256"],
    }, raw_buffer)
    record = {
        "schema": {"name": "d2_heldout_clean_alignment", "version": 1},
        **dict(binding),
        "sample_ids": list(sample_ids),
        "raw_representation_shape": [len(sample_ids), 256],
        "raw_representation_dtype": "float32",
        **metrics,
    }
    return record, raw_buffer.getvalue()


def _load_frozen_contract(output: Path) -> dict[str, Any]:
    return require_access_freeze(output / "heldout_access_contract.json", output / "pre_access_audit.json")


def _production_bindings(project, output, contract, packet049, authorities):
    """Reconstruct expectations from accepted inputs without consulting result indexes."""
    sweep = output.parent / "five_seed_alignment_sweep_v1"
    _verify_production_sources(project, sweep)
    if _runtime_identity(project) != contract["runtime"] or _cache_metadata(project, authorities) != contract["cache_manifest_hashes"]:
        raise ValueError("runtime or cache manifest changed since preflight")
    if _clean_references(project, authorities["test_contract"]["test_memberships"]) != contract["clean_references"]:
        raise ValueError("clean references differ from frozen alignment contract")
    checkpoints, thresholds = build_checkpoint_and_threshold_bindings(project, sweep, verify_checkpoint_files=True)
    if checkpoints != contract["checkpoint_bindings"] or thresholds != contract["mmimdb_threshold_bindings"]:
        raise ValueError("selected checkpoints or thresholds differ from the access freeze")
    conditions = build_condition_cache_bindings(project, authorities)
    if conditions != contract["condition_cache_bindings"]:
        raise ValueError("condition manifests or cache keys differ from the access freeze")
    if verify_fashion_label_authority(project) != contract["fashion_label_authority"]:
        raise ValueError("Fashion label authority changed")
    for row in contract["protected_files"]:
        if sha256_file(project / row["path"]) != row["sha256"]:
            raise ValueError(f"protected identity changed: {row['name']}")
    by_dataset = {}
    for membership in authorities["test_contract"]["test_memberships"]:
        dataset = membership["dataset"]
        manifest = _load_json_after_hash(project / membership["manifest_path"], membership["manifest_sha256"], dataset)
        ids = list(packet049.frozen_sample_ids(manifest))
        targets = packet049.evaluation_targets(project, dataset, ids, split="test")
        by_dataset[dataset] = ids, targets
    tasks, alignments = {}, {}
    for checkpoint in checkpoints:
        context, dataset = checkpoint["context_id"], checkpoint["dataset"]
        ids, targets = by_dataset[dataset]
        clean = next(row for row in conditions if row["dataset"] == dataset and row["condition"] == "clean")
        base = _task_binding(contract, context, "clean", ids, targets, clean["condition_manifest_sha256"],
                             clean["image_cache_key"], clean["text_cache_key"])
        alignment = _alignment_binding(contract, context, ids, clean["condition_manifest_sha256"])
        alignment["authoritative_sample_ids"] = ids
        alignments[alignment["logical_id"]] = alignment
        for row in conditions:
            if row["dataset"] != dataset:
                continue
            logical_id = f"{context}::{row['condition']}"
            cache = {key: row[key] for key in ("condition_manifest_sha256", "image_cache_key", "text_cache_key")}
            tasks[logical_id] = dict(base, logical_id=logical_id, condition=row["condition"],
                                     cache_identity_sha256=canonical_sha256(cache))
    return tasks, alignments


def _packet_driver(project, contract):
    source = contract["evaluation_source"]
    if (sha256_file(project / source["path"]) != source["sha256"]
            or sha256_file(Path(__file__)) != source["sha256"]
            or canonical_sha256({k: v for k, v in source.items() if k != "source_identity_sha256"})
            != source["source_identity_sha256"]):
        raise ValueError("running evaluator differs from frozen source identity")
    return _import_verified_module(project / "results/stress_tests/packet049_validation_driver.py",
                                   PACKET049_DRIVER_SHA256, "d2_verified_packet049")


def _five_seed_tables(rows):
    keys = ("dataset", "alignment_lambda", "seed")
    indexed = {tuple(row[key] for key in keys): row for row in rows}
    expected = {(dataset, weight, seed) for dataset in DATASETS for weight, _ in LAMBDAS for seed in SEEDS}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError("five-seed summary requires one row per frozen context")
    metrics = sorted(set(rows[0]) - set(keys))
    summaries, pairs = [], []
    for dataset in DATASETS:
        for weight, _ in LAMBDAS:
            for metric in metrics:
                values = [indexed[dataset, weight, seed][metric] for seed in SEEDS]
                defined = all(value is not None for value in values)
                common = {"dataset": dataset, "alignment_lambda": weight, "endpoint": metric}
                summaries.append({**common, **{f"seed_{s}": v for s, v in zip(SEEDS, values)},
                                  "mean": statistics.mean(values) if defined else None,
                                  "sample_sd": statistics.stdev(values) if defined else None})
                if weight:
                    for seed, value in zip(SEEDS, values):
                        zero = indexed[dataset, 0, seed][metric]
                        pairs.append({**common, "seed": seed, "lambda_value": value, "zero_value": zero,
                                      "difference": value - zero if None not in (value, zero) else None})
    return summaries, pairs


def _publish_table(output, name, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = output / name
    data = stream.getvalue().encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if path.exists() and sha256_file(path) != digest:
        raise ValueError(f"conflicting summary: {name}")
    if not path.exists():
        temporary = path.with_suffix(".csv.tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
    if sha256_file(path) != digest:
        raise IOError(f"summary publication failed: {name}")
    return digest


def _audit_device():
    import torch
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("alignment metric replay requires the original T4 device class")
    return torch.device("cuda")


def _verify_metrics_and_summaries(project, output, contract, driver, tasks, alignments, report):
    import torch
    from robust_mm.evaluation.robustness import ConditionMetric, summarize_robustness

    device = _audit_device()
    seed_rows = []
    for ck in contract["checkpoint_bindings"]:
        context, dataset, seed = ck["context_id"], ck["dataset"], ck["seed"]
        row = {"dataset": dataset, "seed": seed, "alignment_lambda": ck["alignment_lambda"]}
        conditions = []
        for condition in CONDITIONS:
            logical = f"{context}::{condition}"
            binding = tasks[logical]
            payload = json.loads((output / _task_payload_relative_path(logical)).read_bytes())
            metric = driver.evaluate_logits(dataset, torch.tensor(payload["logits"], dtype=torch.float32),
                torch.tensor(binding["authoritative_targets"], dtype=getattr(torch, binding["targets_dtype"])),
                binding["authoritative_sample_ids"], binding["threshold"], split="test")
            if (dict(metric.metrics) != payload["metrics"] or metric.primary_metric_name != payload["primary_metric"]
                    or metric.label_space_identity != binding["label_order_sha256"]):
                raise ValueError(f"task metric replay mismatch: {logical}")
            score = metric.metrics[metric.primary_metric_name]
            row[f"{condition}_macro_f1"] = score
            conditions.append(ConditionMetric(dataset, "early_fusion", "d2_alignment_recipe_b",
                                               seed, condition, score, metric.primary_metric_name))
        robust = summarize_robustness(conditions)
        row.update(mean_retention=robust.mean_retention, worst_retention=robust.worst_retention)
        row.update({f"{r.condition_id}_retention": r.retention for r in robust.condition_retentions})
        row.update({f"{r.family}_degradation_auc": r.degradation_auc for r in robust.family_degradation_aucs})
        logical = f"{context}::clean-alignment"
        saved = json.loads((output / _alignment_record_relative_path(logical)).read_bytes())
        raw = torch.load(output / _alignment_raw_relative_path(logical), map_location="cpu", weights_only=True)
        metrics = _alignment_metrics(project, contract, alignments[logical], raw["sample_ids"],
                                     raw["availability_mask"], raw["image_representations"],
                                     raw["text_representations"], device)
        if any(saved[key] != value for key, value in metrics.items()):
            raise ValueError(f"clean metric replay mismatch: {logical}")
        cosine, cka, retrieval = metrics["cosine_gap"], metrics["linear_cka"], metrics["retrieval"]
        refs = contract["clean_references"][dataset]
        if (cosine["shuffle_identity_sha256"] != refs["shuffle_identity_sha256"]
                or cka["membership_identity_sha256"] != refs["cka_identity_sha256"]
                or retrieval["candidate_count"] != len(raw["sample_ids"])):
            raise ValueError(f"clean alignment reference mismatch: {logical}")
        for key in ("paired_cosine_mean", "shuffled_cosine_mean", "cosine_gap"):
            row[key] = cosine[key]
        row["linear_cka"] = cka["value"]
        for direction in ("image_to_text", "text_to_image"):
            row.update({f"{direction}_{key}": val for key, val in retrieval[direction].items()})
        seed_rows.append(row)
    summaries, pairs = _five_seed_tables(seed_rows)
    report["tables"] = {name: _publish_table(output, name, rows) for name, rows in (
        ("seed_level_results.csv", seed_rows), ("five_seed_summary.csv", summaries),
        ("lambda_vs_zero_pairs.csv", pairs))}
    report.update(contexts_verified=len(seed_rows), task_metric_replays=len(tasks),
                  alignment_metric_replays=len(alignments))


def audit_production(project: Path, output: Path):
    project, output = project.resolve(), output.resolve()
    with SingleWriterLock(output / "d2_heldout.writer.lock", owner="d2-heldout-audit-v1"):
        contract = _load_frozen_contract(output)
        validate_access_contract(contract)
        driver = _packet_driver(project, contract)
        authorities = verify_packet049_authorities(output / "authority")
        tasks, alignments = _production_bindings(project, output, contract, driver, authorities)
        report = audit_indexed_inventory(output, tasks, alignments, contract["task_cell_ids"],
                                         contract["alignment_record_ids"])
        if (report["task_cells_verified"], report["alignment_records_verified"],
                report["raw_alignment_payloads_verified"]) != (1575, 75, 75):
            raise ValueError("canonical D2 audit requires 1575 task and 75 CLEAN records")
        report["access_contract_sha256"] = sha256_file(output / "heldout_access_contract.json")
        _verify_metrics_and_summaries(project, output, contract, driver, tasks, alignments, report)
        artifacts = dict(report["tables"])
        artifacts["integrity_audit.json"] = atomic_publish_json(output / "integrity_audit.json", report)
        artifacts["pairing_audit.json"] = atomic_publish_json(output / "pairing_audit.json", {
            "status": "PASS", "seeds": list(SEEDS), "contexts": len(tasks) // len(CONDITIONS),
            "contrast_contexts": len(DATASETS) * len(SEEDS) * (len(LAMBDAS) - 1),
            "difference": "same dataset and seed, positive lambda minus zero",
            "paired_table_sha256": report["tables"]["lambda_vs_zero_pairs.csv"],
        })
        artifacts["heldout_cell_index.json"] = atomic_publish_json(output / "heldout_cell_index.json", {
            "task_cells": {"path": "task_cell_index.json", "count": len(tasks), "sha256": report["task_cell_index_sha256"]},
            "clean_alignment": {"path": "alignment_index.json", "count": len(alignments), "sha256": report["alignment_index_sha256"]},
        })
        for name in ("heldout_access_contract.json", "pre_access_audit.json", "task_cell_index.json", "alignment_index.json"):
            artifacts[name] = sha256_file(output / name)
        atomic_publish_json(output / "artifact_manifest.json", {"status": "PASS", "artifacts": artifacts,
            "indexed_raw_evidence": ["task_cell_index.json", "alignment_index.json"]})
        atomic_replace_json(output / "progress.json", {"state": "MATRIX_AUDITED", "task_cells_complete": len(tasks),
            "alignment_records_complete": len(alignments), "integrity_audit_sha256": artifacts["integrity_audit.json"]})
        return report


def run_production(
    project_root: Path | str, output_root: Path | str, *,
    max_new_task_cells: int | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen 75 x 21 matrix with one resumable GPU writer."""
    import gc
    import torch

    project, output = Path(project_root).resolve(), Path(output_root).resolve()
    contract = _load_frozen_contract(output)
    if max_new_task_cells is not None and max_new_task_cells < 1:
        raise ValueError("max_new_task_cells must be positive")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("D2 held-out production requires the verified Tesla T4 runtime")
    packet049 = _packet_driver(project, contract)
    authorities = verify_packet049_authorities(output / "authority")
    cache_index = packet049.build_cache_index(authorities["cache_adoption"], split="test")
    bundle = packet049.PreflightBundle(
        contexts=(), cache_index=cache_index, artifact_hashes={}, runtime={}, split="test",
        test_contract_sha256=PACKET049_TEST_CONTRACT_SHA256,
    )
    created = 0
    device = torch.device("cuda")
    started = time.monotonic()
    with SingleWriterLock(output / "d2_heldout.writer.lock", owner="d2-heldout-production-v1"):
        task_bindings, alignment_bindings = _production_bindings(project, output, contract, packet049, authorities)
        task_entries = reconcile_task_index(output, task_bindings, contract["task_cell_ids"], require_complete=False)
        alignment_entries = reconcile_alignment_index(output, alignment_bindings, contract["alignment_record_ids"],
                                                     require_complete=False)
        for entry in alignment_entries:
            logical_id = entry["logical_id"]
            raw = output / _alignment_raw_relative_path(logical_id)
            validate_alignment_raw_identity(load_torch_alignment_raw_identity(raw), alignment_bindings[logical_id])
        completed_task_ids = {row["logical_id"] for row in task_entries}
        completed_alignment_ids = {row["logical_id"] for row in alignment_entries}
        # The frozen condition inputs are shared by all 25 checkpoints of each dataset.
        current_dataset = None
        condition_inputs = {}
        for context_id in contract["contexts"]:
            model = _context_from_contract(packet049, contract, context_id)
            dataset = model.dataset
            if dataset != current_dataset:
                condition_inputs.clear()
                current_dataset = dataset
            evaluation_model = packet049.build_evaluation_model(project, model)
            try:
                for condition in contract["conditions"]:
                    logical_id = f"{context_id}::{condition}"
                    alignment_id = f"{context_id}::clean-alignment"
                    need_task = logical_id not in completed_task_ids
                    need_alignment = condition == "clean" and alignment_id not in completed_alignment_ids
                    if not need_task and not need_alignment:
                        continue
                    if condition not in condition_inputs:
                        _, *inputs = packet049._condition_inputs(project, bundle, dataset, condition)
                        condition_inputs[condition] = inputs
                    manifest_sha, sample_ids, targets, tensors, image_entry, text_entry = condition_inputs[condition]
                    binding = _task_binding(
                        contract, context_id, condition, sample_ids, targets, manifest_sha,
                        image_entry.cache_key, text_entry.cache_key,
                    )
                    if binding != task_bindings[logical_id]:
                        raise ValueError(f"live condition inputs differ from frozen binding: {logical_id}")
                    logits, image, text = _infer_early_fusion(
                        evaluation_model, tensors, device=device,
                        capture_representations=need_alignment,
                    )
                    if need_task:
                        metric = packet049.evaluate_logits(
                            dataset, logits, targets, sample_ids, model.threshold, split="test",
                        )
                        payload = {
                            "schema": {"name": "d2_heldout_task_cell", "version": 1},
                            **{key: value for key, value in binding.items() if not key.startswith("authoritative_")},
                            "sample_ids": list(sample_ids),
                            "targets": binding["authoritative_targets"],
                            "logits": logits.tolist(),
                            "logits_dtype": "float32",
                            "logits_shape": list(logits.shape),
                            "metrics": {key: float(value) for key, value in metric.metrics.items()},
                            "primary_metric": metric.primary_metric_name,
                        }
                        publish_indexed_task_payload(output, payload, binding)
                        completed_task_ids.add(logical_id)
                        created += 1
                    if need_alignment:
                        alignment_binding = _alignment_binding(
                            contract, context_id, sample_ids, manifest_sha,
                        )
                        record, raw = _alignment_record_from_representations(
                            project, contract, alignment_binding, sample_ids,
                            tensors.availability, image, text, device,
                        )
                        publish_indexed_alignment_record(output, record, alignment_binding, raw)
                        validate_alignment_raw_identity(load_torch_alignment_raw_identity(
                            output / _alignment_raw_relative_path(alignment_id)), alignment_bindings[alignment_id])
                        completed_alignment_ids.add(alignment_id)
                    progress = {
                        "schema": {"name": "d2_heldout_progress", "version": 1},
                        "state": "RUNNING",
                        "task_cells_complete": len(completed_task_ids),
                        "task_cells_expected": EXPECTED_TASK_CELLS,
                        "alignment_records_complete": len(completed_alignment_ids),
                        "alignment_records_expected": EXPECTED_ALIGNMENT_RECORDS,
                        "current": {"context_id": context_id, "condition": condition},
                        "elapsed_seconds": time.monotonic() - started,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    atomic_replace_json(output / "progress.json", progress)
                    del tensors, targets, logits, image, text
                    gc.collect()
                    torch.cuda.empty_cache()
                    if max_new_task_cells is not None and created >= max_new_task_cells:
                        progress["state"] = "PAUSED_BOUNDED"
                        atomic_replace_json(output / "progress.json", progress)
                        return progress
            finally:
                evaluation_model.to("cpu")
                del evaluation_model
                gc.collect()
                torch.cuda.empty_cache()
        progress = {
            "schema": {"name": "d2_heldout_progress", "version": 1},
            "state": "MATRIX_COMPLETE_AUDIT_PENDING",
            "task_cells_complete": len(completed_task_ids),
            "task_cells_expected": EXPECTED_TASK_CELLS,
            "alignment_records_complete": len(completed_alignment_ids),
            "alignment_records_expected": EXPECTED_ALIGNMENT_RECORDS,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_replace_json(output / "progress.json", progress)
        return progress


def _status(output_root: Path) -> dict[str, Any]:
    progress_path = output_root / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    return {
        "progress": progress,
        "contract_exists": (output_root / "heldout_access_contract.json").is_file(),
        "pre_access_audit_exists": (output_root / "pre_access_audit.json").is_file(),
        "writer_lock": (output_root / "d2_heldout.writer.lock").exists(),
        "task_cell_files": len(list((output_root / "task_cells").glob("*.json"))) if (output_root / "task_cells").is_dir() else 0,
        "alignment_files": len(list((output_root / "alignment_clean").glob("*.json"))) if (output_root / "alignment_clean").is_dir() else 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("status", "preflight", "run", "audit"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--authority-root", type=Path)
    parser.add_argument("--max-new-task-cells", type=int)
    args = parser.parse_args(argv)
    if args.action == "status":
        print(json.dumps(_status(args.output_root.resolve()), indent=2, sort_keys=True))
        return 0
    if args.action == "preflight":
        result = production_preflight(
            args.project_root,
            args.output_root,
            authority_root=args.authority_root,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.action == "run":
        result = run_production(
            args.project_root,
            args.output_root,
            max_new_task_cells=args.max_new_task_cells,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(json.dumps(audit_production(args.project_root, args.output_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

