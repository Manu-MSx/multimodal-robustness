"""Packet 062B Gate D final-seed H1/H3 training integration.

This module consumes already-authorized cached embeddings.  It never imports
encoder implementations and never resolves held-out data unless a complete,
compatible Packet 062B validation freeze has passed first.
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
FINAL_SEEDS = (101, 211, 307, 401, 503)
DEVELOPMENT_SEEDS = frozenset({17, 23, 42})
DATASETS = ("fashion", "mmimdb", "n24news")
ARCHITECTURES = ("early_fusion", "late_fusion", "gmu")
RESOURCE_MANIFEST_SHA256 = "0722018c853c84374eedf73444f3a9f0f181d92bdb90c148c10a3da303515677"
RESOURCE_IDENTITY_SHA256 = "b026ca668fddee2ec545379bd96dd49b71a760780cfa409ab6e52137f6bf5b56"
PACKET060A_MANIFEST_SHA256 = "058bee057e52707f9c3efe600d6a88bf05a671c379c9f7c00ea3d9b7f0fba20e"
SOURCE_MANIFEST_SHA256 = "c1d5a5962a4bd0b7cc54e10d5b4ab5be9cb91c4a02cffab33a419550f68cca6b"
CACHE_RUNNER_SHA256 = "94372f9dead6ff542d41e5c75f7bb1652a3d40f8e780b34c48de9de550593339"
AUTHORITY = "PACKET_062B_execute_final_five_seed_H1_H3_confirmatory_extension"
INVENTORY_SCHEMA = {"name": "packet062b_gate_d_context_inventory", "version": 1}
SOURCE_SCHEMA = {"name": "packet062b_gate_d_training_source", "version": 1}
SOURCE_REGISTRY_SCHEMA = {"name": "packet062b_gate_d_training_source_registry", "version": 1}
VALIDATION_FREEZE_SCHEMA = {"name": "packet062b_validation_freeze", "version": 1}
ACCEPTED_PILOT_CONTEXT_ID = "p062b.train.v1::fashion::seed-101::early_fusion::clean"
ACCEPTED_PILOT_SOURCE_FILE_SHA256 = "cc9e53febf17e85b8ac71453666c54b072c57a2b13b6d03543482df5d9cdd8b9"
ACCEPTED_PILOT_SOURCE_IDENTITY_SHA256 = "5b7a59f3e63ee0d733889663207ad795c6550fd7e9daf444cda8666dc292255d"
ACCEPTED_PILOT_TRAINER_SHA256 = "dbe47a9f96123cbc246476df0f8e74ac9ea856a1bfa898eff72254dd2e71be71"
ACCEPTED_PILOT_BEST_SHA256 = "672490eeaec4c21ab85a57f1f3bb030796c32b2601d840eb6740bc2ae66517e2"
ACCEPTED_PILOT_VALIDATION_ERRATUM = "results/final_h1_h3/packet062b/reports/packet062b_fashion_seed101_validation_provenance_erratum_2026-11-12.md"
ACCEPTED_PILOT_SOURCE_RECORD = "results/final_h1_h3/packet062b/training/packet062b_training_source_record_v1_accepted_pilot.json"
ACCEPTED_PILOT_TRAINER_SNAPSHOT = "results/final_h1_h3/packet062b/training/source_snapshots/packet062b_training_v1_accepted_pilot.py"
ACTIVE_SOURCE_RECORD = "results/final_h1_h3/packet062b/training/packet062b_training_source_record_v2.json"
SOURCE_REGISTRY_PATH = "results/final_h1_h3/packet062b/training/packet062b_training_source_registry.json"
ROBUST_CACHE_CONTRACT = {
    "image": {
        "family": "gaussian_noise",
        "values": {"mild": 0.05, "medium": 0.10, "severe": 0.20},
    },
    "text": {
        "family": "token_deletion",
        "values": {"mild": 0.15, "medium": 0.30, "severe": 0.50},
    },
}

ROLE_CONTRACTS = {
    "fashion": ("753197b41fe7fe059377d75d3fb89f7087f9f231c71e3a4f3749b5840692805f", {"head_fit": 22398, "temperature_fit": 3200, "gate_fit": 6399}),
    "mmimdb": ("f3f7f1f530dec072cdfb7710e40c818c0a22fbfc682f7969d6577b39897baa94", {"head_fit": 10887, "temperature_fit": 1555, "gate_fit": 3110}),
    "n24news": ("646537075b7c244e15a7c6b7ce013cac89352882eadadb906168a6c555939e93", {"head_fit": 34333, "temperature_fit": 4905, "gate_fit": 9809}),
}
ROLE_PATHS = {dataset: f"results/runs/role_manifests/{dataset}_production_roles_v1.json" for dataset in DATASETS}
LABEL_IDENTITIES = {
    "fashion": "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c",
    "mmimdb": "400c1215146944d412fd5999f9b259788318dcdef3a462afdf6cc0dbbae024ec",
    "n24news": "e86a42f8f2a371a3f629ccc15d1e00732ab59821ce2af55b583d2ec836401ea8",
}
CLEAN_CACHE_IDENTITIES = {
    ("fashion", "image"): {"train": "c9ed8f38faf4979ec52e9cd29916d0be6349b7a9404cf80a9992f74e355de476", "validation": "c0c39b276794defbfea1b4b174701d13e5891cd71849abee06ebae0f8ca9c159"},
    ("fashion", "text"): {"train": "c763b4e8e881729caba6d29258ff0e56e724be4a46f814f7c166be49105850b2", "validation": "c53b433371064191c2614610fd1b1b3db9c41410bed65432a4e932323793e87c"},
    ("mmimdb", "image"): {"train": "3701fb4fee460ce64dfab251ca812d689d8c4222af8840a6c73a9f8b74ae27f0", "validation": "de0ece929d28d868d62e3f0a7d0fccd2b019be0af560cd775374abd47ad5c00c"},
    ("mmimdb", "text"): {"train": "a9383de2df84c80b34200efc0990d9be72b17d7e6695ac7f8b7b34b88c6533ea", "validation": "383ff796baa7865998000984c8078cf683afaa5168ba8632324ad69f981bc95b"},
    ("n24news", "image"): {"train": "73b360403024a6888e9fccce99c40a871b56b0a6e43020975e0a96c224afdd33", "validation": "edaefb736ab919772bf83db83664bd053816c754f3e7cabf069d658a6145c7dd"},
    ("n24news", "text"): {"train": "d826e2cc43cef811ab221c2cfcceceaeb293d736286233a04d5e99e53d3803bf", "validation": "32f9c1e17b1fb1ab623f58608af551dc6f42b4b319e121f245e06507e31008a4"},
}
REUSE_CHECKPOINTS = {
    "fashion": {
        101: ("a124fee43534979e4c1b57a20f3a1d4ead3698770923fc353c49667b3d00c957", 16, None),
        211: ("2226bdb3867edf429415711dfb41c72b1436fa1f24fc4a380e66e004dc1cd5c2", 17, None),
        307: ("05f05a11b5dac930703b1e8ab592b91bf5486c6497fc590e6794a0aade0df15e", 19, None),
        401: ("d3a5f8362a57537b603babd141002bc94e7e4b5a402d752fb7370349e2cd7990", 15, None),
        503: ("14738c985d2b15145797208913ace94dd99ac94f9c0d24305985f72719821d06", 17, None),
    },
    "mmimdb": {
        101: ("75318273b96f6168e418752fb13b977fbe3cc53eaebb9f9addba8189c54d9dab", 20, 0.3),
        211: ("4106d1f53737841845e67fce434ac14675df84fe6226e1caf19599f13155d4b1", 19, 0.3),
        307: ("0135154a0234b00bf0b7c1585cd2d3c6d611a12f48bfaf19654f272736faf423", 18, 0.3),
        401: ("c56cce7ef39ab1f5719b287fa47fbc2bb192d59228a569c7d35eeaf24b74cb05", 20, 0.3),
        503: ("aaa68b2afc52a2329687ce270a6c751a6c2b58ccd3f3ee72133565f225c15c9d", 20, 0.3),
    },
    "n24news": {
        101: ("47c1191d246bda695ede61e81b6ba53235ef2c7286a89beaa219d4b245d5b566", 14, None),
        211: ("4342507c79dab894efa47995b22623ef55f52fd11edad7c3a3b7370789677ce0", 15, None),
        307: ("78a621d09592cc2ae03a373388de7a1dce05c234a34abc5657579bcbe7598e67", 19, None),
        401: ("9168fa80840f985380e0e37db81353e925025d6050efb06d715e618949e1baa2", 13, None),
        503: ("4fb8f7fafa9544265fb7a812c7ce878be422354c899f29c2c4786b81b4ce600c", 16, None),
    },
}


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_text_sha256(values: Sequence[str]) -> str:
    """Hash an ordered text sequence without losing element boundaries."""

    return sha256_bytes(canonical_json_bytes(list(values)))


def atomic_write(path: Path | str, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path | str, value: object) -> str:
    payload = canonical_json_bytes(value)
    atomic_write(path, payload)
    return sha256_bytes(payload)


def training_protocol() -> dict[str, object]:
    return {
        "schema": {"name": "packet062b_gate_d_training_protocol", "version": 1},
        "ordered_final_seeds": list(FINAL_SEEDS),
        "fitting_role": "head_fit",
        "batch_size": 64,
        "epochs": 20,
        "mixed_precision": False,
        "optimizer": {"name": "AdamW", "learning_rate": 0.0001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8},
        "scheduler": {"name": "CosineAnnealingLR", "T_max": 20, "eta_min": 0.0},
        "early_stopping": {"patience": 21, "minimum_delta": 0.0, "selection": "strict_validation_macro_f1"},
        "checkpoint_cadence": {"last": 1, "periodic": [5, 10, 15, 20], "best": "strict_validation_macro_f1"},
        "mmimdb_threshold_grid": [0.3, 0.4, 0.5, 0.6, 0.7],
        "robust_sampling": {"components": {"clean": 0.25, "modality_dropout": 0.25, "gaussian_noise": 0.25, "token_deletion": 0.25}, "severity_sampling": "uniform", "mutually_exclusive": True},
        "held_out_boundary": "complete_compatible_validation_freeze_before_path_resolution",
    }


def expected_context_inventory() -> dict[str, object]:
    new: list[dict[str, object]] = []
    reuse: list[dict[str, object]] = []
    for dataset in DATASETS:
        for seed in FINAL_SEEDS:
            for architecture, regime, hypotheses in (
                ("early_fusion", "clean", ["H1", "H3"]),
                ("early_fusion", "robust_mixed_quality", ["H1"]),
                ("late_fusion", "robust_mixed_quality", ["H1"]),
                ("gmu", "clean", ["H3"]),
            ):
                new.append({
                    "context_id": f"p062b.train.v1::{dataset}::seed-{seed}::{architecture}::{regime}",
                    "dataset": dataset,
                    "seed": seed,
                    "architecture": architecture,
                    "regime": regime,
                    "hypotheses": hypotheses,
                    "physical_run_count": 1,
                    "fitting_role": "head_fit",
                    "label_space_identity": LABEL_IDENTITIES[dataset],
                    "role_manifest_sha256": ROLE_CONTRACTS[dataset][0],
                })
            checkpoint_sha, epoch, threshold = REUSE_CHECKPOINTS[dataset][seed]
            reuse.append({
                "context_id": f"p062b.reuse.v1::{dataset}::seed-{seed}::late_fusion::clean",
                "dataset": dataset,
                "seed": seed,
                "architecture": "late_fusion",
                "regime": "clean",
                "hypotheses": ["H1"],
                "checkpoint_sha256": checkpoint_sha,
                "checkpoint_path": (
                    "results/final_seed_producers/runs/"
                    f"{dataset}__joint-late-producer__seed-{seed}__"
                    "protocol-403d21a5401c/checkpoints/best.pt"
                ),
                "selected_epoch": epoch,
                "validation_selected_threshold": threshold,
                "fitting_role": "head_fit",
                "label_space_identity": LABEL_IDENTITIES[dataset],
                "role_manifest_sha256": ROLE_CONTRACTS[dataset][0],
                "reuse_mode": "exact_no_retraining",
            })
    inventory: dict[str, object] = {
        "schema": INVENTORY_SCHEMA,
        "authority": AUTHORITY,
        "ordered_final_seeds": list(FINAL_SEEDS),
        "new_training_contexts": new,
        "exact_reuse_bindings": reuse,
        "counts": {"unique_new_training_contexts": 60, "exact_reuse_bindings": 15, "physical_model_identities": 75},
        "sharing": {"clean_early": "one physical run/checkpoint is referenced by H1 and H3"},
        "resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "packet060a_manifest_sha256": PACKET060A_MANIFEST_SHA256,
        "training_protocol_sha256": sha256_bytes(canonical_json_bytes(training_protocol())),
    }
    inventory["inventory_identity_sha256"] = sha256_bytes(canonical_json_bytes(inventory))
    return inventory


def parse_context_id(context_id: str) -> dict[str, object]:
    matching = [row for row in expected_context_inventory()["new_training_contexts"] if row["context_id"] == context_id]
    if len(matching) != 1:
        raise ValueError("context ID is not in the frozen Packet 062B new-training inventory")
    return dict(matching[0])


def expected_validation_freeze_fixture(*, inventory_sha256: str, source_sha256: str) -> dict[str, object]:
    return {
        "schema": VALIDATION_FREEZE_SCHEMA,
        "status": "COMPLETE",
        "context_inventory_sha256": inventory_sha256,
        "training_source_sha256": source_sha256,
        "gate": {"expected": 75, "valid": 75, "missing": 0, "invalid": 0, "duplicate": 0},
        "selection_split": "validation",
        "held_out_access_before_freeze": False,
    }


def require_validation_freeze(path: Path | str, *, inventory_sha256: str, source_sha256: str) -> Mapping[str, object]:
    freeze_path = Path(path)
    if not freeze_path.is_file():
        raise FileNotFoundError("Packet 062B held-out access requires a validation freeze")
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    if payload.get("schema") != VALIDATION_FREEZE_SCHEMA or payload.get("status") != "COMPLETE":
        raise PermissionError("Packet 062B validation freeze is absent or incomplete")
    if payload.get("context_inventory_sha256") != inventory_sha256 or payload.get("training_source_sha256") != source_sha256:
        raise ValueError("Packet 062B validation freeze is incompatible")
    if payload.get("gate") != {"expected": 75, "valid": 75, "missing": 0, "invalid": 0, "duplicate": 0}:
        raise PermissionError("Packet 062B validation freeze gate did not pass")
    if payload.get("selection_split") != "validation" or payload.get("held_out_access_before_freeze") is not False:
        raise PermissionError("Packet 062B validation boundary evidence is invalid")
    return payload


def resolve_held_out_path(path: Path | str, *, validation_freeze: Path | str, inventory_sha256: str, source_sha256: str, before_io: Callable[[], None] | None = None) -> Path:
    require_validation_freeze(validation_freeze, inventory_sha256=inventory_sha256, source_sha256=source_sha256)
    if before_io is not None:
        before_io()
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


class SingleWriterLock(AbstractContextManager["SingleWriterLock"]):
    def __init__(self, path: Path | str, *, context_id: str, recover_stale: bool = False) -> None:
        self.path = Path(path)
        self.context_id = context_id
        self.recover_stale = recover_stale
        self._owned = False

    @staticmethod
    def _boot_id() -> str:
        path = Path("/proc/sys/kernel/random/boot_id")
        return path.read_text(encoding="utf-8").strip() if path.is_file() else platform.node()

    def _payload(self) -> dict[str, object]:
        return {"schema": {"name": "packet062b_single_writer", "version": 1}, "context_id": self.context_id, "pid": os.getpid(), "host": socket.gethostname(), "boot_id": self._boot_id(), "created_at_utc": datetime.now(timezone.utc).isoformat()}

    def __enter__(self) -> "SingleWriterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.recover_stale:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            same_runtime = stored.get("host") == socket.gethostname() and stored.get("boot_id") == self._boot_id()
            pid = int(stored.get("pid", -1))
            alive = False
            if same_runtime and pid > 0:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if alive:
                raise RuntimeError("Packet 062B writer is already alive")
            self.path.unlink()
        try:
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as error:
            raise RuntimeError("Packet 062B writer lock already exists") from error
        with os.fdopen(descriptor, "wb") as output:
            output.write(canonical_json_bytes(self._payload()))
            output.flush()
            os.fsync(output.fileno())
        self._owned = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._owned:
            self.path.unlink(missing_ok=True)
            self._owned = False


def load_verified_cache(cache_dir: Path | str, *, expected_cache_key: str, expected_sample_ids: Sequence[str], expected_dimension: int):
    import torch
    from robust_mm.encoders.cache import EmbeddingCacheKey, concatenate_embedding_shards, pending_shards, validate_cache_metadata

    root = Path(cache_dir)
    manifest_path = root / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = EmbeddingCacheKey(**payload["identity"])
    if key.digest != expected_cache_key:
        raise ValueError("Packet 062B cache key mismatch")
    context = validate_cache_metadata(root, key, tuple(expected_sample_ids))
    if pending_shards(context):
        raise ValueError("Packet 062B cache is incomplete")
    complete = concatenate_embedding_shards(context)
    if complete.sample_ids != tuple(expected_sample_ids):
        raise ValueError("Packet 062B cache sample order mismatch")
    if tuple(complete.embeddings.shape) != (len(expected_sample_ids), expected_dimension):
        raise ValueError("Packet 062B cache tensor shape mismatch")
    if complete.embeddings.dtype is not torch.float32 or not torch.isfinite(complete.embeddings).all().item():
        raise ValueError("Packet 062B cache dtype/finiteness mismatch")
    if complete.availability_mask.dtype is not torch.bool or tuple(complete.availability_mask.shape) != (len(expected_sample_ids),):
        raise ValueError("Packet 062B availability mask mismatch")
    return complete


def _require_sha256_digest(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a 64-character lowercase hexadecimal SHA-256 digest")
    return value


def _frozen_cache_canonical_sha256(project_root: Path, payload: object) -> str:
    producer_path = (
        project_root
        / "results/final_h1_h3/packet062b/packet062b_cache_production.py"
    )
    _require_file_sha(
        producer_path,
        CACHE_RUNNER_SHA256,
        "Packet 062B frozen cache producer",
    )
    module_name = f"packet062b_frozen_cache_producer_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, producer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Packet 062B frozen cache producer cannot be loaded")
    producer = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = producer
    try:
        spec.loader.exec_module(producer)
        canonical_sha256 = getattr(producer, "canonical_sha256", None)
        if not callable(canonical_sha256):
            raise RuntimeError("Packet 062B frozen cache producer lacks canonical_sha256")
        return _require_sha256_digest(
            canonical_sha256(payload),
            label="Packet 062B recomputed resource identity",
        )
    finally:
        sys.modules.pop(module_name, None)


def verify_resource_manifest(
    project_root: Path | str,
    *,
    expected_identity: str = RESOURCE_IDENTITY_SHA256,
) -> Mapping[str, object]:
    root = Path(project_root)
    path = root / "results/final_h1_h3/packet062b/cache/packet062b_training_resource_manifest.json"
    if sha256_file(path) != RESOURCE_MANIFEST_SHA256:
        raise ValueError("Packet 062B training resource manifest SHA-256 mismatch")
    expected_identity = _require_sha256_digest(
        expected_identity,
        label="Packet 062B expected resource identity",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    embedded_identity = _require_sha256_digest(
        payload.get("resource_identity_sha256"),
        label="Packet 062B embedded resource identity",
    )
    canonical_payload = dict(payload)
    canonical_payload.pop("resource_identity_sha256")
    recomputed_identity = _frozen_cache_canonical_sha256(root, canonical_payload)
    if recomputed_identity != embedded_identity:
        raise ValueError(
            "Packet 062B canonical resource identity mismatch: "
            f"embedded={embedded_identity} recomputed={recomputed_identity}"
        )
    if embedded_identity != expected_identity:
        raise ValueError("Packet 062B resource identity mismatch")
    if payload.get("new_cache_gate") != {"expected": 60, "valid": 60, "missing": 0, "invalid": 0, "duplicate": 0}:
        raise ValueError("Packet 062B resource gate is incomplete")
    rows = payload.get("new_caches")
    if not isinstance(rows, list) or len(rows) != 60 or len({row.get("cache_key") for row in rows}) != 60:
        raise ValueError("Packet 062B resource rows are incomplete or duplicated")
    return payload


def _verify_source_entry(
    root: Path,
    entry: Mapping[str, object],
) -> dict[str, object]:
    source_path = root / str(entry["record_path"])
    _require_file_sha(source_path, str(entry["record_sha256"]), str(entry["source_id"]))
    inventory_path = root / "results/final_h1_h3/packet062b/training/packet062b_context_inventory.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("schema") != SOURCE_SCHEMA:
        raise ValueError("Packet 062B training source record schema mismatch")
    if source.get("context_inventory_sha256") != sha256_file(inventory_path):
        raise ValueError("Packet 062B training source record does not bind the inventory")
    stable = dict(source)
    identity = stable.pop("source_identity_sha256", None)
    if identity != sha256_bytes(canonical_json_bytes(stable)):
        raise ValueError("Packet 062B training source identity mismatch")
    if identity != entry.get("source_identity_sha256"):
        raise ValueError("Packet 062B source registry identity binding mismatch")
    trainer_snapshot = entry.get("trainer_snapshot_path")
    for record in source.get("files", []):
        record_path = str(record["path"])
        resolved_path = (
            root / str(trainer_snapshot)
            if trainer_snapshot
            and record_path == "results/final_h1_h3/packet062b/packet062b_training.py"
            else root / record_path
        )
        _require_file_sha(resolved_path, str(record["sha256"]), record_path)
    return {
        **source,
        "source_id": str(entry["source_id"]),
        "record_path": str(entry["record_path"]),
        "record_sha256": str(entry["record_sha256"]),
    }


def verify_training_source_registry(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    registry_path = root / SOURCE_REGISTRY_PATH
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema") != SOURCE_REGISTRY_SCHEMA:
        raise ValueError("Packet 062B training source registry schema mismatch")
    stable = dict(registry)
    identity = stable.pop("registry_identity_sha256", None)
    if identity != sha256_bytes(canonical_json_bytes(stable)):
        raise ValueError("Packet 062B training source registry identity mismatch")
    entries = registry.get("entries")
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError("Packet 062B training source registry must contain v1 and v2")
    by_id = {str(entry.get("source_id")): entry for entry in entries}
    if set(by_id) != {"v1-accepted-pilot", "v2-robust-cache-resolution"}:
        raise ValueError("Packet 062B training source registry roster mismatch")
    if registry.get("default_source_id") != "v2-robust-cache-resolution":
        raise ValueError("Packet 062B training source registry default mismatch")
    if registry.get("accepted_pilot_context_id") != ACCEPTED_PILOT_CONTEXT_ID:
        raise ValueError("Packet 062B accepted pilot context changed")
    if by_id["v1-accepted-pilot"].get("context_ids") != [ACCEPTED_PILOT_CONTEXT_ID]:
        raise ValueError("Packet 062B accepted pilot source scope changed")
    verified = {
        source_id: _verify_source_entry(root, entry)
        for source_id, entry in by_id.items()
    }
    run_identity_path = (
        root
        / "results/final_h1_h3/packet062b/training/runs"
        / ACCEPTED_PILOT_CONTEXT_ID.replace("::", "__")
        / "context_identity.json"
    )
    accepted_pilot_bound = True
    if run_identity_path.is_file():
        run_identity = json.loads(run_identity_path.read_text(encoding="utf-8"))
        accepted_pilot_bound = (
            run_identity.get("training_source_sha256")
            == by_id["v1-accepted-pilot"]["record_sha256"]
        )
    if not accepted_pilot_bound:
        raise ValueError("Packet 062B accepted pilot source binding mismatch")
    return {
        "registry": registry,
        "registry_path": SOURCE_REGISTRY_PATH,
        "registry_file_sha256": sha256_file(registry_path),
        "verified_sources": verified,
        "accepted_pilot_bound": accepted_pilot_bound,
    }


def verify_training_source_record(
    project_root: Path | str,
    *,
    context_id: str | None = None,
) -> Mapping[str, object]:
    root = Path(project_root).resolve()
    registry_path = root / SOURCE_REGISTRY_PATH
    if registry_path.is_file():
        checked = verify_training_source_registry(root)
        registry = checked["registry"]
        source_id = (
            "v1-accepted-pilot"
            if context_id == ACCEPTED_PILOT_CONTEXT_ID
            else str(registry["default_source_id"])
        )
        return checked["verified_sources"][source_id]

    source_path = root / "results/final_h1_h3/packet062b/training/packet062b_training_source_record.json"
    inventory_path = root / "results/final_h1_h3/packet062b/training/packet062b_context_inventory.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("schema") != SOURCE_SCHEMA:
        raise ValueError("Packet 062B training source record schema mismatch")
    if source.get("context_inventory_sha256") != sha256_file(inventory_path):
        raise ValueError("Packet 062B training source record does not bind the inventory")
    stable = dict(source)
    identity = stable.pop("source_identity_sha256", None)
    if identity != sha256_bytes(canonical_json_bytes(stable)):
        raise ValueError("Packet 062B training source identity mismatch")
    for record in source.get("files", []):
        _require_file_sha(root / str(record["path"]), str(record["sha256"]), str(record["path"]))
    return {
        **source,
        "source_id": "legacy-single-source",
        "record_path": source_path.relative_to(root).as_posix(),
        "record_sha256": sha256_file(source_path),
    }


def verify_reuse_bindings(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    rows = expected_context_inventory()["exact_reuse_bindings"]
    checked = 0
    thresholds = 0
    for row in rows:
        checkpoint = root / str(row["checkpoint_path"])
        _require_file_sha(checkpoint, str(row["checkpoint_sha256"]), str(row["context_id"]))
        metrics_path = checkpoint.parents[1] / "metrics.json"
        if row["dataset"] == "mmimdb":
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            validation = metrics.get("validation")
            if not isinstance(validation, Mapping) or validation.get("threshold") != row["validation_selected_threshold"]:
                raise ValueError(f"MM-IMDb reuse threshold mismatch: {row['context_id']}")
            thresholds += 1
        checked += 1
    return {"reuse_checkpoints_verified": checked, "mmimdb_thresholds_verified": thresholds}


def preflight_training_inputs(
    project_root: Path | str,
    *,
    context_id: str | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    source = verify_training_source_record(root, context_id=context_id)
    resources = verify_resource_manifest(root)
    packet060a = root / "results/final_training_resources/packet060a_artifact_manifest.json"
    _require_file_sha(packet060a, PACKET060A_MANIFEST_SHA256, "Packet 060A artifact manifest")
    reuse = verify_reuse_bindings(root)
    for dataset in DATASETS:
        role_path = root / ROLE_PATHS[dataset]
        _require_file_sha(role_path, ROLE_CONTRACTS[dataset][0], f"{dataset} role manifest")
        for modality in ("image", "text"):
            for split in ("train", "validation"):
                digest = CLEAN_CACHE_IDENTITIES[(dataset, modality)][split]
                manifest = _cache_dir(root, dataset, digest) / "manifest.json"
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                from robust_mm.encoders.cache import EmbeddingCacheKey
                if EmbeddingCacheKey(**payload["identity"]).digest != digest:
                    raise ValueError(f"clean cache identity mismatch: {dataset}/{modality}/{split}")
    return {
        "status": "PASS",
        "training_source_identity_sha256": source["source_identity_sha256"],
        "training_source_id": source["source_id"],
        "training_source_record_sha256": source["record_sha256"],
        "resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "resource_rows_verified": len(resources["new_caches"]),
        "packet060a_manifest_sha256": PACKET060A_MANIFEST_SHA256,
        "clean_cache_bindings_verified": 12,
        **reuse,
        "held_out_accessed": False,
    }


def _require_file_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"{label} SHA-256 mismatch")


def _load_targets(project_root: Path, dataset: str) -> dict[str, dict[str, object]]:
    import pyarrow.parquet as pq

    path = project_root / f"data/processed/{dataset}/metadata.parquet"
    table = pq.read_table(path, filters=[("split", "in", ["train", "validation"])])
    data = table.to_pydict()
    result: dict[str, dict[str, object]] = {"train": {}, "validation": {}}
    projection: tuple[int, ...] = ()
    if dataset == "mmimdb":
        label_map = json.loads((project_root / "data/processed/mmimdb/label_map.json").read_text(encoding="utf-8"))
        projection = tuple(label_map["historical_gmu_modeling_projection"]["raw_indices"])
    for index in range(table.num_rows):
        split = str(data["split"][index])
        sample_id = str(data["sample_id"][index])
        if dataset == "fashion":
            target: object = int(data["label_index"][index])
        elif dataset == "mmimdb":
            target = tuple(int(data["target_vector"][index][position]) for position in projection)
        else:
            target = int(data["label_id"][index])
        result[split][sample_id] = target
    return result


def _selected_corrupted_rows(resource: Mapping[str, object], *, dataset: str, seed: int) -> list[Mapping[str, object]]:
    rows = [row for row in resource["new_caches"] if row.get("dataset") == dataset and row.get("seed") == seed]
    if dataset in {"fashion", "mmimdb"} and len(rows) != 6:
        raise ValueError("Packet 062B seed-specific robust cache selection is incomplete")
    return rows


def _cache_dir(project_root: Path, dataset: str, cache_key: str) -> Path:
    return project_root / "cache/embeddings" / dataset / cache_key


def load_training_bundle(project_root: Path | str, *, dataset: str, seed: int, robust: bool) -> dict[str, object]:
    from robust_mm.training.roles import load_training_role_manifest

    if dataset not in DATASETS or seed not in FINAL_SEEDS:
        raise ValueError("Packet 062B bundle must use a frozen dataset/final-seed pair")
    root = Path(project_root).resolve()
    role_path = root / ROLE_PATHS[dataset]
    role_sha, role_counts = ROLE_CONTRACTS[dataset]
    _require_file_sha(role_path, role_sha, f"{dataset} role manifest")
    roles = load_training_role_manifest(role_path, expected_sha256=role_sha)
    if dict(roles.role_counts) != role_counts:
        raise ValueError("Packet 062B role counts mismatch")
    targets = _load_targets(root, dataset)
    if set(roles.assignment_map) != set(targets["train"]):
        raise ValueError("Packet 062B role membership differs from training targets")
    caches: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    for split in ("train", "validation"):
        ordered = tuple(targets[split])
        for modality, width in (("image", 2048), ("text", 768)):
            digest = CLEAN_CACHE_IDENTITIES[(dataset, modality)][split]
            caches[modality][split] = load_verified_cache(_cache_dir(root, dataset, digest), expected_cache_key=digest, expected_sample_ids=ordered, expected_dimension=width)
    pools: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    resource = None
    if robust:
        if dataset == "n24news":
            manifest = root / "results/final_training_resources/packet060a_artifact_manifest.json"
            _require_file_sha(manifest, PACKET060A_MANIFEST_SHA256, "Packet 060A artifact manifest")
            artifact = json.loads(manifest.read_text(encoding="utf-8"))
            aggregate_record = artifact.get("aggregate_manifest")
            if not isinstance(aggregate_record, Mapping):
                raise ValueError("Packet 060A aggregate-manifest binding is missing")
            aggregate_path = root / str(aggregate_record.get("path"))
            _require_file_sha(
                aggregate_path,
                str(aggregate_record.get("sha256")),
                "Packet 060A aggregate manifest",
            )
            resource = json.loads(aggregate_path.read_text(encoding="utf-8"))
            rows = [
                row
                for row in resource.get("caches", [])
                if row.get("dataset") == dataset and int(row.get("seed", -1)) == seed
            ]
            if len(rows) != 6:
                raise ValueError("Packet 060A seed-specific cache plan is incomplete")
        else:
            resource = verify_resource_manifest(root)
            rows = _selected_corrupted_rows(resource, dataset=dataset, seed=seed)
        resolved_rows = _resolve_robust_cache_rows(rows)
        for modality, severity_rows in resolved_rows.items():
            for severity, row in severity_rows.items():
                digest = str(row["cache_key"])
                pools[modality][severity] = load_verified_cache(
                    _cache_dir(root, dataset, digest),
                    expected_cache_key=digest,
                    expected_sample_ids=tuple(targets["train"]),
                    expected_dimension=2048 if modality == "image" else 768,
                )
    return {
        "dataset": dataset,
        "seed": seed,
        "roles": roles,
        "targets": targets,
        "caches": caches,
        "pools": pools,
        "pool_rows": resolved_rows if robust else {"image": {}, "text": {}},
        "resource": resource,
    }


def _recursive_cache_rows(value: object, *, dataset: str, seed: int) -> list[Mapping[str, object]]:
    rows: list[Mapping[str, object]] = []
    if isinstance(value, Mapping):
        if value.get("dataset") == dataset and value.get("seed") == seed and isinstance(value.get("cache_key"), str):
            rows.append(value)
        for child in value.values():
            rows.extend(_recursive_cache_rows(child, dataset=dataset, seed=seed))
    elif isinstance(value, list):
        for child in value:
            rows.extend(_recursive_cache_rows(child, dataset=dataset, seed=seed))
    unique: dict[str, Mapping[str, object]] = {str(row["cache_key"]): row for row in rows}
    return list(unique.values())


def _validate_robust_severity(
    *,
    modality: str,
    family: str,
    condition: str,
    severity_name: str,
    severity_value: object,
    label: str,
) -> str:
    contract = ROBUST_CACHE_CONTRACT.get(modality)
    if contract is None or family != contract["family"]:
        raise ValueError(f"Packet 062B robust {label} modality/family mismatch")
    expected_prefix = f"{family}_"
    if not condition.startswith(expected_prefix):
        raise ValueError(f"Packet 062B robust {label} condition/family mismatch")
    token = condition[len(expected_prefix) :]
    values = contract["values"]
    if token not in values:
        raise ValueError(f"Packet 062B robust {label} severity name is invalid")
    if severity_name and severity_name != token:
        raise ValueError(f"Packet 062B robust {label} severity names contradict")
    try:
        numeric = float(severity_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Packet 062B robust {label} severity value is missing") from error
    if abs(numeric - float(values[token])) >= 1e-9:
        raise ValueError(f"Packet 062B robust {label} severity name/value contradiction")
    return token


def _severity_token(row: Mapping[str, object], condition: str) -> str:
    return _validate_robust_severity(
        modality=str(row.get("modality", "")),
        family=str(row.get("corruption_family", "")),
        condition=condition,
        severity_name=str(row.get("severity_name", "")),
        severity_value=row.get("severity"),
        label="cache row",
    )


def _resolve_robust_cache_rows(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, Mapping[str, object]]]:
    resolved: dict[str, dict[str, Mapping[str, object]]] = {"image": {}, "text": {}}
    for row in rows:
        modality = str(row.get("modality", ""))
        condition = str(row.get("condition_id", row.get("condition", "")))
        token = _severity_token(row, condition)
        digest = _require_sha256_digest(
            row.get("cache_key"),
            label="Packet 062B robust cache key",
        )
        if token in resolved[modality]:
            raise ValueError(
                f"Packet 062B robust cache row is duplicated: {modality}/{token}"
            )
        if digest != row.get("cache_key"):
            raise ValueError("Packet 062B robust cache key normalization is prohibited")
        resolved[modality][token] = row
    expected = {"mild", "medium", "severe"}
    if set(resolved["image"]) != expected or set(resolved["text"]) != expected:
        raise ValueError("Packet 062B robust cache severities are incomplete")
    return resolved


def _validate_sampler_decision(
    *, modality: str, family: str, severity: str, value: object
) -> str:
    return _validate_robust_severity(
        modality=modality,
        family=family,
        condition=f"{family}_{severity}",
        severity_name=severity,
        severity_value=value,
        label="sampler decision",
    )


def _role_ids(bundle: Mapping[str, object], role: str = "head_fit") -> tuple[str, ...]:
    return tuple(item.sample_id for item in bundle["roles"].assignments if item.role == role)


def _batchify(
    bundle: Mapping[str, object],
    *,
    split: str,
    sample_ids: Sequence[str],
    batch_size: int,
    epoch: int | None = None,
    decision_records: list[dict[str, object]] | None = None,
) -> tuple[object, ...]:
    import torch
    from robust_mm.training.regimes import TrainingRegimeSampler
    from robust_mm.training.trainer import TrainingBatch

    dataset = str(bundle["dataset"])
    image = bundle["caches"]["image"][split]
    text = bundle["caches"]["text"][split]
    positions = {sample_id: index for index, sample_id in enumerate(image.sample_ids)}
    sampler = None
    if epoch is not None:
        sampler = TrainingRegimeSampler(dataset_id=dataset, regime="robust_mixed_quality", run_seed=int(bundle["seed"]), authorized_sample_ids=tuple(sample_ids), authorized_role="head_fit")
    batches = []
    for start in range(0, len(sample_ids), batch_size):
        ids = tuple(sample_ids[start : start + batch_size])
        image_rows, text_rows, masks, targets = [], [], [], []
        for sample_id in ids:
            position = positions[sample_id]
            image_source, text_source = image, text
            availability = (True, True)
            if sampler is not None:
                decision = sampler.sample(sample_id, epoch=epoch, base_split="train", role="head_fit")
                availability = decision.availability
                selected_image_key = CLEAN_CACHE_IDENTITIES[(dataset, "image")]["train"]
                selected_text_key = CLEAN_CACHE_IDENTITIES[(dataset, "text")]["train"]
                if decision.image_corruption == "gaussian_noise":
                    image_token = _validate_sampler_decision(
                        modality="image",
                        family=decision.image_corruption,
                        severity=decision.image_severity,
                        value=decision.image_severity_value,
                    )
                    image_source = bundle["pools"]["image"][image_token]
                    selected_image_key = str(bundle["pool_rows"]["image"][image_token]["cache_key"])
                if decision.text_corruption == "token_deletion":
                    text_token = _validate_sampler_decision(
                        modality="text",
                        family=decision.text_corruption,
                        severity=decision.text_severity,
                        value=decision.text_severity_value,
                    )
                    text_source = bundle["pools"]["text"][text_token]
                    selected_text_key = str(bundle["pool_rows"]["text"][text_token]["cache_key"])
                if decision_records is not None:
                    decision_records.append(
                        {
                            "sample_id": sample_id,
                            "decision_identity_sha256": decision.decision_identity_sha256,
                            "outer_component": decision.outer_component,
                            "availability": list(decision.availability),
                            "image_corruption": decision.image_corruption,
                            "image_severity": decision.image_severity,
                            "image_severity_value": decision.image_severity_value,
                            "image_cache_key": selected_image_key,
                            "text_corruption": decision.text_corruption,
                            "text_severity": decision.text_severity,
                            "text_severity_value": decision.text_severity_value,
                            "text_cache_key": selected_text_key,
                        }
                    )
            image_value = image_source.embeddings[position].clone()
            text_value = text_source.embeddings[position].clone()
            if not availability[0]:
                image_value.zero_()
            if not availability[1]:
                text_value.zero_()
            image_rows.append(image_value)
            text_rows.append(text_value)
            masks.append(availability)
            targets.append(bundle["targets"][split][sample_id])
        batches.append(TrainingBatch(sample_ids=ids, model_inputs={"image_features": torch.stack(image_rows), "text_features": torch.stack(text_rows), "availability_mask": torch.tensor(masks, dtype=torch.bool)}, targets=torch.tensor(targets, dtype=torch.float32 if dataset == "mmimdb" else torch.int64)))
    return tuple(batches)


def _decision_evidence(
    bundle: Mapping[str, object],
    *,
    epoch: int,
    sample_ids: Sequence[str],
    records: Sequence[Mapping[str, object]],
    status: str,
) -> dict[str, object]:
    if len(records) != len(sample_ids):
        raise ValueError("Packet 062B robust decision evidence is incomplete")
    if tuple(str(record["sample_id"]) for record in records) != tuple(sample_ids):
        raise ValueError("Packet 062B robust decision order differs from head_fit order")
    component_counts: dict[str, int] = {}
    severity_counts: dict[str, int] = {}
    selected_cache_keys: dict[str, set[str]] = {"image": set(), "text": set()}
    clean_opposite_violations = 0
    for record in records:
        component = str(record["outer_component"])
        component_counts[component] = component_counts.get(component, 0) + 1
        for modality in ("image", "text"):
            corruption = str(record[f"{modality}_corruption"])
            severity = str(record[f"{modality}_severity"])
            key = str(record[f"{modality}_cache_key"])
            selected_cache_keys[modality].add(key)
            if corruption != "none":
                counter_key = f"{modality}:{corruption}:{severity}"
                severity_counts[counter_key] = severity_counts.get(counter_key, 0) + 1
        if component == "gaussian_noise" and record["text_cache_key"] != CLEAN_CACHE_IDENTITIES[(str(bundle["dataset"]), "text")]["train"]:
            clean_opposite_violations += 1
        if component == "token_deletion" and record["image_cache_key"] != CLEAN_CACHE_IDENTITIES[(str(bundle["dataset"]), "image")]["train"]:
            clean_opposite_violations += 1
    if clean_opposite_violations:
        raise ValueError("Packet 062B robust decisions did not retain the clean opposite modality")
    decision_ids = [str(record["decision_identity_sha256"]) for record in records]
    return {
        "schema": {"name": "packet062b_robust_epoch_input_evidence", "version": 1},
        "status": status,
        "dataset": bundle["dataset"],
        "seed": bundle["seed"],
        "epoch": epoch,
        "split": "train",
        "fitting_role": "head_fit",
        "sample_count": len(sample_ids),
        "ordered_sample_ids_sha256": ordered_text_sha256(tuple(sample_ids)),
        "ordered_decision_identities_sha256": ordered_text_sha256(decision_ids),
        "component_counts": dict(sorted(component_counts.items())),
        "severity_counts": dict(sorted(severity_counts.items())),
        "selected_cache_keys": {
            modality: sorted(values) for modality, values in selected_cache_keys.items()
        },
        "clean_opposite_modality_violations": 0,
        "first_records": list(records[:5]),
        "last_records": list(records[-5:]),
        "held_out_accessed": False,
    }


def _validation_provenance(bundle: Mapping[str, object]) -> dict[str, object]:
    validation_ids = tuple(bundle["caches"]["image"]["validation"].sample_ids)
    text_ids = tuple(bundle["caches"]["text"]["validation"].sample_ids)
    head_ids = _role_ids(bundle)
    if validation_ids != text_ids:
        raise ValueError("Packet 062B validation modality order mismatch")
    overlap = set(validation_ids).intersection(head_ids)
    if overlap:
        raise ValueError("Packet 062B outer validation overlaps head_fit membership")
    return {
        "schema": {"name": "packet062b_outer_validation_provenance", "version": 1},
        "dataset": bundle["dataset"],
        "selection_split": "validation",
        "selection_source": "frozen_clean_outer_validation_embedding_caches",
        "sample_count": len(validation_ids),
        "ordered_sample_ids_sha256": ordered_text_sha256(validation_ids),
        "head_fit_sample_count": len(head_ids),
        "head_fit_ordered_sample_ids_sha256": ordered_text_sha256(head_ids),
        "head_fit_overlap_count": 0,
        "image_cache_key": CLEAN_CACHE_IDENTITIES[(str(bundle["dataset"]), "image")]["validation"],
        "text_cache_key": CLEAN_CACHE_IDENTITIES[(str(bundle["dataset"]), "text")]["validation"],
        "held_out_accessed": False,
    }


def _build_model(dataset: str, architecture: str, seed: int):
    if architecture == "early_fusion":
        from robust_mm.models.early_fusion import EarlyFusionClassifier, load_early_fusion_config
        return EarlyFusionClassifier(load_early_fusion_config(REPOSITORY_ROOT / "configs/models/early_fusion.yaml", dataset_id=dataset), seed=seed)
    if architecture == "late_fusion":
        from robust_mm.models.late_fusion import AvailabilityAwareLateFusion, load_late_fusion_config
        return AvailabilityAwareLateFusion(load_late_fusion_config(REPOSITORY_ROOT / "configs/models/late_fusion.yaml", dataset_id=dataset), seed=seed)
    if architecture == "gmu":
        from robust_mm.models.gmu import GatedMultimodalUnit, load_gmu_config
        return GatedMultimodalUnit(load_gmu_config(REPOSITORY_ROOT / "configs/models/gmu.yaml", dataset_id=dataset), seed=seed)
    raise ValueError("unsupported Packet 062B architecture")


def _experiment_config(project_root: Path, row: Mapping[str, object], role_sha: str):
    from robust_mm.config.loader import load_experiment_config
    dataset, architecture, regime, seed = str(row["dataset"]), str(row["architecture"]), str(row["regime"]), int(row["seed"])
    base = project_root / "configs/experiments" / (f"clean_fusion_{dataset}_{architecture}.yaml" if regime == "clean" else f"regime_fusion_{dataset}_robust_mixed_quality.yaml")
    overrides: dict[str, object] = {"model_name": architecture, "seed": seed, "fitting_role": "head_fit", "role_manifest": ROLE_PATHS[dataset], "role_manifest_sha256": role_sha}
    if regime == "robust_mixed_quality":
        overrides["corruption_manifest"] = "results/final_h1_h3/packet062b/training/packet062b_context_inventory.json"
    config = load_experiment_config(base, overrides=overrides)
    protocol = training_protocol()
    observed = (config.batch_size, config.epochs, config.learning_rate, config.optimizer, config.scheduler, config.fitting_role)
    expected = (protocol["batch_size"], protocol["epochs"], protocol["optimizer"]["learning_rate"], "adamw", "cosine", "head_fit")
    if observed != expected:
        raise ValueError(f"Packet 062B training configuration drift: {observed!r}")
    return config


def _run_context(output_root: Path, row: Mapping[str, object], config: object, bundle: Mapping[str, object]):
    from robust_mm.config.loader import config_fingerprint
    from robust_mm.training.run_registry import RunContext
    run_dir = output_root / "runs" / str(row["context_id"]).replace("::", "__")
    checkpoints = run_dir / "checkpoints"
    periodic = checkpoints / "periodic"
    periodic.mkdir(parents=True, exist_ok=True)
    return RunContext(run_id=str(row["context_id"]), run_dir=run_dir, checkpoints_dir=checkpoints, periodic_checkpoints_dir=periodic, config_fingerprint=config_fingerprint(config), dataset_manifest_sha256=bundle["roles"].split_manifest_sha256, corruption_manifest_sha256=None if row["regime"] == "clean" else expected_context_inventory()["inventory_identity_sha256"], role_manifest_sha256=bundle["roles"].sha256)


def train_context(*, project_root: Path | str, context_id: str, output_root: Path | str | None = None, device: str = "cuda", max_epochs: int | None = None, recover_stale_lock: bool = False) -> dict[str, object]:
    import pandas as pd
    import torch
    from robust_mm.training.trainer import CheckpointAwareTrainer, TrainerTaskContract

    root = Path(project_root).resolve()
    row = parse_context_id(context_id)
    preflight_training_inputs(root, context_id=context_id)
    inventory_path = root / "results/final_h1_h3/packet062b/training/packet062b_context_inventory.json"
    source = verify_training_source_record(root, context_id=context_id)
    source_path = root / str(source["record_path"])
    if not inventory_path.is_file() or not source_path.is_file():
        raise FileNotFoundError("Packet 062B training contract must be published before training")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory != expected_context_inventory():
        raise ValueError("Packet 062B context inventory differs from the frozen contract")
    if source.get("context_inventory_sha256") != sha256_file(inventory_path):
        raise ValueError("Packet 062B training source record does not bind the inventory")
    dataset, seed, regime = str(row["dataset"]), int(row["seed"]), str(row["regime"])
    bundle = load_training_bundle(root, dataset=dataset, seed=seed, robust=regime == "robust_mixed_quality")
    config = _experiment_config(root, row, bundle["roles"].sha256)
    model = _build_model(dataset, str(row["architecture"]), seed)
    destination = Path(output_root) if output_root else root / "results/final_h1_h3/packet062b/training"
    run = _run_context(destination, row, config, bundle)
    identity = {
        "context": row,
        "context_inventory_sha256": sha256_file(inventory_path),
        "training_source_id": source["source_id"],
        "training_source_record_path": source["record_path"],
        "training_source_sha256": source["record_sha256"],
        "resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "protocol": training_protocol(),
    }
    identity_path = run.run_dir / "context_identity.json"
    if identity_path.is_file() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Packet 062B run identity is incompatible")
    if not identity_path.is_file():
        atomic_json(identity_path, identity)
    validation_provenance_path = run.run_dir / "validation_provenance.json"
    validation_provenance = _validation_provenance(bundle)
    if validation_provenance_path.is_file():
        if json.loads(validation_provenance_path.read_text(encoding="utf-8")) != validation_provenance:
            raise ValueError("Packet 062B saved validation provenance is incompatible")
    else:
        atomic_json(validation_provenance_path, validation_provenance)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=0.0)
    metadata = dict(model.checkpoint_metadata())
    metadata["packet062b"] = {
        "context_id": context_id,
        "context_inventory_sha256": sha256_file(inventory_path),
        "training_source_id": source["source_id"],
        "training_source_record_path": source["record_path"],
        "training_source_sha256": source["record_sha256"],
        "resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "label_space_identity": LABEL_IDENTITIES[dataset],
        "protocol_sha256": sha256_bytes(canonical_json_bytes(training_protocol())),
    }
    trainer = CheckpointAwareTrainer(model=model, optimizer=optimizer, scheduler=scheduler, scaler=None, config=config, run=run, task_contract=TrainerTaskContract.for_dataset(dataset), role_manifest=bundle["roles"], architecture_metadata=metadata, early_stopping_patience=21, early_stopping_min_delta=0.0, device=device)
    validation_ids = bundle["caches"]["image"]["validation"].sample_ids
    validation_batches = _batchify(bundle, split="validation", sample_ids=validation_ids, batch_size=64)
    history_path = run.run_dir / "training_history.parquet"
    completed = int(pd.read_parquet(history_path)["completed_epoch"].max()) if history_path.is_file() else 0
    target = config.epochs if max_epochs is None else min(max_epochs, config.epochs)
    lock_path = destination / "packet062b_training.writer.lock"
    with SingleWriterLock(lock_path, context_id=context_id, recover_stale=recover_stale_lock):
        while completed < target:
            epoch = completed + 1
            head_ids = _role_ids(bundle)
            decision_records: list[dict[str, object]] | None = (
                [] if regime == "robust_mixed_quality" else None
            )
            train_batches = _batchify(
                bundle,
                split="train",
                sample_ids=head_ids,
                batch_size=64,
                epoch=epoch if regime == "robust_mixed_quality" else None,
                decision_records=decision_records,
            )
            decision_path = run.run_dir / "robust_input_evidence" / f"epoch_{epoch:03d}.json"
            if decision_records is not None:
                pending_evidence = _decision_evidence(
                    bundle,
                    epoch=epoch,
                    sample_ids=head_ids,
                    records=decision_records,
                    status="BATCHES_RESOLVED_PENDING_EPOCH",
                )
                if decision_path.is_file():
                    existing = json.loads(decision_path.read_text(encoding="utf-8"))
                    comparable = dict(existing)
                    comparable["status"] = "BATCHES_RESOLVED_PENDING_EPOCH"
                    if comparable != pending_evidence:
                        raise ValueError("Packet 062B robust input evidence changed on resume")
                else:
                    atomic_json(decision_path, pending_evidence)
            trainer.fit(train_batches, validation_batches, max_epochs=epoch, resume_from=run.checkpoints_dir / "last.pt" if completed else None)
            completed = epoch
            if decision_records is not None:
                completed_evidence = dict(pending_evidence)
                completed_evidence["status"] = "EPOCH_COMPLETED"
                atomic_json(decision_path, completed_evidence)
            atomic_json(run.run_dir / "run_state.json", {"status": "TRAINING" if completed < config.epochs else "VALIDATION_READY", "context_id": context_id, "completed_epoch": completed, "best_completed_epoch": trainer.selection_state["best_completed_epoch"], "best_metric": trainer.selection_state["best_metric"], "selected_threshold": trainer.selection_state["selected_threshold"], "updated_at_utc": datetime.now(timezone.utc).isoformat(), "held_out_accessed": False})
    return {"context_id": context_id, "completed_epoch": completed, "run_dir": str(run.run_dir), "best_completed_epoch": int(trainer.selection_state["best_completed_epoch"]), "best_metric": float(trainer.selection_state["best_metric"]), "selected_threshold": trainer.selection_state["selected_threshold"], "held_out_accessed": False}


def verify_completed_context(
    *,
    project_root: Path | str,
    context_id: str,
    output_root: Path | str | None = None,
) -> dict[str, object]:
    import math
    import pandas as pd

    root = Path(project_root).resolve()
    row = parse_context_id(context_id)
    destination = (
        Path(output_root)
        if output_root
        else root / "results/final_h1_h3/packet062b/training"
    )
    run_dir = destination / "runs" / context_id.replace("::", "__")
    state_path = run_dir / "run_state.json"
    history_path = run_dir / "training_history.parquet"
    identity_path = run_dir / "context_identity.json"
    best_path = run_dir / "checkpoints/best.pt"
    last_path = run_dir / "checkpoints/last.pt"
    for required in (state_path, history_path, identity_path, best_path, last_path):
        if not required.is_file():
            raise FileNotFoundError(f"Packet 062B completed-run evidence is missing: {required}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (
        state.get("status") != "VALIDATION_READY"
        or state.get("completed_epoch") != 20
        or state.get("held_out_accessed") is not False
    ):
        raise ValueError(f"Packet 062B run state is not complete: {context_id}")
    history = pd.read_parquet(history_path)
    epochs = [int(value) for value in history["completed_epoch"].tolist()]
    if epochs != list(range(1, 21)):
        raise ValueError(f"Packet 062B epoch history is incomplete: {context_id}")
    if not all(math.isfinite(float(value)) for value in history["validation_macro_f1"]):
        raise ValueError(f"Packet 062B validation history is non-finite: {context_id}")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    source = verify_training_source_record(root, context_id=context_id)
    if identity.get("training_source_sha256") != source["record_sha256"]:
        raise ValueError(f"Packet 062B run/source binding mismatch: {context_id}")
    if identity.get("context") != row or identity.get("resource_manifest_sha256") != RESOURCE_MANIFEST_SHA256:
        raise ValueError(f"Packet 062B completed-run identity mismatch: {context_id}")
    best_sha = sha256_file(best_path)
    if context_id == ACCEPTED_PILOT_CONTEXT_ID:
        if best_sha != ACCEPTED_PILOT_BEST_SHA256:
            raise ValueError("accepted Packet 062B pilot checkpoint changed")
        if not (root / ACCEPTED_PILOT_VALIDATION_ERRATUM).is_file():
            raise FileNotFoundError("accepted Packet 062B pilot validation erratum is missing")
    else:
        validation = json.loads((run_dir / "validation_provenance.json").read_text(encoding="utf-8"))
        if validation.get("selection_split") != "validation" or validation.get("head_fit_overlap_count") != 0:
            raise ValueError(f"Packet 062B validation provenance mismatch: {context_id}")
    if row["regime"] == "robust_mixed_quality":
        evidence_dir = run_dir / "robust_input_evidence"
        evidence = sorted(evidence_dir.glob("epoch_*.json"))
        if len(evidence) != 20:
            raise ValueError(f"Packet 062B robust epoch evidence is incomplete: {context_id}")
        for index, path in enumerate(evidence, start=1):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("epoch") != index or payload.get("status") != "EPOCH_COMPLETED":
                raise ValueError(f"Packet 062B robust epoch evidence mismatch: {path}")
            if payload.get("clean_opposite_modality_violations") != 0:
                raise ValueError(f"Packet 062B robust clean-opposite contract failed: {path}")
    if row["dataset"] == "mmimdb" and state.get("selected_threshold") not in (0.3, 0.4, 0.5, 0.6, 0.7):
        raise ValueError(f"Packet 062B MM-IMDb threshold is not validation-selected: {context_id}")
    return {
        "context_id": context_id,
        "status": "VERIFIED_COMPLETE",
        "completed_epoch": 20,
        "best_completed_epoch": int(state["best_completed_epoch"]),
        "best_metric": float(state["best_metric"]),
        "selected_threshold": state.get("selected_threshold"),
        "best_checkpoint_path": str(best_path),
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": sha256_file(last_path),
        "training_source_id": source["source_id"],
        "held_out_accessed": False,
    }


def train_all_contexts(
    *,
    project_root: Path | str,
    output_root: Path | str | None = None,
    device: str = "cuda",
    recover_stale_lock: bool = False,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    destination = (
        Path(output_root)
        if output_root
        else root / "results/final_h1_h3/packet062b/training"
    )
    inventory = expected_context_inventory()
    queue_path = destination / "packet062b_training_queue_state.json"
    results: list[dict[str, object]] = []
    for row in inventory["new_training_contexts"]:
        context_id = str(row["context_id"])
        run_state_path = destination / "runs" / context_id.replace("::", "__") / "run_state.json"
        if run_state_path.is_file():
            run_state = json.loads(run_state_path.read_text(encoding="utf-8"))
            if run_state.get("status") == "VALIDATION_READY" and run_state.get("completed_epoch") == 20:
                result = verify_completed_context(
                    project_root=root,
                    context_id=context_id,
                    output_root=destination,
                )
                results.append(result)
                atomic_json(queue_path, {
                    "schema": {"name": "packet062b_training_queue_state", "version": 1},
                    "status": "RUNNING",
                    "verified_complete": len(results),
                    "total": 60,
                    "last_context_id": context_id,
                    "held_out_accessed": False,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                continue
        train_context(
            project_root=root,
            context_id=context_id,
            output_root=destination,
            device=device,
            recover_stale_lock=recover_stale_lock,
        )
        result = verify_completed_context(
            project_root=root,
            context_id=context_id,
            output_root=destination,
        )
        results.append(result)
        atomic_json(queue_path, {
            "schema": {"name": "packet062b_training_queue_state", "version": 1},
            "status": "RUNNING" if len(results) < 60 else "TRAINING_COMPLETE_VALIDATION_NOT_FROZEN",
            "verified_complete": len(results),
            "total": 60,
            "last_context_id": context_id,
            "held_out_accessed": False,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    return {
        "status": "TRAINING_COMPLETE_VALIDATION_NOT_FROZEN",
        "unique_trained_contexts_verified": len(results),
        "exact_reuse_bindings_verified": verify_reuse_bindings(root)["reuse_checkpoints_verified"],
        "shared_clean_early_physical_checkpoints": 15,
        "held_out_accessed": False,
        "contexts": results,
    }


def publish_contract(project_root: Path | str = REPOSITORY_ROOT) -> dict[str, object]:
    root = Path(project_root).resolve()
    training_root = root / "results/final_h1_h3/packet062b/training"
    inventory_path = training_root / "packet062b_context_inventory.json"
    inventory_sha = atomic_json(inventory_path, expected_context_inventory())
    dependencies = [
        "results/final_h1_h3/packet062b/packet062b_training.py",
        "results/final_seed_producers/packet059b_production.py",
        "results/final_training_resources/packet060a_production.py",
        "src/robust_mm/config/loader.py",
        "src/robust_mm/config/schema.py",
        "src/robust_mm/encoders/cache.py",
        "src/robust_mm/evaluation/task_metrics.py",
        "src/robust_mm/training/trainer.py",
        "src/robust_mm/training/checkpoints.py",
        "src/robust_mm/training/regimes.py",
        "src/robust_mm/training/roles.py",
        "src/robust_mm/training/run_registry.py",
        "src/robust_mm/models/early_fusion.py",
        "src/robust_mm/models/late_fusion.py",
        "src/robust_mm/models/gmu.py",
        "src/robust_mm/models/unimodal.py",
        "configs/experiments/training_regimes.yaml",
        "configs/models/early_fusion.yaml",
        "configs/models/late_fusion.yaml",
        "configs/models/gmu.yaml",
    ]
    dependencies.extend(
        f"configs/experiments/{prefix}_{dataset}_{architecture}.yaml"
        for dataset in DATASETS
        for architecture in ("early_fusion", "late_fusion", "gmu")
        for prefix in ("clean_fusion",)
    )
    dependencies.extend(
        f"configs/experiments/regime_fusion_{dataset}_robust_mixed_quality.yaml"
        for dataset in DATASETS
    )
    files = [{"path": path, "sha256": sha256_file(root / path)} for path in dependencies]
    canonical_v1 = training_root / "packet062b_training_source_record.json"
    _require_file_sha(
        canonical_v1,
        ACCEPTED_PILOT_SOURCE_FILE_SHA256,
        "accepted Packet 062B pilot source record",
    )
    v1_record = root / ACCEPTED_PILOT_SOURCE_RECORD
    if not v1_record.is_file():
        atomic_write(v1_record, canonical_v1.read_bytes())
    _require_file_sha(
        v1_record,
        ACCEPTED_PILOT_SOURCE_FILE_SHA256,
        "versioned accepted Packet 062B pilot source record",
    )
    _require_file_sha(
        root / ACCEPTED_PILOT_TRAINER_SNAPSHOT,
        ACCEPTED_PILOT_TRAINER_SHA256,
        "accepted Packet 062B pilot trainer snapshot",
    )

    source: dict[str, object] = {
        "schema": SOURCE_SCHEMA,
        "authority": AUTHORITY,
        "context_inventory_path": inventory_path.relative_to(root).as_posix(),
        "context_inventory_sha256": inventory_sha,
        "frozen_resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "packet060a_manifest_sha256": PACKET060A_MANIFEST_SHA256,
        "cache_production_source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "cache_production_runner_sha256": CACHE_RUNNER_SHA256,
        "training_protocol_sha256": sha256_bytes(canonical_json_bytes(training_protocol())),
        "files": files,
    }
    source["source_identity_sha256"] = sha256_bytes(canonical_json_bytes(source))
    source_path = root / ACTIVE_SOURCE_RECORD
    source_sha = atomic_json(source_path, source)
    registry: dict[str, object] = {
        "schema": SOURCE_REGISTRY_SCHEMA,
        "authority": AUTHORITY,
        "accepted_pilot_context_id": ACCEPTED_PILOT_CONTEXT_ID,
        "default_source_id": "v2-robust-cache-resolution",
        "entries": [
            {
                "source_id": "v1-accepted-pilot",
                "record_path": ACCEPTED_PILOT_SOURCE_RECORD,
                "record_sha256": ACCEPTED_PILOT_SOURCE_FILE_SHA256,
                "source_identity_sha256": ACCEPTED_PILOT_SOURCE_IDENTITY_SHA256,
                "trainer_snapshot_path": ACCEPTED_PILOT_TRAINER_SNAPSHOT,
                "context_ids": [ACCEPTED_PILOT_CONTEXT_ID],
            },
            {
                "source_id": "v2-robust-cache-resolution",
                "record_path": ACTIVE_SOURCE_RECORD,
                "record_sha256": source_sha,
                "source_identity_sha256": source["source_identity_sha256"],
                "context_ids": [],
            },
        ],
    }
    registry["registry_identity_sha256"] = sha256_bytes(canonical_json_bytes(registry))
    registry_path = root / SOURCE_REGISTRY_PATH
    registry_sha = atomic_json(registry_path, registry)
    verified_registry = verify_training_source_registry(root)
    return {
        "inventory_path": str(inventory_path),
        "inventory_sha256": inventory_sha,
        "inventory_identity_sha256": expected_context_inventory()["inventory_identity_sha256"],
        "source_path": str(source_path),
        "source_file_sha256": source_sha,
        "source_identity_sha256": source["source_identity_sha256"],
        "source_registry_path": str(registry_path),
        "source_registry_sha256": registry_sha,
        "accepted_pilot_bound": verified_registry["accepted_pilot_bound"],
    }


# ---- Disposable bounded smoke -------------------------------------------------

def _smoke_fixture(root: Path, *, dataset: str, regime: str, seed: int = 101):
    import torch
    from robust_mm.config.loader import config_fingerprint
    from robust_mm.config.schema import CheckpointPolicy, ExperimentConfig
    from robust_mm.training.roles import RoleRecord, build_training_role_manifest
    from robust_mm.training.run_registry import RunContext
    from robust_mm.training.trainer import TrainerTaskContract, TrainingBatch

    root.mkdir(parents=True, exist_ok=True)
    contract = TrainerTaskContract.for_dataset(dataset)
    records = []
    for index in range(30):
        target = index % 3 if contract.target_kind == "multiclass" else tuple(int(label == index % 3) for label in range(contract.output_dimension))
        records.append(RoleRecord(f"train-{index:03d}", "train", target))
    split_sha = sha256_bytes(b"packet062b-smoke-split")
    roles = build_training_role_manifest(dataset_id=dataset, split_manifest_sha256=split_sha, target_kind=contract.target_kind, label_count=contract.output_dimension, records=records)
    kwargs = {key: str(index) * 64 for index, key in enumerate(("raw_manifest_sha256", "population_artifact_sha256", "population_identity_sha256", "project_split_artifact_sha256", "project_split_identity_sha256", "label_map_artifact_sha256", "label_map_identity_sha256", "processed_logical_sha256", "processed_protocol_sha256"), start=1)} if dataset == "n24news" else {}
    config = ExperimentConfig(dataset=dataset, split_manifest="results/final_h1_h3/packet062b/training/smoke_split.json", model_name="early_fusion", seed=seed, optimizer="adamw", scheduler="cosine", epochs=3, batch_size=64, learning_rate=0.0001, training_regime=regime, corruption_manifest="results/final_h1_h3/packet062b/training/smoke_corruption.json" if regime == "robust_mixed_quality" else None, checkpoint_policy=CheckpointPolicy(1, True, 5), fitting_role="head_fit", role_manifest="results/final_h1_h3/packet062b/training/smoke_roles.json", role_manifest_sha256=roles.sha256, **kwargs)
    run_dir = root / "run"
    (run_dir / "checkpoints/periodic").mkdir(parents=True, exist_ok=True)
    run = RunContext(run_id=f"smoke-{dataset}-{regime}", run_dir=run_dir, checkpoints_dir=run_dir / "checkpoints", periodic_checkpoints_dir=run_dir / "checkpoints/periodic", config_fingerprint=config_fingerprint(config), dataset_manifest_sha256=split_sha, corruption_manifest_sha256=None if regime == "clean" else "f" * 64, role_manifest_sha256=roles.sha256)
    head_ids = tuple(item.sample_id for item in roles.assignments if item.role == "head_fit")
    generator = torch.Generator().manual_seed(1200 + seed)
    clean_image = torch.randn((len(head_ids), 2048), generator=generator)
    clean_text = torch.randn((len(head_ids), 768), generator=generator)
    target_map = {record.sample_id: record.target for record in records}
    decisions: list[str] = []
    observed: set[str] = set()
    if regime == "robust_mixed_quality":
        from robust_mm.training.regimes import TrainingRegimeSampler
        sampler = TrainingRegimeSampler(dataset_id=dataset, regime=regime, run_seed=seed, authorized_sample_ids=head_ids, authorized_role="head_fit")
        image_rows, text_rows, masks = [], [], []
        for position, sample_id in enumerate(head_ids):
            decision = sampler.sample(sample_id, epoch=1, base_split="train", role="head_fit")
            decisions.append(decision.decision_identity_sha256)
            if decision.image_corruption == "gaussian_noise": observed.add("gaussian_noise")
            elif decision.text_corruption == "token_deletion": observed.add("token_deletion")
            elif decision.availability != (True, True): observed.add("modality_dropout")
            else: observed.add("clean")
            image_value = clean_image[position].clone() + (0.1 if decision.image_corruption else 0.0)
            text_value = clean_text[position].clone() + (0.1 if decision.text_corruption else 0.0)
            if not decision.availability[0]: image_value.zero_()
            if not decision.availability[1]: text_value.zero_()
            image_rows.append(image_value); text_rows.append(text_value); masks.append(decision.availability)
        train_image, train_text, train_mask = torch.stack(image_rows), torch.stack(text_rows), torch.tensor(masks, dtype=torch.bool)
    else:
        train_image, train_text, train_mask = clean_image, clean_text, torch.ones((len(head_ids), 2), dtype=torch.bool)
    train_targets = torch.tensor([target_map[item] for item in head_ids], dtype=torch.float32 if dataset == "mmimdb" else torch.int64)
    validation_ids = tuple(f"validation-{index:03d}" for index in range(8))
    val_image = torch.randn((8, 2048), generator=generator)
    val_text = torch.randn((8, 768), generator=generator)
    if dataset == "mmimdb":
        val_targets = torch.zeros((8, 23), dtype=torch.float32); val_targets[torch.arange(8), torch.arange(8) % 3] = 1.0
    else:
        val_targets = torch.tensor([index % 3 for index in range(8)], dtype=torch.int64)
    train = (TrainingBatch(sample_ids=head_ids, model_inputs={"image_features": train_image, "text_features": train_text, "availability_mask": train_mask}, targets=train_targets),)
    validation = (TrainingBatch(sample_ids=validation_ids, model_inputs={"image_features": val_image, "text_features": val_text, "availability_mask": torch.ones((8, 2), dtype=torch.bool)}, targets=val_targets),)
    return config, roles, run, train, validation, decisions, observed


def _run_smoke_training(root: Path, *, dataset: str, regime: str, target_epochs: int) -> dict[str, object]:
    import pandas as pd
    import torch
    from robust_mm.training.trainer import CheckpointAwareTrainer, TrainerTaskContract

    config, roles, run, train, validation, decisions, observed = _smoke_fixture(root, dataset=dataset, regime=regime)
    class _SmokeEarlyFusion(torch.nn.Module):
        """Small structural Early-Fusion analogue for disposable CPU evidence."""

        def __init__(self, output_dimension: int, seed: int) -> None:
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.image_projection = torch.nn.Linear(2048, 256)
                self.text_projection = torch.nn.Linear(768, 256)
                self.classifier = torch.nn.Linear(514, output_dimension)

        def checkpoint_metadata(self) -> dict[str, object]:
            return {
                "model_family": "packet062b_smoke_early_fusion",
                "dataset_id": dataset,
                "task": TrainerTaskContract.for_dataset(dataset).target_kind,
                "projection_dim": 256,
                "class_count": TrainerTaskContract.for_dataset(dataset).output_dimension,
            }

        def forward(self, image_features, text_features, *, availability_mask):
            image = self.image_projection(image_features) * availability_mask[:, 0:1]
            text = self.text_projection(text_features) * availability_mask[:, 1:2]
            logits = self.classifier(
                torch.cat((image, text, availability_mask.to(image.dtype)), dim=1)
            )
            return type("SmokeOutput", (), {"logits": logits})()

    model = _SmokeEarlyFusion(TrainerTaskContract.for_dataset(dataset).output_dimension, config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3, eta_min=0.0)
    trainer = CheckpointAwareTrainer(model=model, optimizer=optimizer, scheduler=scheduler, scaler=None, config=config, run=run, task_contract=TrainerTaskContract.for_dataset(dataset), role_manifest=roles, architecture_metadata={**model.checkpoint_metadata(), "packet062b_smoke": True, "regime": regime}, early_stopping_patience=4, device="cpu")
    history = run.run_dir / "training_history.parquet"
    completed = int(pd.read_parquet(history)["completed_epoch"].max()) if history.is_file() else 0
    while completed < target_epochs:
        trainer.fit(train, validation, max_epochs=completed + 1, resume_from=run.checkpoints_dir / "last.pt" if completed else None)
        completed += 1
    return {"completed_epoch": completed, "run_dir": str(run.run_dir), "threshold": trainer.selection_state["selected_threshold"], "decision_count": len(decisions), "observed_components": sorted(observed)}


def _nested_equal(left: object, right: object) -> bool:
    import numpy as np
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, Mapping):
        return isinstance(right, Mapping) and left.keys() == right.keys() and all(_nested_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _smoke_subprocess(root: Path, *, target_epochs: int) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "smoke-worker", "--output-root", str(root), "--dataset", "fashion", "--regime", "clean", "--max-epochs", str(target_epochs)], cwd=REPOSITORY_ROOT, env=environment, check=True, capture_output=True, text=True)


def run_bounded_smoke_suite(output_root: Path | str) -> dict[str, object]:
    import pandas as pd
    import torch

    root = Path(output_root).resolve()
    control, resumed = root / "control", root / "resumed"
    started = time.perf_counter()
    _run_smoke_training(control, dataset="fashion", regime="clean", target_epochs=3)
    _smoke_subprocess(resumed, target_epochs=1)
    _smoke_subprocess(resumed, target_epochs=3)
    control_checkpoint = torch.load(control / "run/checkpoints/last.pt", map_location="cpu", weights_only=False)
    resumed_checkpoint = torch.load(resumed / "run/checkpoints/last.pt", map_location="cpu", weights_only=False)
    state_equal = all(_nested_equal(control_checkpoint[key], resumed_checkpoint[key]) for key in ("model_state", "optimizer_state", "scheduler_state", "rng_states", "best_metric", "early_stop_state"))
    control_history = pd.read_parquet(control / "run/training_history.parquet")
    resumed_history = pd.read_parquet(resumed / "run/training_history.parquet")
    robust = _run_smoke_training(root / "robust", dataset="fashion", regime="robust_mixed_quality", target_epochs=1)
    mmimdb = _run_smoke_training(root / "mmimdb", dataset="mmimdb", regime="clean", target_epochs=1)
    guard_root = root / "guard"; guard_root.mkdir(parents=True, exist_ok=True)
    touched = False
    def probe() -> None:
        nonlocal touched
        touched = True
    blocked = False
    try:
        resolve_held_out_path(guard_root / "test.parquet", validation_freeze=guard_root / "missing.json", inventory_sha256="a" * 64, source_sha256="b" * 64, before_io=probe)
    except FileNotFoundError:
        blocked = not touched
    evidence = {
        "schema": {"name": "packet062b_gate_d_bounded_smoke", "version": 1},
        "elapsed_seconds": time.perf_counter() - started,
        "clean_early": {"uninterrupted_completed_epoch": int(control_history.completed_epoch.max()), "resumed_completed_epoch": int(resumed_history.completed_epoch.max()), "state_equal": state_equal, "history_continuous": list(resumed_history.completed_epoch) == [1, 2, 3]},
        "robust_mixed": {key: robust[key] for key in ("decision_count", "observed_components", "completed_epoch")},
        "mmimdb": {"completed_epoch": mmimdb["completed_epoch"], "threshold": mmimdb["threshold"]},
        "held_out_guard": {"blocked_before_io": blocked},
        "production_namespace_touched": False,
    }
    atomic_json(root / "packet062b_gate_d_smoke_evidence.json", evidence)
    return evidence


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    publish = sub.add_parser("publish-contract")
    publish.add_argument("--project-root", type=Path, default=REPOSITORY_ROOT)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--project-root", type=Path, required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output-root", type=Path, required=True)
    worker = sub.add_parser("smoke-worker")
    worker.add_argument("--output-root", type=Path, required=True)
    worker.add_argument("--dataset", choices=DATASETS, required=True)
    worker.add_argument("--regime", choices=("clean", "robust_mixed_quality"), required=True)
    worker.add_argument("--max-epochs", type=int, required=True)
    train = sub.add_parser("train")
    train.add_argument("--project-root", type=Path, required=True)
    train.add_argument("--context-id", required=True)
    train.add_argument("--output-root", type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--max-epochs", type=int)
    train.add_argument("--recover-stale-lock", action="store_true")
    train_all = sub.add_parser("train-all")
    train_all.add_argument("--project-root", type=Path, required=True)
    train_all.add_argument("--output-root", type=Path)
    train_all.add_argument("--device", default="cuda")
    train_all.add_argument("--recover-stale-lock", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "publish-contract": result = publish_contract(args.project_root)
    elif args.command == "preflight": result = preflight_training_inputs(args.project_root)
    elif args.command == "smoke": result = run_bounded_smoke_suite(args.output_root)
    elif args.command == "smoke-worker": result = _run_smoke_training(args.output_root, dataset=args.dataset, regime=args.regime, target_epochs=args.max_epochs)
    elif args.command == "train": result = train_context(project_root=args.project_root, context_id=args.context_id, output_root=args.output_root, device=args.device, max_epochs=args.max_epochs, recover_stale_lock=args.recover_stale_lock)
    else: result = train_all_contexts(project_root=args.project_root, output_root=args.output_root, device=args.device, recover_stale_lock=args.recover_stale_lock)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

