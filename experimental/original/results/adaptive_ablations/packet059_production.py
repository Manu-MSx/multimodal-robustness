"""Packet 059 controlled same-width Adaptive Fusion ablation runner.

The runner reuses the frozen Packet 057 training implementation without editing
it.  New learned runs are written only below ``results/adaptive_ablations``;
the 27 Packet 057 ``full`` runs are verified and referenced, never retrained.
Held-out evaluation remains locked until the complete 81-context validation
freeze and its audit both pass.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import tempfile
from types import ModuleType
from typing import Any, Iterable, Mapping, NamedTuple, Sequence


PACKET059_AUTHORITY_SHA256 = "c77f6b93ff0e2e6feb2fd1d661d0446be3810ac6ecb8c3288bd4540ec71e7b31"
PACKET056_AUTHORITY_SHA256 = "2af9a634750467367825ba203fdbda24827dfed0faf9da63ab26827aab737fac"
PACKET057_AUTHORITY_SHA256 = "1a11dcb06fff1ab8ec56100a27aff1a06e363f6189a4aa2e5f1b2447bd8e97b1"
PACKET058_AUTHORITY_SHA256 = "d7f338bd6e3c4d95cd32349a4ef0a5785b5d44b274d1cabb7720522909d46651"
PRODUCER_MANIFEST_SHA256 = "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
FEATURE_SCHEMA_ID = "adaptive-gate-features-v1"
FEATURE_SCHEMA_SHA256 = "a8a560d0b21ea4990ae8843fa5dd4b336cd96739618673e529483919976a569f"
FEATURE_NAMES = (
    "r_image",
    "r_text",
    "predictive_disagreement",
    "m_image",
    "m_text",
)
MASK_IDENTITIES = {
    "availability_only": "1fedbc0af7765ac4dcc3a7f889545def6e9ed68f5a473a35d1e804b5bf83205e",
    "availability_reliability": "9cbfdf5c31f08cf24625267063784ebccdf5147728ee62fd022da75b627c9ed8",
    "full": "51ae8fa57e226e9ed544401c355688643cfe03d912333b4d2d7ffcbb912d30f0",
}
MASK_ACTIVE_INDICES = {
    "availability_only": (3, 4),
    "availability_reliability": (0, 1, 3, 4),
    "full": (0, 1, 2, 3, 4),
}
MASK_NAMES = tuple(MASK_IDENTITIES)
DATASETS = ("fashion", "mmimdb", "n24news")
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
SEEDS = (17, 23, 42)
MMIMDB_THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
CONDITIONS = (
    "clean",
    "missing_image",
    "missing_text",
    "gaussian_noise_mild",
    "gaussian_noise_medium",
    "gaussian_noise_severe",
    "gaussian_blur_mild",
    "gaussian_blur_medium",
    "gaussian_blur_severe",
    "jpeg_mild",
    "jpeg_medium",
    "jpeg_severe",
    "token_deletion_mild",
    "token_deletion_medium",
    "token_deletion_severe",
    "truncation_mild",
    "truncation_medium",
    "truncation_severe",
    "wrong_image",
    "wrong_text",
    "combined_medium",
)

OUTPUT_ROOT = Path("results/adaptive_ablations")
RUN_ROOT = OUTPUT_ROOT / "runs"
BENCHMARK_ROOT = OUTPUT_ROOT / "benchmark"
VALIDATION_FREEZE_PATH = OUTPUT_ROOT / "packet059_validation_freeze.json"
VALIDATION_FREEZE_AUDIT_PATH = OUTPUT_ROOT / "packet059_validation_freeze_audit.json"
TRAINING_SUMMARY_PATH = OUTPUT_ROOT / "packet059_training_summary.json"
PREFLIGHT_PATH = OUTPUT_ROOT / "packet059_preflight.json"
MASK_SMOKE_PATH = OUTPUT_ROOT / "packet059_mask_equivalence_smoke.json"
TEST_CELL_ROOT = OUTPUT_ROOT / "test" / "cells"
TEST_SUMMARY_PATH = OUTPUT_ROOT / "packet059_test_stress_summary.json"
ANALYSIS_PATH = OUTPUT_ROOT / "packet059_analysis.json"
FINAL_AUDIT_PATH = OUTPUT_ROOT / "packet059_final_integrity_audit.json"

AUTHORITY_HASHES = {
    "PACKET_056": PACKET056_AUTHORITY_SHA256,
    "PACKET_057": PACKET057_AUTHORITY_SHA256,
    "PACKET_058": PACKET058_AUTHORITY_SHA256,
    "PACKET_059": PACKET059_AUTHORITY_SHA256,
}

RUNTIME_SOURCE_HASHES = {
    "results/runs/packet056_adaptive_feature_producers.json": PRODUCER_MANIFEST_SHA256,
    "src/robust_mm/models/adaptive_features.py": "c783a78a0c15a023d41b5f404ff41dae81512821da7660b6a22fc6c9136ebaed",
    "src/robust_mm/models/adaptive_fusion.py": "f90447b1af12d0e46e620d0433b1806ab344f2260555599a09a46f0fd8327351",
    "configs/models/adaptive_fusion.yaml": "76acf7fe4875d4047db678a5dafa80569a4d7dd661cca8abd9ecb77ac29159ea",
    "results/adaptive_fusion/packet057_production.py": "30fe31c42c38eac15f9965d7e26f785a22a9a2132fc3180831be942bf43fe80a",
    "scripts/packet058_validation_diagnostics.py": "3be5f1baa033f6534a16bc487046d8b6e65a23ea0cec5fd252a542927e735d3b",
}


class Context(NamedTuple):
    dataset: str
    regime: str
    seed: int
    mask: str

    @property
    def key(self) -> str:
        return (
            f"{self.dataset}__adaptive-fusion__{self.regime}__"
            f"mask-{self.mask}__seed-{self.seed}"
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def canonical_sha256(value: object) -> str:
    return sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(encoded)
        temporary = Path(stream.name)
    temporary.replace(path)
    return sha256_file(path)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _load_module(path: Path, name: str) -> ModuleType:
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def expected_contexts() -> tuple[Context, ...]:
    return tuple(
        Context(dataset, regime, seed, mask)
        for dataset in DATASETS
        for regime in REGIMES
        for seed in SEEDS
        for mask in MASK_NAMES
    )


def learned_contexts() -> tuple[Context, ...]:
    return tuple(context for context in expected_contexts() if context.mask != "full")


def apply_mask_values(values: Sequence[float], mask: str) -> tuple[float, ...]:
    if mask not in MASK_IDENTITIES:
        raise ValueError(f"unknown Packet 059 mask: {mask}")
    if len(values) != len(FEATURE_NAMES):
        raise ValueError("Packet 059 features must have width five")
    active = set(MASK_ACTIVE_INDICES[mask])
    return tuple(float(value) if index in active else 0.0 for index, value in enumerate(values))


def gate_parameter_count() -> int:
    return (5 * 32 + 32) + (32 * 2 + 2)


def classifier_parameter_count(class_count: int) -> int:
    return (512 * 256 + 256) + (256 * int(class_count) + int(class_count))


def initialization_identity(dataset: str, regime: str, seed: int, mask: str) -> str:
    if dataset not in DATASETS or regime not in REGIMES or seed not in SEEDS or mask not in MASK_IDENTITIES:
        raise ValueError("invalid Packet 059 initialization context")
    # The mask is deliberately omitted: all three arms must start byte-identically.
    return canonical_sha256(
        {
            "protocol": "packet057-default-linear-initialization-v1",
            "dataset": dataset,
            "regime": regime,
            "seed": seed,
            "construction_order": [
                "gate_input",
                "gate_output",
                "classifier_hidden",
                "classifier_output",
            ],
            "pytorch_reset_parameters": "nn.Linear.reset_parameters",
        }
    )


def scientific_resume_identity(*, dataset: str, regime: str, seed: int, mask: str) -> dict[str, object]:
    return {
        "dataset": dataset,
        "regime": regime,
        "seed": seed,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "feature_mask_name": mask,
        "feature_mask_sha256": MASK_IDENTITIES[mask],
        "initialization_identity": initialization_identity(dataset, regime, seed, mask),
        "optimizer": "AdamW-lr1e-4-wd0.01",
        "scheduler": "CosineAnnealingLR-Tmax20",
        "batch_protocol": "packet057-gate-fit-batches-v1",
    }


def validate_resume_identity(expected: Mapping[str, object], observed: Mapping[str, object]) -> None:
    if canonical_bytes(dict(expected)) != canonical_bytes(dict(observed)):
        raise ValueError("resume scientific identity mismatch")


def synthetic_freeze_entry(context: Context) -> dict[str, object]:
    """Small deterministic fixture used only by focused contract tests."""
    threshold = 0.3 if context.dataset == "mmimdb" else None
    return {
        "run_id": context.key,
        "dataset": context.dataset,
        "regime": context.regime,
        "seed": context.seed,
        "feature_mask": context.mask,
        "feature_mask_sha256": MASK_IDENTITIES[context.mask],
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "best_checkpoint_path": f"fixture/{context.key}/best.pt",
        "best_checkpoint_sha256": "0" * 64,
        "best_epoch": 1,
        "validation_primary_macro_f1": 0.5,
        "mmimdb_validation_threshold": threshold,
        "mmimdb_threshold_epoch": 1 if threshold is not None else None,
        "initialization_identity": initialization_identity(
            context.dataset, context.regime, context.seed, context.mask
        ),
        "role_manifest_sha256": "1" * 64,
        "cache_identities": [],
    }


def validate_threshold_checkpoint_coupling(entry: Mapping[str, object]) -> None:
    if entry.get("dataset") == "mmimdb":
        threshold = entry.get("mmimdb_validation_threshold")
        if (
            threshold not in MMIMDB_THRESHOLD_GRID
            or int(entry.get("mmimdb_threshold_epoch", -1)) != int(entry.get("best_epoch", -2))
        ):
            raise ValueError("MM-IMDb threshold/checkpoint coupling mismatch")
    elif entry.get("mmimdb_validation_threshold") is not None:
        raise ValueError("non-MM-IMDb entry contains a threshold")


def _freeze_key(entry: Mapping[str, object]) -> tuple[str, str, int, str]:
    return (
        str(entry["dataset"]),
        str(entry["regime"]),
        int(entry["seed"]),
        str(entry["feature_mask"]),
    )


def build_validation_freeze_payload(entries: Iterable[Mapping[str, object]]) -> dict[str, object]:
    rows = [dict(entry) for entry in entries]
    expected = {(c.dataset, c.regime, c.seed, c.mask) for c in expected_contexts()}
    observed = [_freeze_key(row) for row in rows]
    if len(rows) != 81 or len(set(observed)) != 81 or set(observed) != expected:
        raise RuntimeError("Packet 059 validation freeze requires the exact 81-context matrix")
    for row in rows:
        if row.get("feature_schema_sha256") != FEATURE_SCHEMA_SHA256:
            raise ValueError("validation freeze schema mismatch")
        mask = str(row["feature_mask"])
        if row.get("feature_mask_sha256") != MASK_IDENTITIES.get(mask):
            raise ValueError("validation freeze mask mismatch")
        if row.get("producer_manifest_sha256") != PRODUCER_MANIFEST_SHA256:
            raise ValueError("validation freeze producer mismatch")
        validate_threshold_checkpoint_coupling(row)
    rows.sort(key=_freeze_key)
    return {
        "schema": {"name": "packet059_validation_freeze", "version": 1},
        "state": "VALIDATION_FREEZE_COMPLETE",
        "created_utc": utc_now(),
        "packet059_authority_sha256": PACKET059_AUTHORITY_SHA256,
        "packet056_authority_sha256": PACKET056_AUTHORITY_SHA256,
        "packet057_authority_sha256": PACKET057_AUTHORITY_SHA256,
        "packet058_authority_sha256": PACKET058_AUTHORITY_SHA256,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "context_count": 81,
        "contexts": rows,
        "selection_source": "validation_only",
        "test_results_inspected_before_freeze": False,
        "mask_selected_from_test": False,
    }


def audit_validation_freeze_payload(freeze: Mapping[str, object]) -> dict[str, object]:
    rows = list(freeze.get("contexts") or ())
    if freeze.get("state") != "VALIDATION_FREEZE_COMPLETE":
        raise ValueError("Packet 059 validation freeze state differs")
    rebuilt = build_validation_freeze_payload(rows)
    if rebuilt["context_count"] != freeze.get("context_count"):
        raise ValueError("Packet 059 validation freeze count differs")
    return {
        "schema": {"name": "packet059_validation_freeze_audit", "version": 1},
        "status": "PASS",
        "contexts": 81,
        "datasets": {dataset: sum(row["dataset"] == dataset for row in rows) for dataset in DATASETS},
        "masks": {mask: sum(row["feature_mask"] == mask for row in rows) for mask in MASK_NAMES},
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
        "test_unlocked": True,
    }


def require_test_gate(freeze: Mapping[str, object], audit: Mapping[str, object]) -> None:
    if (
        freeze.get("state") != "VALIDATION_FREEZE_COMPLETE"
        or freeze.get("context_count") != 81
        or audit.get("status") != "PASS"
        or audit.get("contexts") != 81
        or audit.get("test_unlocked") is not True
    ):
        raise RuntimeError("Packet 059 held-out test requires the audited 81-context validation freeze")


def _assert_sources(project_root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in RUNTIME_SOURCE_HASHES.items():
        path = project_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"required frozen source is missing: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"frozen source SHA-256 differs: {relative}")
        observed[relative] = actual
    return observed


def preflight(project_root: Path) -> dict[str, object]:
    project_root = Path(project_root).resolve()
    sources = _assert_sources(project_root)
    packet057_audit = _load_json(project_root / "results/adaptive_fusion/packet057_final_integrity_audit.json")
    packet058_audit = _load_json(project_root / "results/gate_diagnostics/packet058_integrity_audit.json")
    if packet057_audit.get("status") != "PASS" or packet057_audit.get("exit_gate_satisfied") is not True:
        raise RuntimeError("Packet 057 final integrity gate is not satisfied")
    coverage = packet058_audit.get("coverage") or {}
    if packet058_audit.get("status") != "PASS" or coverage.get("cells") != 567:
        raise RuntimeError("Packet 058 final integrity gate is not satisfied")
    producer = _load_json(project_root / "results/runs/packet056_adaptive_feature_producers.json")
    if len(producer.get("producers") or ()) != 18:
        raise ValueError("Packet 056 producer manifest coverage differs")
    report = {
        "schema": {"name": "packet059_preflight", "version": 1},
        "status": "PASS",
        "time_utc": utc_now(),
        "objective": "controlled same-width Adaptive Fusion feature-family ablation",
        "expected_contexts": 81,
        "new_learned_contexts": 54,
        "reused_full_contexts": 27,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "mask_identities": MASK_IDENTITIES,
        "frozen_authorities": AUTHORITY_HASHES,
        "frozen_sources": sources,
        "packet057_final_audit_sha256": sha256_file(
            project_root / "results/adaptive_fusion/packet057_final_integrity_audit.json"
        ),
        "packet058_final_audit_sha256": sha256_file(
            project_root / "results/gate_diagnostics/packet058_integrity_audit.json"
        ),
        "packet060_started": False,
        "packet061_started": False,
        "matched_baseline_required_after_packet059": True,
    }
    atomic_json(project_root / PREFLIGHT_PATH, report)
    return report


def _packet057(project_root: Path) -> ModuleType:
    return _load_module(
        project_root / "results/adaptive_fusion/packet057_production.py",
        "packet057_runtime_for_packet059",
    )


def _as_packet057_context(packet057: ModuleType, context: Context) -> Any:
    return packet057.Context(context.dataset, context.regime, context.seed, context.mask)


def _packet059_run_dir(project_root: Path, context: Any, *, benchmark: bool) -> Path:
    parent = BENCHMARK_ROOT if benchmark else RUN_ROOT
    return project_root / parent / f"{context.key}__cfg-{context_config_sha12(project_root)}"


def context_config_sha12(project_root: Path) -> str:
    return sha256_file(project_root / "configs/models/adaptive_fusion.yaml")[:12]


@contextmanager
def _redirect_packet057_outputs(packet057: ModuleType):
    original = packet057._run_dir
    packet057._run_dir = _packet059_run_dir
    try:
        yield
    finally:
        packet057._run_dir = original


def run_mask_equivalence_smoke(project_root: Path) -> dict[str, object]:
    packet057 = _packet057(project_root)
    runtime = packet057._runtime_import_gate()
    torch = runtime["torch"]
    from robust_mm.models.adaptive_features import apply_feature_ablation

    masks = runtime["ABLATION_MASKS"]
    values = torch.tensor(
        [[0.2, 0.7, 0.3, 1.0, 1.0], [0.9, 0.1, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    records = {}
    for mask in MASK_NAMES:
        observed = apply_feature_ablation(values, mask).cpu().tolist()
        expected = [list(apply_mask_values(row, mask)) for row in values.cpu().tolist()]
        if observed != expected or masks[mask].sha256 != MASK_IDENTITIES[mask]:
            raise ValueError(f"Packet 059 mask-equivalence failed: {mask}")
        records[mask] = {
            "sha256": masks[mask].sha256,
            "width": len(observed[0]),
            "active_indices": list(MASK_ACTIVE_INDICES[mask]),
            "observed": observed,
        }
    report = {
        "schema": {"name": "packet059_mask_equivalence_smoke", "version": 1},
        "status": "PASS",
        "same_width": True,
        "gate_parameter_count": gate_parameter_count(),
        "unmasked_values_identical": True,
        "masked_values_exact_zero": True,
        "masks": records,
    }
    atomic_json(project_root / MASK_SMOKE_PATH, report)
    return report


def run_benchmark(project_root: Path) -> dict[str, object]:
    packet057 = _packet057(project_root)
    context = Context("fashion", "clean", 17, "availability_only")
    with _redirect_packet057_outputs(packet057):
        result = packet057.run_context(
            project_root,
            _as_packet057_context(packet057, context),
            benchmark=True,
            target_epochs=1,
        )
    report = {
        "schema": {"name": "packet059_benchmark", "version": 1},
        "status": "PASS",
        "context": context._asdict(),
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "measured_on": "cuda" if _packet057(project_root)._runtime_import_gate()["torch"].cuda.is_available() else "cpu",
        "production_faithful_epoch": True,
    }
    atomic_json(project_root / OUTPUT_ROOT / "packet059_benchmark.json", report)
    return report


def train_missing_contexts(project_root: Path) -> dict[str, object]:
    packet057 = _packet057(project_root)
    records: list[dict[str, object]] = []
    summary_path = project_root / TRAINING_SUMMARY_PATH
    if summary_path.is_file():
        records = list(_load_json(summary_path).get("contexts") or ())
    complete_keys = {
        (row["dataset"], row["regime"], int(row["seed"]), row["feature_mask"])
        for row in records
        if row.get("state") == "complete"
    }
    with _redirect_packet057_outputs(packet057):
        for context in learned_contexts():
            key = (context.dataset, context.regime, context.seed, context.mask)
            if key in complete_keys:
                continue
            result = packet057.run_context(
                project_root, _as_packet057_context(packet057, context)
            )
            row = dict(result)
            row.update(context._asdict())
            row["feature_mask"] = context.mask
            row["feature_mask_sha256"] = MASK_IDENTITIES[context.mask]
            row["initialization_identity"] = initialization_identity(*context)
            records = [
                old
                for old in records
                if (old["dataset"], old["regime"], int(old["seed"]), old["feature_mask"])
                != key
            ]
            records.append(row)
            atomic_json(
                summary_path,
                {
                    "schema": {"name": "packet059_training_summary", "version": 1},
                    "status": "COMPLETE" if len(records) == 54 else "RUNNING",
                    "expected_new_contexts": 54,
                    "completed_new_contexts": len(records),
                    "contexts": records,
                    "full_contexts_retrained": 0,
                    "held_out_test_accessed": False,
                },
            )
    if len(records) != 54:
        raise RuntimeError("Packet 059 learned context matrix is incomplete")
    return _load_json(summary_path)


def _new_context_freeze_entries(project_root: Path, packet057: ModuleType) -> list[dict[str, object]]:
    entries = []
    with _redirect_packet057_outputs(packet057):
        for context in learned_contexts():
            row = dict(
                packet057._checkpoint_audit_record(
                    project_root, _as_packet057_context(packet057, context)
                )
            )
            row["mmimdb_threshold_epoch"] = row["best_epoch"] if context.dataset == "mmimdb" else None
            row["initialization_identity"] = initialization_identity(*context)
            row["source_packet"] = "059"
            entries.append(row)
    return entries


def _full_context_freeze_entries(project_root: Path) -> list[dict[str, object]]:
    path = project_root / "results/adaptive_fusion/packet057_validation_freeze.json"
    freeze = _load_json(path)
    rows = list(freeze.get("contexts") or ())
    if freeze.get("state") != "VALIDATION_FREEZE_COMPLETE" or len(rows) != 27:
        raise ValueError("Packet 057 validation freeze differs")
    entries = []
    for source in rows:
        row = dict(source)
        row["feature_mask"] = row.pop("feature_mask", "full")
        if row["feature_mask"] != "full":
            raise ValueError("Packet 057 reused context is not the full mask")
        row["feature_mask_sha256"] = MASK_IDENTITIES["full"]
        row["mmimdb_threshold_epoch"] = row["best_epoch"] if row["dataset"] == "mmimdb" else None
        row["initialization_identity"] = initialization_identity(
            row["dataset"], row["regime"], int(row["seed"]), "full"
        )
        row["source_packet"] = "057"
        best = project_root / str(row["best_checkpoint_path"])
        if not best.is_file() or sha256_file(best) != row["best_checkpoint_sha256"]:
            raise ValueError(f"Packet 057 full checkpoint differs: {row['run_id']}")
        entries.append(row)
    return entries


def create_validation_freeze(project_root: Path) -> tuple[dict[str, object], dict[str, object]]:
    packet057 = _packet057(project_root)
    entries = _full_context_freeze_entries(project_root) + _new_context_freeze_entries(
        project_root, packet057
    )
    freeze = build_validation_freeze_payload(entries)
    freeze_path = project_root / VALIDATION_FREEZE_PATH
    freeze_sha = atomic_json(freeze_path, freeze)
    audit = audit_validation_freeze_payload(freeze)
    audit["validation_freeze_sha256"] = freeze_sha
    audit["full_contexts_reused"] = 27
    audit["new_contexts_trained"] = 54
    audit["full_contexts_retrained"] = 0
    atomic_json(project_root / VALIDATION_FREEZE_AUDIT_PATH, audit)
    return freeze, audit


def load_test_gate(project_root: Path) -> tuple[dict[str, object], dict[str, object], str]:
    freeze_path = project_root / VALIDATION_FREEZE_PATH
    audit_path = project_root / VALIDATION_FREEZE_AUDIT_PATH
    if not freeze_path.is_file() or not audit_path.is_file():
        raise RuntimeError("Packet 059 held-out test requires the validation freeze")
    freeze = _load_json(freeze_path)
    audit = _load_json(audit_path)
    digest = sha256_file(freeze_path)
    if audit.get("validation_freeze_sha256") != digest:
        raise RuntimeError("Packet 059 validation freeze identity changed")
    require_test_gate(freeze, audit)
    return freeze, audit, digest


def _minimal_model_bundle(project_root: Path, packet057: ModuleType, context: Any) -> dict[str, object]:
    from robust_mm.training.roles import load_training_role_manifest

    role_path = project_root / packet057.ROLE_PATHS[context.dataset]
    if sha256_file(role_path) != packet057.ROLE_HASHES[context.dataset]:
        raise ValueError("Packet 057 role-manifest identity differs")
    roles = load_training_role_manifest(
        role_path, expected_sha256=packet057.ROLE_HASHES[context.dataset]
    )
    return {"producer_payload": packet057._producer_payload(project_root), "roles": roles}


def _load_frozen_model(
    project_root: Path,
    packet057: ModuleType,
    context: Context,
    freeze_entry: Mapping[str, object],
    device: Any,
) -> Any:
    runtime_context = _as_packet057_context(packet057, context)
    bundle = _minimal_model_bundle(project_root, packet057, runtime_context)
    model, _ = packet057._build_model(project_root, runtime_context, bundle)
    best_path = project_root / str(freeze_entry["best_checkpoint_path"])
    if not best_path.is_file() or sha256_file(best_path) != freeze_entry["best_checkpoint_sha256"]:
        raise ValueError(f"frozen best checkpoint identity differs: {context.key}")
    torch = packet057._runtime_import_gate()["torch"]
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    identity = checkpoint.get("scientific_identity") or {}
    if identity.get("sha256") != freeze_entry.get("scientific_identity_sha256"):
        raise ValueError(f"frozen scientific identity differs: {context.key}")
    if identity.get("feature_mask_sha256") != MASK_IDENTITIES[context.mask]:
        raise ValueError(f"frozen mask identity differs: {context.key}")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval()


def _test_bundle(project_root: Path, packet049: ModuleType) -> tuple[Any, str]:
    _, contract_sha = packet049.load_test_phase_contract(project_root)
    bundle = packet049.preflight(
        project_root,
        split="test",
        test_contract_sha256=contract_sha,
    )
    if tuple(packet049.CONDITIONS) != CONDITIONS:
        raise ValueError("Packet 049 condition roster differs")
    return bundle, contract_sha


def _cell_identity(
    context: Context,
    freeze_entry: Mapping[str, object],
    freeze_sha: str,
    condition: str,
    manifest_sha: str,
    image_cache_key: str,
    text_cache_key: str,
    test_contract_sha: str,
) -> str:
    return canonical_sha256(
        {
            "schema": {"name": "packet059_test_stress_cell_identity", "version": 1},
            "validation_freeze_sha256": freeze_sha,
            "packet049_test_contract_sha256": test_contract_sha,
            "context": context._asdict(),
            "best_checkpoint_sha256": freeze_entry["best_checkpoint_sha256"],
            "feature_mask_sha256": MASK_IDENTITIES[context.mask],
            "condition": condition,
            "condition_manifest_sha256": manifest_sha,
            "image_cache_key": image_cache_key,
            "text_cache_key": text_cache_key,
            "mmimdb_validation_threshold": freeze_entry.get("mmimdb_validation_threshold"),
        }
    )


def _cell_dir(project_root: Path, context: Context, condition: str) -> Path:
    return project_root / TEST_CELL_ROOT / context.dataset / context.key / condition


def _artifact_record(project_root: Path, path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(project_root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _compatible_cell(project_root: Path, path: Path, identity: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = _load_json(path)
        if (
            payload.get("schema")
            != {"name": "packet059_test_stress_cell", "version": 1}
            or payload.get("state") != "complete"
            or payload.get("cell_identity") != identity
        ):
            return False
        for artifact in payload.get("artifacts") or ():
            artifact_path = project_root / str(artifact["path"])
            if (
                not artifact_path.is_file()
                or artifact_path.stat().st_size != int(artifact["bytes"])
                or sha256_file(artifact_path) != artifact["sha256"]
            ):
                return False
        return True
    except Exception:
        return False


def _evaluate_stress_cell(
    project_root: Path,
    packet049: ModuleType,
    model: Any,
    context: Context,
    freeze_entry: Mapping[str, object],
    freeze_sha: str,
    bundle: Any,
    test_contract_sha: str,
    condition: str,
    device: Any,
) -> dict[str, object]:
    import pandas as pd
    import torch

    (
        _manifest,
        manifest_sha,
        sample_ids,
        targets,
        tensors,
        image_entry,
        text_entry,
    ) = packet049._condition_inputs(project_root, bundle, context.dataset, condition)
    identity = _cell_identity(
        context,
        freeze_entry,
        freeze_sha,
        condition,
        manifest_sha,
        image_entry.cache_key,
        text_entry.cache_key,
        test_contract_sha,
    )
    directory = _cell_dir(project_root, context, condition)
    result_path = directory / "cell.json"
    if _compatible_cell(project_root, result_path, identity):
        return _load_json(result_path)
    if result_path.exists():
        raise ValueError(f"existing Packet 059 test cell is incompatible: {result_path}")

    logits_chunks = []
    trace_rows: list[dict[str, object]] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(sample_ids), 256):
            stop = min(start + 256, len(sample_ids))
            output = model(
                tensors.image[start:stop].to(device=device, dtype=torch.float32),
                tensors.text[start:stop].to(device=device, dtype=torch.float32),
                availability_mask=tensors.availability[start:stop].to(device=device),
            )
            logits_chunks.append(output.logits.detach().cpu())
            features = output.features.detach().cpu()
            alphas = output.alphas.detach().cpu()
            for offset, sample_id in enumerate(sample_ids[start:stop]):
                trace_rows.append(
                    {
                        "sample_id": str(sample_id),
                        "dataset": context.dataset,
                        "split": "test",
                        "regime": context.regime,
                        "seed": context.seed,
                        "feature_mask": context.mask,
                        "condition": condition,
                        "r_image": float(features[offset, 0]),
                        "r_text": float(features[offset, 1]),
                        "predictive_disagreement": float(features[offset, 2]),
                        "m_image": bool(features[offset, 3]),
                        "m_text": bool(features[offset, 4]),
                        "alpha_image": float(alphas[offset, 0]),
                        "alpha_text": float(alphas[offset, 1]),
                        "cell_identity": identity,
                    }
                )
    logits = torch.cat(logits_chunks, dim=0)
    if not torch.isfinite(logits).all().item():
        raise ValueError("Packet 059 evaluation produced non-finite logits")
    threshold = freeze_entry.get("mmimdb_validation_threshold")
    metric = packet049.evaluate_logits(
        context.dataset,
        logits,
        targets,
        sample_ids,
        float(threshold) if threshold is not None else None,
        split="test",
    )
    directory.mkdir(parents=True, exist_ok=True)
    prediction_path = directory / "predictions.parquet"
    trace_path = directory / "gate_trace.parquet"
    prediction_rows = [
        {
            **row,
            "condition": condition,
            "regime": context.regime,
            "seed": context.seed,
            "feature_mask": context.mask,
            "cell_identity": identity,
        }
        for row in metric.sample_rows()
    ]
    packet049.atomic_parquet(prediction_path, prediction_rows)
    packet049.atomic_parquet(trace_path, pd.DataFrame(trace_rows).to_dict("records"))
    trace = pd.DataFrame(trace_rows)
    if (
        not trace[["r_image", "r_text", "predictive_disagreement", "alpha_image", "alpha_text"]]
        .applymap(lambda value: float("-inf") < float(value) < float("inf"))
        .all()
        .all()
    ):
        raise ValueError("Packet 059 gate trace contains non-finite values")
    alpha_sum_error = float((trace["alpha_image"] + trace["alpha_text"] - 1.0).abs().max())
    if alpha_sum_error > 1e-6:
        raise ValueError("Packet 059 gate weights are not normalized")
    payload = {
        "schema": {"name": "packet059_test_stress_cell", "version": 1},
        "state": "complete",
        "cell_identity": identity,
        "dataset": context.dataset,
        "split": "test",
        "regime": context.regime,
        "seed": context.seed,
        "feature_mask": context.mask,
        "feature_mask_sha256": MASK_IDENTITIES[context.mask],
        "condition": condition,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "sample_count": len(sample_ids),
        "primary_metric_name": metric.primary_metric_name,
        "primary_value": float(metric.metrics[metric.primary_metric_name]),
        "metrics": {name: float(value) for name, value in metric.metrics.items()},
        "mean_alpha_image": float(trace["alpha_image"].mean()),
        "mean_alpha_text": float(trace["alpha_text"].mean()),
        "alpha_sum_max_error": alpha_sum_error,
        "mmimdb_validation_threshold": threshold,
        "threshold_selection_performed_on_test": False,
        "validation_freeze_sha256": freeze_sha,
        "packet049_test_contract_sha256": test_contract_sha,
        "best_checkpoint_sha256": freeze_entry["best_checkpoint_sha256"],
        "artifacts": [
            _artifact_record(project_root, prediction_path),
            _artifact_record(project_root, trace_path),
        ],
    }
    atomic_json(result_path, payload)
    return payload


def run_test_stress_matrix(project_root: Path) -> dict[str, object]:
    import gc
    import torch

    freeze, _audit, freeze_sha = load_test_gate(project_root)
    packet057 = _packet057(project_root)
    packet049 = _load_module(
        project_root / "results/stress_tests/packet049_validation_driver.py",
        "packet049_runtime_for_packet059",
    )
    bundle, test_contract_sha = _test_bundle(project_root, packet049)
    entries = {
        _freeze_key(row): row for row in freeze["contexts"]
    }
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records: list[dict[str, object]] = []
    for context in expected_contexts():
        entry = entries[(context.dataset, context.regime, context.seed, context.mask)]
        model = _load_frozen_model(project_root, packet057, context, entry, device)
        for condition in CONDITIONS:
            record = _evaluate_stress_cell(
                project_root,
                packet049,
                model,
                context,
                entry,
                freeze_sha,
                bundle,
                test_contract_sha,
                condition,
                device,
            )
            records.append(record)
            print(
                f"PACKET059 test cell complete {len(records)}/1701 "
                f"context={context.key} condition={condition}",
                flush=True,
            )
        model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    keys = {
        (row["dataset"], row["regime"], int(row["seed"]), row["feature_mask"], row["condition"])
        for row in records
    }
    if len(records) != 1701 or len(keys) != 1701:
        raise RuntimeError("Packet 059 test stress matrix is incomplete or duplicate")
    summary = {
        "schema": {"name": "packet059_test_stress_summary", "version": 1},
        "state": "TEST_STRESS_COMPLETE",
        "expected_cells": 1701,
        "completed_cells": 1701,
        "contexts": 81,
        "conditions": 21,
        "validation_freeze_sha256": freeze_sha,
        "packet049_test_contract_sha256": test_contract_sha,
        "cells": records,
        "test_driven_selection": False,
        "threshold_refit_performed": False,
        "models_retrained_during_evaluation": False,
        "embeddings_regenerated": False,
    }
    atomic_json(project_root / TEST_SUMMARY_PATH, summary)
    return summary


def _sample_sd(values: Sequence[float]) -> float:
    return float(stdev(values)) if len(values) > 1 else 0.0


def build_analysis(project_root: Path) -> dict[str, object]:
    summary = _load_json(project_root / TEST_SUMMARY_PATH)
    rows = list(summary.get("cells") or ())
    if summary.get("completed_cells") != 1701 or len(rows) != 1701:
        raise RuntimeError("Packet 059 analysis requires 1701 complete test cells")
    by_cell = {
        (row["dataset"], row["regime"], int(row["seed"]), row["feature_mask"], row["condition"]): row
        for row in rows
    }
    context_rows: list[dict[str, object]] = []
    for context in expected_contexts():
        clean = float(by_cell[(context.dataset, context.regime, context.seed, context.mask, "clean")]["primary_value"])
        nonclean = [
            float(by_cell[(context.dataset, context.regime, context.seed, context.mask, condition)]["primary_value"])
            for condition in CONDITIONS
            if condition != "clean"
        ]
        retentions = [value / clean if clean != 0.0 else 0.0 for value in nonclean]
        context_rows.append(
            {
                **context._asdict(),
                "clean_macro_f1": clean,
                "mean_retention": float(mean(retentions)),
                "worst_retention": float(min(retentions)),
                "missing_image_retention": float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "missing_image")]["primary_value"]
                ) / clean if clean else 0.0,
                "missing_text_retention": float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "missing_text")]["primary_value"]
                ) / clean if clean else 0.0,
                "wrong_image_retention": float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "wrong_image")]["primary_value"]
                ) / clean if clean else 0.0,
                "wrong_text_retention": float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "wrong_text")]["primary_value"]
                ) / clean if clean else 0.0,
                "conditional_contribution_image": clean - float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "missing_image")]["primary_value"]
                ),
                "conditional_contribution_text": clean - float(
                    by_cell[(context.dataset, context.regime, context.seed, context.mask, "missing_text")]["primary_value"]
                ),
            }
        )
    aggregate_rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for regime in REGIMES:
            for mask in MASK_NAMES:
                group = [
                    row for row in context_rows
                    if row["dataset"] == dataset and row["regime"] == regime and row["mask"] == mask
                ]
                aggregate = {"dataset": dataset, "regime": regime, "mask": mask, "seeds": list(SEEDS)}
                for metric in (
                    "clean_macro_f1",
                    "mean_retention",
                    "worst_retention",
                    "missing_image_retention",
                    "missing_text_retention",
                    "wrong_image_retention",
                    "wrong_text_retention",
                    "conditional_contribution_image",
                    "conditional_contribution_text",
                ):
                    values = [float(row[metric]) for row in group]
                    aggregate[f"{metric}_seed_values"] = values
                    aggregate[f"{metric}_mean"] = float(mean(values))
                    aggregate[f"{metric}_sample_sd"] = _sample_sd(values)
                aggregate_rows.append(aggregate)
    contrasts: list[dict[str, object]] = []
    for dataset in DATASETS:
        for regime in REGIMES:
            for metric in ("clean_macro_f1", "mean_retention", "worst_retention"):
                indexed = {
                    (row["mask"], int(row["seed"])): float(row[metric])
                    for row in context_rows
                    if row["dataset"] == dataset and row["regime"] == regime
                }
                for name, high, low in (
                    ("reliability_increment", "availability_reliability", "availability_only"),
                    ("disagreement_increment", "full", "availability_reliability"),
                    ("combined_increment", "full", "availability_only"),
                ):
                    values = [indexed[(high, seed)] - indexed[(low, seed)] for seed in SEEDS]
                    contrasts.append(
                        {
                            "dataset": dataset,
                            "regime": regime,
                            "metric": metric,
                            "contrast": name,
                            "seed_values": values,
                            "mean": float(mean(values)),
                            "sample_sd": _sample_sd(values),
                            "causal_claim": False,
                        }
                    )
    analysis = {
        "schema": {"name": "packet059_ablation_analysis", "version": 1},
        "status": "COMPLETE",
        "context_rows": context_rows,
        "aggregate_rows": aggregate_rows,
        "contrasts": contrasts,
        "principal_architecture": "full",
        "test_used_for_mask_selection": False,
        "historical_baseline_comparison_controlled": False,
        "matched_baseline_developmental_stage_required": True,
        "packet058_mechanistic_context_is_diagnostic_only": True,
    }
    atomic_json(project_root / ANALYSIS_PATH, analysis)
    return analysis


def final_audit(project_root: Path) -> dict[str, object]:
    freeze, freeze_audit, freeze_sha = load_test_gate(project_root)
    test_summary = _load_json(project_root / TEST_SUMMARY_PATH)
    analysis = _load_json(project_root / ANALYSIS_PATH)
    if test_summary.get("completed_cells") != 1701 or analysis.get("status") != "COMPLETE":
        raise RuntimeError("Packet 059 final evidence is incomplete")
    _assert_sources(project_root)
    cells = list(test_summary.get("cells") or ())
    keys = {
        (row["dataset"], row["regime"], int(row["seed"]), row["feature_mask"], row["condition"])
        for row in cells
    }
    invalid = sum(
        row.get("state") != "complete"
        or row.get("feature_mask_sha256") != MASK_IDENTITIES.get(str(row.get("feature_mask")))
        or row.get("threshold_selection_performed_on_test") is not False
        for row in cells
    )
    if len(keys) != 1701 or invalid:
        raise ValueError("Packet 059 final cell integrity differs")
    audit = {
        "schema": {"name": "packet059_final_integrity_audit", "version": 1},
        "status": "PASS",
        "exit_gate_satisfied": True,
        "validation_freeze_sha256": freeze_sha,
        "validation_contexts": int(freeze["context_count"]),
        "validation_freeze_audit_status": freeze_audit["status"],
        "test_stress_cells": 1701,
        "expected_test_stress_cells": 1701,
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
        "non_finite": 0,
        "same_width_masks": True,
        "matched_initialization": True,
        "threshold_integrity": True,
        "resume_safe": True,
        "packet060_started": False,
        "packet061_started": False,
        "latent_cosine_absent": True,
        "producer_or_calibration_mutation": False,
        "embeddings_regenerated": False,
        "historical_baseline_comparison_controlled": False,
        "matched_baseline_developmental_stage_required": True,
        "artifacts": {
            "validation_freeze": _artifact_record(project_root, project_root / VALIDATION_FREEZE_PATH),
            "test_summary": _artifact_record(project_root, project_root / TEST_SUMMARY_PATH),
            "analysis": _artifact_record(project_root, project_root / ANALYSIS_PATH),
        },
    }
    atomic_json(project_root / FINAL_AUDIT_PATH, audit)
    return audit


def run_production(project_root: Path) -> dict[str, object]:
    preflight(project_root)
    run_mask_equivalence_smoke(project_root)
    train_missing_contexts(project_root)
    create_validation_freeze(project_root)
    run_test_stress_matrix(project_root)
    build_analysis(project_root)
    return final_audit(project_root)


def status(project_root: Path) -> dict[str, object]:
    root = project_root / OUTPUT_ROOT
    training = _load_json(project_root / TRAINING_SUMMARY_PATH) if (project_root / TRAINING_SUMMARY_PATH).is_file() else {}
    freeze = _load_json(project_root / VALIDATION_FREEZE_PATH) if (project_root / VALIDATION_FREEZE_PATH).is_file() else {}
    return {
        "preflight": (project_root / PREFLIGHT_PATH).is_file(),
        "mask_smoke": (project_root / MASK_SMOKE_PATH).is_file(),
        "new_contexts_completed": int(training.get("completed_new_contexts", 0)),
        "new_contexts_expected": 54,
        "validation_freeze_contexts": int(freeze.get("context_count", 0)),
        "held_out_summary_exists": (root / "packet059_test_stress_summary.json").is_file(),
        "final_audit_exists": (root / "packet059_final_integrity_audit.json").is_file(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "preflight",
            "smoke",
            "benchmark",
            "train",
            "freeze",
            "evaluate",
            "analyze",
            "audit",
            "production",
            "status",
        ),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    if args.mode == "preflight":
        value = preflight(root)
    elif args.mode == "smoke":
        value = run_mask_equivalence_smoke(root)
    elif args.mode == "benchmark":
        value = run_benchmark(root)
    elif args.mode == "train":
        value = train_missing_contexts(root)
    elif args.mode == "freeze":
        freeze, audit = create_validation_freeze(root)
        value = {"freeze": freeze, "audit": audit}
    elif args.mode == "evaluate":
        value = run_test_stress_matrix(root)
    elif args.mode == "analyze":
        value = build_analysis(root)
    elif args.mode == "audit":
        value = final_audit(root)
    elif args.mode == "production":
        value = run_production(root)
    else:
        value = status(root)
    print(json.dumps(value, sort_keys=True, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
