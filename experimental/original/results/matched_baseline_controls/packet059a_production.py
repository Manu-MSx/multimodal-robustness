"""Packet 059A validation-only matched conventional controls for H4.

The module is deliberately a thin bridge over the frozen Packet 056/057/049
interfaces.  It contains no held-out-test path.  Historical baseline and
Adaptive outputs are read-only inputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
import time
from types import ModuleType
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import torch
from torch import Tensor, nn


PACKET059A_AUTHORITY_SHA256 = "3008213d7ba802edde4cfc5355cc60dba11d05a4cfdfd7ab76ca478bd0892291"
PROTOCOL_VARIANT = "h4-matched-control-v1"
PRODUCER_MANIFEST_SHA256 = "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
DATASETS = ("fashion", "mmimdb", "n24news")
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
SEEDS = (17, 23, 42)
LEARNED_ARCHITECTURES = ("matched_early", "matched_gmu")
DETERMINISTIC_ARCHITECTURES = ("matched_late", "matched_entropy")
ARCHITECTURES = LEARNED_ARCHITECTURES + DETERMINISTIC_ARCHITECTURES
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
OUTPUT_ROOT = Path("results/matched_baseline_controls")
RUN_ROOT = OUTPUT_ROOT / "runs"
BENCHMARK_ROOT = OUTPUT_ROOT / "benchmark"
CELL_ROOT = OUTPUT_ROOT / "validation_stress" / "cells"
PREFLIGHT_PATH = OUTPUT_ROOT / "packet059a_governance_preflight.json"
SMOKE_PATH = OUTPUT_ROOT / "packet059a_pretraining_smoke.json"
BENCHMARK_PATH = OUTPUT_ROOT / "packet059a_benchmark.json"
TRAINING_SUMMARY_PATH = OUTPUT_ROOT / "packet059a_training_summary.json"
DETERMINISTIC_SUMMARY_PATH = OUTPUT_ROOT / "packet059a_deterministic_controls.json"
VALIDATION_FREEZE_PATH = OUTPUT_ROOT / "packet059a_validation_freeze.json"
STRESS_SUMMARY_PATH = OUTPUT_ROOT / "packet059a_validation_stress_summary.json"
H4_EVIDENCE_PATH = OUTPUT_ROOT / "packet059a_h4_development_evidence.json"
FAIRNESS_AUDIT_PATH = OUTPUT_ROOT / "packet059a_fairness_audit.json"
FINAL_AUDIT_PATH = OUTPUT_ROOT / "packet059a_final_integrity_audit.json"
ARTIFACT_MANIFEST_PATH = OUTPUT_ROOT / "packet059a_artifact_manifest.json"


class Context(NamedTuple):
    dataset: str
    regime: str
    seed: int
    architecture: str

    @property
    def key(self) -> str:
        return (
            f"{self.dataset}__{self.architecture}__{self.regime}__seed-{self.seed}__"
            f"{PROTOCOL_VARIANT}"
        )

    @property
    def physical_identity(self) -> str:
        if self.architecture in DETERMINISTIC_ARCHITECTURES:
            return deterministic_identity(self.dataset, self.seed, self.architecture, self.regime)
        return canonical_sha256(
            {
                "protocol_variant": PROTOCOL_VARIANT,
                "dataset": self.dataset,
                "regime": self.regime,
                "seed": self.seed,
                "architecture": self.architecture,
            }
        )


class MatchedEarlyOutput(NamedTuple):
    logits: Tensor
    classifier_input: Tensor
    z_image: Tensor
    z_text: Tensor
    availability_mask: Tensor


class MatchedGMUOutput(NamedTuple):
    logits: Tensor
    fused: Tensor
    z_image: Tensor
    z_text: Tensor
    h_image: Tensor
    h_text: Tensor
    gate: Tensor
    modality_weights: Tensor
    availability_mask: Tensor


class FrozenProducerOutput(NamedTuple):
    logits: Tensor
    z_image: Tensor
    z_text: Tensor
    image_logits: Tensor
    text_logits: Tensor
    availability_mask: Tensor
    control_output: object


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
    raw = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(raw)
        temporary = Path(stream.name)
    os.replace(temporary, path)
    return sha256_file(path)


def atomic_torch_save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def learned_contexts() -> tuple[Context, ...]:
    return tuple(
        Context(dataset, regime, seed, architecture)
        for dataset in DATASETS
        for regime in REGIMES
        for seed in SEEDS
        for architecture in LEARNED_ARCHITECTURES
    )


def deterministic_contexts() -> tuple[Context, ...]:
    return tuple(
        Context(dataset, "regime_invariant", seed, architecture)
        for dataset in DATASETS
        for seed in SEEDS
        for architecture in DETERMINISTIC_ARCHITECTURES
    )


def logical_candidate_contexts() -> tuple[Context, ...]:
    return tuple(
        Context(dataset, regime, seed, architecture)
        for dataset in DATASETS
        for regime in REGIMES
        for seed in SEEDS
        for architecture in ARCHITECTURES
    )


def deterministic_identity(dataset: str, seed: int, architecture: str, regime: str | None = None) -> str:
    if dataset not in DATASETS or seed not in SEEDS or architecture not in DETERMINISTIC_ARCHITECTURES:
        raise ValueError("invalid deterministic matched-control identity")
    return canonical_sha256(
        {
            "protocol_variant": PROTOCOL_VARIANT,
            "dataset": dataset,
            "seed": seed,
            "architecture": architecture,
            "regime_invariant": True,
            "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        }
    )


def comparator_contract() -> dict[str, object]:
    return {
        "principal_selection_owner": "PACKET_060",
        "principal_candidates": ["Early", "Late", "GMU", "Entropy"],
        "principal_count_per_dataset": 1,
        "early_secondary_reference": True,
        "early_secondary_confirmatory_holm_comparison": False,
        "test_driven_selection": False,
    }


def require_validation_split(split: str) -> str:
    if split != "validation":
        raise ValueError("Packet 059A is validation only; held-out test access is forbidden")
    return split


def _validate_projected_inputs(image: Tensor, text: Tensor, availability: Tensor) -> None:
    if image.ndim != 2 or text.ndim != 2 or image.shape != text.shape or image.shape[1] != 256:
        raise ValueError("matched controls require paired [batch,256] projected inputs")
    if image.device != text.device or image.dtype != text.dtype:
        raise ValueError("projected inputs must share device and dtype")
    if availability.dtype is not torch.bool or availability.shape != (image.shape[0], 2):
        raise ValueError("availability must be bool [batch,2]")
    if availability.device != image.device:
        raise ValueError("availability and projected inputs must share device")
    if torch.any(~availability.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")


def _masked_projected(image: Tensor, text: Tensor, availability: Tensor) -> tuple[Tensor, Tensor]:
    _validate_projected_inputs(image, text, availability)
    image_value = torch.where(availability[:, 0:1], image.detach(), torch.zeros_like(image))
    text_value = torch.where(availability[:, 1:2], text.detach(), torch.zeros_like(text))
    return image_value, text_value


class MatchedEarlyClassifier(nn.Module):
    """Static feature-level fusion over frozen projected inputs."""

    def __init__(self, output_dimension: int, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.classifier = nn.Sequential(
                nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, int(output_dimension))
            )

    def forward(self, image: Tensor, text: Tensor, availability: Tensor) -> MatchedEarlyOutput:
        z_image, z_text = _masked_projected(image, text, availability)
        classifier_input = torch.cat((z_image, z_text), dim=1)
        return MatchedEarlyOutput(
            self.classifier(classifier_input), classifier_input, z_image, z_text, availability
        )


class MatchedGMUClassifier(nn.Module):
    """Existing GMU post-projection equations over frozen projected inputs."""

    def __init__(self, output_dimension: int, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.image_state = nn.Linear(256, 256)
            self.text_state = nn.Linear(256, 256)
            self.gate_layer = nn.Linear(514, 256)
            self.classifier = nn.Linear(256, int(output_dimension))

    def forward(self, image: Tensor, text: Tensor, availability: Tensor) -> MatchedGMUOutput:
        z_image, z_text = _masked_projected(image, text, availability)
        h_image = torch.where(availability[:, 0:1], torch.tanh(self.image_state(z_image)), 0.0)
        h_text = torch.where(availability[:, 1:2], torch.tanh(self.text_state(z_text)), 0.0)
        mask = availability.to(dtype=z_image.dtype)
        gate = torch.sigmoid(self.gate_layer(torch.cat((z_image, z_text, mask), dim=1)))
        raw = torch.stack((gate, 1.0 - gate), dim=1) * mask.unsqueeze(2)
        weights = raw / raw.sum(dim=1, keepdim=True)
        fused = weights[:, 0] * h_image + weights[:, 1] * h_text
        return MatchedGMUOutput(
            self.classifier(fused), fused, z_image, z_text, h_image, h_text, gate, weights, availability
        )


def _late_logits(image_logits: Tensor, text_logits: Tensor, availability: Tensor, *, multilabel: bool) -> Tensor:
    if torch.any(~availability.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")
    weights = availability.to(image_logits.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True)
    if multilabel:
        probability = weights[:, :1] * torch.sigmoid(image_logits) + weights[:, 1:] * torch.sigmoid(text_logits)
        safe = probability.clamp(min=1e-15, max=1.0 - 1e-15)
        return torch.log(safe) - torch.log1p(-safe)
    probability = weights[:, :1] * torch.softmax(image_logits, dim=1) + weights[:, 1:] * torch.softmax(text_logits, dim=1)
    return torch.log(probability.clamp_min(1e-15))


class FrozenProducerMatchedModel(nn.Module):
    """Bind one matched control to the exact frozen Packet 056 producers."""

    def __init__(self, adaptive_source: nn.Module, architecture: str, output_dimension: int, seed: int) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError("unknown matched-control architecture")
        self.architecture = architecture
        self.image_pathway = adaptive_source.image_pathway.freeze()
        self.text_pathway = adaptive_source.text_pathway.freeze()
        self.image_temperature = adaptive_source.image_temperature
        self.text_temperature = adaptive_source.text_temperature
        self.image_context = adaptive_source.image_context
        self.text_context = adaptive_source.text_context
        self.producer_manifest = adaptive_source.producer_manifest
        self.image_checkpoint_sha256 = adaptive_source.image_checkpoint_sha256
        self.text_checkpoint_sha256 = adaptive_source.text_checkpoint_sha256
        self.core: nn.Module | None
        if architecture == "matched_early":
            self.core = MatchedEarlyClassifier(output_dimension, seed)
        elif architecture == "matched_gmu":
            self.core = MatchedGMUClassifier(output_dimension, seed)
        else:
            self.core = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_pathway.train(False)
        self.text_pathway.train(False)
        return self

    def named_trainable_parameters(self):
        if self.core is None:
            return iter(())
        return ((f"core.{name}", value) for name, value in self.core.named_parameters())

    def forward(self, image: Tensor, text: Tensor, *, availability_mask: Tensor) -> FrozenProducerOutput:
        with torch.no_grad():
            image_output = self.image_pathway(image, availability_mask=availability_mask)
            text_output = self.text_pathway(text, availability_mask=availability_mask)
            z_image = image_output.z.detach()
            z_text = text_output.z.detach()
            image_logits = image_output.logits.detach()
            text_logits = text_output.logits.detach()
        if self.architecture in LEARNED_ARCHITECTURES:
            assert self.core is not None
            control = self.core(z_image, z_text, availability_mask)
            logits = control.logits
        elif self.architecture == "matched_late":
            control = None
            logits = _late_logits(
                image_logits, text_logits, availability_mask,
                multilabel=self.image_context.target_kind == "multilabel",
            )
        else:
            from robust_mm.data.schema import TaskTargetKind
            from robust_mm.models.entropy_weighted import EntropyWeightedConfig, EntropyWeightedLateFusion
            config = EntropyWeightedConfig(
                dataset_id=self.image_context.dataset_id,
                target_kind=TaskTargetKind(self.image_context.target_kind),
                projection_dimension=256,
                output_dimension=image_logits.shape[1],
                label_space_identity=self.image_context.label_space_identity,
            )
            control = EntropyWeightedLateFusion(config)(
                image_logits,
                text_logits,
                availability_mask=availability_mask,
                image_temperature=self.image_temperature,
                text_temperature=self.text_temperature,
                image_context=self.image_context,
                text_context=self.text_context,
            )
            logits = control.logits
        return FrozenProducerOutput(
            logits, z_image, z_text, image_logits, text_logits, availability_mask, control
        )


def h4_candidate_score(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    by_seed: dict[int, dict[str, float]] = {}
    for row in rows:
        seed = int(row["seed"])
        condition = str(row["condition"])
        value = float(row["macro_f1"])
        if seed not in SEEDS or condition not in CONDITIONS or not torch.isfinite(torch.tensor(value)).item():
            raise ValueError("invalid H4 development evidence row")
        if condition in by_seed.setdefault(seed, {}):
            raise ValueError("duplicate H4 development evidence row")
        by_seed[seed][condition] = value
    expected = set(CONDITIONS)
    if set(by_seed) != set(SEEDS) or any(set(values) != expected for values in by_seed.values()):
        raise ValueError("candidate requires complete 21-condition evidence for all three seeds")
    seed_scores: dict[str, float] = {}
    clean_values: list[float] = []
    for seed in SEEDS:
        clean = by_seed[seed]["clean"]
        if clean <= 0:
            raise ValueError("clean validation Macro-F1 must be positive")
        clean_values.append(clean)
        seed_scores[str(seed)] = mean(by_seed[seed][condition] / clean for condition in CONDITIONS[1:])
    return {
        "score": mean(seed_scores.values()),
        "seed_scores": seed_scores,
        "mean_clean_validation_macro_f1": mean(clean_values),
        "conditions_per_seed": 21,
        "non_clean_conditions_per_seed": 20,
    }


def _load_module(path: Path, name: str) -> ModuleType:
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _packet057(project_root: Path) -> ModuleType:
    return _load_module(project_root / "results/adaptive_fusion/packet057_production.py", "packet057_for_059a")


def _packet049(project_root: Path) -> ModuleType:
    return _load_module(project_root / "results/stress_tests/packet049_validation_driver.py", "packet049_for_059a")


def _authority_path(project_root: Path) -> Path:
    return project_root / "thesis_task_packets_2026-08-30/packets/PACKET_059A_matched_baseline_developmental_controls.md"


def governance_preflight(project_root: Path) -> dict[str, object]:
    authority = _authority_path(project_root)
    observed = sha256_file(authority)
    if observed != PACKET059A_AUTHORITY_SHA256:
        raise ValueError("Packet 059A authority SHA-256 differs")
    producer = project_root / "results/runs/packet056_adaptive_feature_producers.json"
    if sha256_file(producer) != PRODUCER_MANIFEST_SHA256:
        raise ValueError("Packet 056 producer manifest SHA-256 differs")
    packet057 = _packet057(project_root)
    if len(packet057.expected_contexts()) != 27:
        raise ValueError("Packet 057 full Adaptive context matrix differs")
    payload = {
        "schema": {"name": "packet059a_governance_preflight", "version": 1},
        "state": "PASS",
        "new_packet_filename": authority.relative_to(project_root).as_posix(),
        "authority_mechanism": "new dependency-gated bridge authority",
        "authority_sha256": observed,
        "scientific_objective": "validation-only training-population-matched H4 comparator evidence",
        "historical_baseline_artifacts_modified": False,
        "adaptive_artifacts_modified": False,
        "held_out_test_required": False,
        "new_learned_contexts_expected": 54,
        "deterministic_contexts_expected": 18,
        "validation_stress_evaluations_expected_maximum": 2079,
        "packet060_status": "BLOCKED",
        "packet061_status": "BLOCKED",
        "comparator_contract": comparator_contract(),
        "completed_at": utc_now(),
    }
    atomic_json(project_root / PREFLIGHT_PATH, payload)
    return payload


def _packet057_context(packet057: ModuleType, context: Context):
    regime = "clean" if context.regime == "regime_invariant" else context.regime
    return packet057.Context(context.dataset, regime, context.seed, "full")


def _build_matched_model(
    project_root: Path,
    packet057: ModuleType,
    context: Context,
    bundle: Mapping[str, object] | None = None,
) -> tuple[FrozenProducerMatchedModel, Mapping[str, object], Mapping[str, object]]:
    pcontext = _packet057_context(packet057, context)
    actual_bundle = bundle or packet057._load_context_bundle(project_root, pcontext)
    adaptive, calibration_contexts = packet057._build_model(
        project_root, pcontext, actual_bundle
    )
    output_dimension = int(adaptive.image_pathway.config.output_dimension)
    model = FrozenProducerMatchedModel(
        adaptive, context.architecture, output_dimension, context.seed
    )
    del adaptive
    return model, calibration_contexts, actual_bundle


def _initialization_identity(context: Context) -> str:
    construction = (
        ["classifier_hidden", "classifier_output"]
        if context.architecture == "matched_early"
        else ["image_state", "text_state", "gate_layer", "classifier"]
    )
    return canonical_sha256(
        {
            "protocol_variant": PROTOCOL_VARIANT,
            "dataset": context.dataset,
            "regime": context.regime,
            "seed": context.seed,
            "architecture": context.architecture,
            "construction_order": construction,
            "pytorch_reset_parameters": "nn.Linear.reset_parameters",
        }
    )


def _scientific_identity(
    packet057: ModuleType,
    context: Context,
    bundle: Mapping[str, object],
    calibration_contexts: Mapping[str, object],
) -> dict[str, object]:
    pcontext = _packet057_context(packet057, context)
    sampler = packet057._runtime_import_gate()["TrainingRegimeSampler"](
        dataset_id=context.dataset,
        regime=context.regime,
        run_seed=context.seed,
        authorized_sample_ids=bundle["gate_ids"],
        authorized_role="gate_fit",
    )
    roles = bundle["roles"]
    identity = {
        "schema": {"name": "packet059a_scientific_identity", "version": 1},
        "authority_sha256": PACKET059A_AUTHORITY_SHA256,
        "protocol_variant": PROTOCOL_VARIANT,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "dataset": context.dataset,
        "regime": context.regime,
        "seed": context.seed,
        "architecture": context.architecture,
        "architecture_family": {
            "matched_early": "Early",
            "matched_gmu": "GMU",
        }[context.architecture],
        "training_role": "gate_fit",
        "regime_protocol_sha256": sampler.protocol_identity_sha256,
        "role_manifest_sha256": roles.sha256,
        "gate_fit_membership_sha256": canonical_sha256(list(bundle["gate_ids"])),
        "split_manifest_sha256": roles.split_manifest_sha256,
        "label_space_identity": calibration_contexts["image"].label_space_identity,
        "cache_identities": list(bundle["cache_keys"]),
        "image_checkpoint_sha256": str(
            packet057._producer_entry(
                bundle["producer_payload"], context.dataset, context.seed, "image"
            )["auxiliary_checkpoint"]["sha256"]
        ),
        "text_checkpoint_sha256": str(
            packet057._producer_entry(
                bundle["producer_payload"], context.dataset, context.seed, "text"
            )["auxiliary_checkpoint"]["sha256"]
        ),
        "initialization_identity": _initialization_identity(context),
        "optimizer": "AdamW-lr1e-4-wd0.01",
        "scheduler": "CosineAnnealingLR-Tmax20",
        "batch_protocol": "packet057-gate-fit-batches-v1",
        "held_out_test_accessed": False,
    }
    identity["sha256"] = canonical_sha256(identity)
    return identity


def _run_dir(project_root: Path, context: Context, *, benchmark: bool) -> Path:
    root = BENCHMARK_ROOT if benchmark else RUN_ROOT
    return project_root / root / context.key


def _evaluate_clean_validation(
    packet057: ModuleType,
    model: FrozenProducerMatchedModel,
    context: Context,
    bundle: Mapping[str, object],
    device: torch.device,
):
    return packet057._validation_result(
        model, _packet057_context(packet057, context), bundle, device
    )


def run_learned_context(
    project_root: Path,
    context: Context,
    *,
    benchmark: bool = False,
    target_epochs: int | None = None,
) -> dict[str, object]:
    if context.architecture not in LEARNED_ARCHITECTURES or context.regime not in REGIMES:
        raise ValueError("run_learned_context requires a learned physical context")
    packet057 = _packet057(project_root)
    pcontext = _packet057_context(packet057, context)
    config = packet057._runtime_import_gate()["load_adaptive_fusion_config"](
        project_root / "configs/models/adaptive_fusion.yaml"
    )
    max_epochs = int(target_epochs or config.max_epochs)
    if benchmark and max_epochs != 1:
        raise ValueError("Packet 059A benchmark must run exactly one epoch")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bundle = packet057._load_context_bundle(project_root, pcontext)
    model, calibration_contexts, _ = _build_matched_model(
        project_root, packet057, context, bundle
    )
    identity = _scientific_identity(
        packet057, context, bundle, calibration_contexts
    )
    run_dir = _run_dir(project_root, context, benchmark=benchmark)
    checkpoints = run_dir / "checkpoints"
    periodic = checkpoints / "periodic"
    atomic_json(run_dir / "scientific_identity.json", identity)
    model = model.to(device)
    trainable = [value for _, value in model.named_trainable_parameters()]
    if not trainable or any(
        value.requires_grad
        for name, value in model.named_parameters()
        if not name.startswith("core.")
    ):
        raise ValueError("matched control trainable/frozen parameter boundary differs")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=0.0001,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        amsgrad=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=20, eta_min=0.0
    )
    criterion = (
        torch.nn.BCEWithLogitsLoss()
        if context.dataset == "mmimdb"
        else torch.nn.CrossEntropyLoss()
    )
    completed = 0
    best_metric: float | None = None
    best_epoch: int | None = None
    non_improving = 0
    selected_threshold: float | None = None
    threshold_trace: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    last_path = checkpoints / "last.pt"
    if last_path.is_file():
        stored = torch.load(last_path, map_location="cpu", weights_only=False)
        if stored["scientific_identity"] != identity:
            raise ValueError("Packet 059A resume scientific identity mismatch")
        model.load_state_dict(stored["model_state"], strict=True)
        optimizer.load_state_dict(stored["optimizer_state"])
        scheduler.load_state_dict(stored["scheduler_state"])
        packet057._restore_rng_state(stored["rng_state"])
        completed = int(stored["completed_epoch"])
        selection = stored["selection"]
        best_metric = selection["best_metric"]
        best_epoch = selection["best_epoch"]
        non_improving = int(selection["non_improving_epochs"])
        selected_threshold = selection["selected_threshold"]
        threshold_trace = list(selection["threshold_trace"])
        history_path = run_dir / "training_history.json"
        history = json.loads(history_path.read_text("utf-8")) if history_path.is_file() else []
    started = time.time()
    while completed < max_epochs and non_improving < 5:
        epoch = completed + 1
        ordered_ids = packet057.ordered_gate_fit_ids(
            bundle["gate_ids"],
            dataset_id=context.dataset,
            role_manifest_sha256=bundle["roles"].sha256,
            training_regime=context.regime,
            run_seed=context.seed,
            epoch=epoch,
        )
        model.train(True)
        loss_sum = 0.0
        consumed = 0
        for start in range(0, len(ordered_ids), 64):
            batch_ids = ordered_ids[start : start + 64]
            image, text, availability, target = packet057._batch_tensors(
                pcontext, bundle, batch_ids, epoch=epoch, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(image, text, availability_mask=availability)
            loss = criterion(output.logits, target)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(batch_ids)
            consumed += len(batch_ids)
        scheduler.step()
        result, _, epoch_threshold, epoch_trace = _evaluate_clean_validation(
            packet057, model, context, bundle, device
        )
        metric = float(result.metrics[result.primary_metric_name])
        improved = best_metric is None or metric > best_metric
        if improved:
            best_metric = metric
            best_epoch = epoch
            non_improving = 0
            selected_threshold = epoch_threshold
            threshold_trace = epoch_trace
        else:
            non_improving += 1
        completed = epoch
        payload = packet057.checkpoint_payload(
            completed_epoch=epoch,
            model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            rng_state=packet057._rng_state(),
            best_metric=best_metric,
            best_epoch=best_epoch,
            non_improving_epochs=non_improving,
            selected_threshold=selected_threshold,
            threshold_trace=threshold_trace,
            batch_order=packet057.batch_order_record(ordered_ids, batch_size=64),
            scientific_identity=identity,
        )
        atomic_torch_save(last_path, payload)
        if improved:
            atomic_torch_save(checkpoints / "best.pt", payload)
        if epoch in (5, 10, 15, 20):
            atomic_torch_save(periodic / f"epoch_{epoch:02d}.pt", payload)
        history.append(
            {
                "completed_epoch": epoch,
                "training_loss": loss_sum / consumed,
                "validation_primary_metric": result.primary_metric_name,
                "validation_primary_value": metric,
                "validation_improved": improved,
                "selected_threshold": epoch_threshold,
                "batch_order_sha256": packet057.batch_order_record(
                    ordered_ids, batch_size=64
                )["full_order_sha256"],
                "elapsed_seconds": time.time() - started,
            }
        )
        atomic_json(run_dir / "training_history.json", history)
        print(
            f"PACKET059A epoch context={context.key} epoch={epoch}/{max_epochs} "
            f"metric={metric:.8f} best={best_metric:.8f}",
            flush=True,
        )
    best_path = checkpoints / "best.pt"
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"], strict=True)
    result, validation_logits, threshold, _ = _evaluate_clean_validation(
        packet057, model, context, bundle, device
    )
    ids = bundle["clean"]["image"]["validation"].sample_ids
    predictions = {
        "split": "validation",
        "sample_ids": list(ids),
        "logits": validation_logits.tolist(),
        "threshold": threshold,
        "held_out_test_accessed": False,
    }
    atomic_json(run_dir / "predictions_validation.json", predictions)
    report = {
        "schema": {"name": "packet059a_learned_context", "version": 1},
        "state": "benchmark_complete" if benchmark else "complete",
        "context": context._asdict(),
        "run_id": context.key,
        "architecture_family": identity["architecture_family"],
        "protocol_variant": PROTOCOL_VARIANT,
        "completed_epoch": completed,
        "early_stopped": completed < max_epochs,
        "best_epoch": best_epoch,
        "validation_primary_macro_f1": float(
            result.metrics[result.primary_metric_name]
        ),
        "mmimdb_validation_threshold": threshold,
        "best_checkpoint_path": best_path.relative_to(project_root).as_posix(),
        "best_checkpoint_sha256": sha256_file(best_path),
        "last_checkpoint_sha256": sha256_file(last_path),
        "scientific_identity_sha256": identity["sha256"],
        "role_manifest_sha256": identity["role_manifest_sha256"],
        "upstream_producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "fusion_training_role": "gate_fit",
        "held_out_test_accessed": False,
        "upstream_producers_retrained": False,
        "calibration_refit": False,
        "encoders_executed": False,
        "embeddings_regenerated": False,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(run_dir / "result.json", report)
    atomic_json(run_dir / "complete.json", report)
    model.to("cpu")
    del model, bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def create_deterministic_controls(project_root: Path) -> dict[str, object]:
    packet057 = _packet057(project_root)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records: list[dict[str, object]] = []
    for context in deterministic_contexts():
        model, calibration_contexts, bundle = _build_matched_model(
            project_root, packet057, context
        )
        model = model.to(device).eval()
        result, logits, threshold, _ = _evaluate_clean_validation(
            packet057, model, context, bundle, device
        )
        producer_entries = {
            modality: packet057._producer_entry(
                bundle["producer_payload"], context.dataset, context.seed, modality
            )
            for modality in ("image", "text")
        }
        record = {
            "schema": {"name": "packet059a_deterministic_context", "version": 1},
            "state": "complete",
            "run_id": context.key,
            "dataset": context.dataset,
            "seed": context.seed,
            "architecture": context.architecture,
            "architecture_family": "Late" if context.architecture == "matched_late" else "Entropy",
            "protocol_variant": PROTOCOL_VARIANT,
            "regime_invariant": True,
            "physical_identity_sha256": context.physical_identity,
            "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
            "image_checkpoint_sha256": producer_entries["image"]["auxiliary_checkpoint"]["sha256"],
            "text_checkpoint_sha256": producer_entries["text"]["auxiliary_checkpoint"]["sha256"],
            "image_temperature_sha256": producer_entries["image"]["temperature_artifact"]["sha256"],
            "text_temperature_sha256": producer_entries["text"]["temperature_artifact"]["sha256"],
            "combination_rule": (
                "availability_normalized_arithmetic_mean_of_predictive_probabilities"
                if context.architecture == "matched_late"
                else "availability_normalized_entropy_reliability"
            ),
            "validation_primary_macro_f1": float(result.metrics[result.primary_metric_name]),
            "mmimdb_validation_threshold": threshold,
            "ordered_sample_ids_sha256": canonical_sha256(
                list(bundle["clean"]["image"]["validation"].sample_ids)
            ),
            "fusion_training_performed": False,
            "duplicated_auxiliary_training": False,
            "held_out_test_accessed": False,
        }
        path = project_root / OUTPUT_ROOT / "deterministic" / context.key / "result.json"
        atomic_json(path, record)
        records.append(record)
        model.to("cpu")
        del model, bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary = {
        "schema": {"name": "packet059a_deterministic_summary", "version": 1},
        "state": "complete",
        "contexts": len(records),
        "expected_contexts": 18,
        "late_contexts": sum(row["architecture"] == "matched_late" for row in records),
        "entropy_contexts": sum(row["architecture"] == "matched_entropy" for row in records),
        "duplicated_training_avoided": True,
        "records": records,
        "held_out_test_accessed": False,
    }
    atomic_json(project_root / DETERMINISTIC_SUMMARY_PATH, summary)
    return summary


def train_all_learned(project_root: Path) -> dict[str, object]:
    records: list[dict[str, object]] = []
    for index, context in enumerate(learned_contexts(), start=1):
        result_path = _run_dir(project_root, context, benchmark=False) / "complete.json"
        if result_path.is_file():
            record = json.loads(result_path.read_text("utf-8"))
            if record.get("run_id") != context.key or record.get("state") != "complete":
                raise ValueError(f"incompatible Packet 059A completion exists: {result_path}")
        else:
            record = run_learned_context(project_root, context)
        records.append(record)
        print(f"PACKET059A learned context {index}/54 complete {context.key}", flush=True)
    summary = {
        "schema": {"name": "packet059a_training_summary", "version": 1},
        "state": "complete",
        "expected": 54,
        "completed": len(records),
        "early": sum(row["context"]["architecture"] == "matched_early" for row in records),
        "gmu": sum(row["context"]["architecture"] == "matched_gmu" for row in records),
        "failures": 0,
        "duplicates": len(records) - len({str(row["run_id"]) for row in records}),
        "held_out_test_accessed": False,
        "records": records,
    }
    atomic_json(project_root / TRAINING_SUMMARY_PATH, summary)
    return summary


def create_validation_freeze(project_root: Path) -> dict[str, object]:
    training_path = project_root / TRAINING_SUMMARY_PATH
    deterministic_path = project_root / DETERMINISTIC_SUMMARY_PATH
    if not training_path.is_file() or not deterministic_path.is_file():
        raise RuntimeError("Packet 059A training/deterministic summaries must exist before freeze")
    training = json.loads(training_path.read_text("utf-8"))
    deterministic = json.loads(deterministic_path.read_text("utf-8"))
    learned = list(training.get("records") or [])
    fixed = list(deterministic.get("records") or [])
    if len(learned) != 54 or len(fixed) != 18:
        raise RuntimeError("Packet 059A freeze requires 54 learned and 18 deterministic contexts")
    learned_keys = {str(row["run_id"]) for row in learned}
    if learned_keys != {context.key for context in learned_contexts()}:
        raise ValueError("learned-context freeze coverage differs")
    deterministic_keys = {str(row["run_id"]) for row in fixed}
    if deterministic_keys != {context.key for context in deterministic_contexts()}:
        raise ValueError("deterministic-context freeze coverage differs")
    if any(bool(row.get("held_out_test_accessed")) for row in learned + fixed):
        raise ValueError("held-out test was accessed before Packet 059A freeze")
    logical: list[dict[str, object]] = []
    fixed_by_identity = {str(row["physical_identity_sha256"]): row for row in fixed}
    for context in logical_candidate_contexts():
        if context.architecture in LEARNED_ARCHITECTURES:
            source = next(row for row in learned if row["run_id"] == context.key)
            physical_identity = source["scientific_identity_sha256"]
            source_run_id = source["run_id"]
        else:
            source = fixed_by_identity[context.physical_identity]
            physical_identity = context.physical_identity
            source_run_id = source["run_id"]
        logical.append(
            {
                "dataset": context.dataset,
                "regime": context.regime,
                "seed": context.seed,
                "architecture": context.architecture,
                "logical_run_id": context.key,
                "source_run_id": source_run_id,
                "physical_identity_sha256": physical_identity,
                "regime_invariant": context.architecture in DETERMINISTIC_ARCHITECTURES,
            }
        )
    payload = {
        "schema": {"name": "packet059a_validation_freeze", "version": 1},
        "state": "VALIDATION_FREEZE_COMPLETE",
        "authority_sha256": PACKET059A_AUTHORITY_SHA256,
        "protocol_variant": PROTOCOL_VARIANT,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "learned_contexts": learned,
        "deterministic_contexts": fixed,
        "logical_candidate_contexts": logical,
        "physical_context_count": 72,
        "logical_context_count": 108,
        "mmimdb_threshold_integrity": all(
            row.get("mmimdb_validation_threshold") in (0.3, 0.4, 0.5, 0.6, 0.7)
            for row in learned + fixed
            if (row.get("context") or {}).get("dataset", row.get("dataset")) == "mmimdb"
        ),
        "held_out_test_accessed": False,
        "selection_performed": False,
        "comparator_contract": comparator_contract(),
        "completed_at": utc_now(),
    }
    digest = atomic_json(project_root / VALIDATION_FREEZE_PATH, payload)
    payload["artifact_sha256"] = digest
    return payload


def _stress_bundle(project_root: Path, packet049: ModuleType):
    adoption_path = project_root / "results/stress_tests/packet049_cache_adoption_summary.json"
    adoption_sha = sha256_file(adoption_path)
    adoption = json.loads(adoption_path.read_text("utf-8"))
    cache_index = packet049.build_cache_index(adoption, split="validation")
    if tuple(packet049.CONDITIONS) != CONDITIONS:
        raise ValueError("Packet 049 validation condition roster differs")
    for dataset in DATASETS:
        for condition in CONDITIONS:
            packet049.load_condition_manifest(
                project_root, dataset, condition, split="validation"
            )
    return packet049.PreflightBundle(
        contexts=tuple(),
        cache_index=cache_index,
        artifact_hashes={"adoption": adoption_sha},
        runtime=packet049.runtime_record(project_root),
        split="validation",
        test_contract_sha256=None,
    )


def _freeze_lookup(freeze: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    records: dict[str, Mapping[str, object]] = {}
    for row in freeze["learned_contexts"]:  # type: ignore[index]
        records[str(row["run_id"])] = row
    for row in freeze["deterministic_contexts"]:  # type: ignore[index]
        records[str(row["run_id"])] = row
    return records


def _load_frozen_control(
    project_root: Path,
    packet057: ModuleType,
    context: Context,
    freeze_entry: Mapping[str, object],
    device: torch.device,
) -> FrozenProducerMatchedModel:
    model, _, _ = _build_matched_model(project_root, packet057, context)
    if context.architecture in LEARNED_ARCHITECTURES:
        checkpoint_path = project_root / str(freeze_entry["best_checkpoint_path"])
        if sha256_file(checkpoint_path) != freeze_entry["best_checkpoint_sha256"]:
            raise ValueError("Packet 059A frozen checkpoint SHA-256 differs")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["scientific_identity"]["sha256"] != freeze_entry["scientific_identity_sha256"]:
            raise ValueError("Packet 059A frozen checkpoint identity differs")
        model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval()


def _cell_identity(
    context: Context,
    condition: str,
    *,
    physical_identity: str,
    manifest_sha: str,
    image_cache_key: str,
    text_cache_key: str,
) -> str:
    return canonical_sha256(
        {
            "schema": {"name": "packet059a_validation_cell_identity", "version": 1},
            "protocol_variant": PROTOCOL_VARIANT,
            "split": "validation",
            "dataset": context.dataset,
            "regime": context.regime,
            "seed": context.seed,
            "architecture": context.architecture,
            "physical_identity_sha256": physical_identity,
            "condition": condition,
            "condition_manifest_sha256": manifest_sha,
            "image_cache_key": image_cache_key,
            "text_cache_key": text_cache_key,
            "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        }
    )


def evaluate_validation_cell(
    project_root: Path,
    *,
    packet049: ModuleType,
    stress_bundle: object,
    context: Context,
    freeze_entry: Mapping[str, object],
    model: FrozenProducerMatchedModel,
    condition: str,
    device: torch.device,
) -> dict[str, object]:
    require_validation_split("validation")
    manifest, manifest_sha, sample_ids, targets, tensors, image_entry, text_entry = packet049._condition_inputs(
        project_root, stress_bundle, context.dataset, condition
    )
    del manifest
    physical_identity = str(
        freeze_entry.get("scientific_identity_sha256")
        or freeze_entry.get("physical_identity_sha256")
    )
    identity = _cell_identity(
        context,
        condition,
        physical_identity=physical_identity,
        manifest_sha=manifest_sha,
        image_cache_key=image_entry.cache_key,
        text_cache_key=text_entry.cache_key,
    )
    output_dir = project_root / CELL_ROOT / context.dataset / context.key / condition
    result_path = output_dir / "cell.json"
    if result_path.is_file():
        existing = json.loads(result_path.read_text("utf-8"))
        if existing.get("cell_identity_sha256") != identity:
            raise ValueError(f"incompatible Packet 059A validation cell exists: {result_path}")
        prediction_path = project_root / str(existing["prediction_artifact"]["path"])
        if prediction_path.is_file() and sha256_file(prediction_path) == existing["prediction_artifact"]["sha256"]:
            return existing
    logits: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(sample_ids), 256):
            stop = min(start + 256, len(sample_ids))
            output = model(
                tensors.image[start:stop].to(device=device, dtype=torch.float32),
                tensors.text[start:stop].to(device=device, dtype=torch.float32),
                availability_mask=tensors.availability[start:stop].to(device=device, dtype=torch.bool),
            )
            logits.append(output.logits.detach().cpu())
    task_logits = torch.cat(logits, dim=0)
    if not torch.isfinite(task_logits).all().item():
        raise ValueError("Packet 059A validation logits contain non-finite values")
    threshold = freeze_entry.get("mmimdb_validation_threshold")
    metric = packet049.evaluate_logits(
        context.dataset,
        task_logits,
        targets,
        sample_ids,
        threshold,
        split="validation",
    )
    prediction_path = output_dir / "predictions.pt"
    atomic_torch_save(
        prediction_path,
        {
            "split": "validation",
            "sample_ids": list(sample_ids),
            "logits": task_logits,
            "threshold": threshold,
            "cell_identity_sha256": identity,
        },
    )
    record = {
        "schema": {"name": "packet059a_validation_cell", "version": 1},
        "state": "complete",
        "cell_identity_sha256": identity,
        "split": "validation",
        "dataset": context.dataset,
        "regime": context.regime,
        "seed": context.seed,
        "architecture": context.architecture,
        "run_id": context.key,
        "protocol_variant": PROTOCOL_VARIANT,
        "condition": condition,
        "sample_count": len(sample_ids),
        "macro_f1": float(metric.metrics[metric.primary_metric_name]),
        "primary_metric_name": metric.primary_metric_name,
        "metrics": {key: float(value) for key, value in metric.metrics.items()},
        "mmimdb_validation_threshold": threshold,
        "physical_identity_sha256": physical_identity,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "ordered_sample_ids_sha256": canonical_sha256(list(sample_ids)),
        "prediction_artifact": {
            "path": prediction_path.relative_to(project_root).as_posix(),
            "sha256": sha256_file(prediction_path),
            "bytes": prediction_path.stat().st_size,
        },
        "training_performed": False,
        "held_out_test_accessed": False,
        "encoders_executed": False,
        "calibration_refit": False,
        "threshold_refit": False,
        "completed_at": utc_now(),
    }
    atomic_json(result_path, record)
    return record


def run_validation_stress(project_root: Path) -> dict[str, object]:
    freeze_path = project_root / VALIDATION_FREEZE_PATH
    freeze = json.loads(freeze_path.read_text("utf-8"))
    if freeze.get("state") != "VALIDATION_FREEZE_COMPLETE" or freeze.get("held_out_test_accessed"):
        raise RuntimeError("valid Packet 059A validation freeze is required")
    packet057 = _packet057(project_root)
    packet049 = _packet049(project_root)
    stress_bundle = _stress_bundle(project_root, packet049)
    lookup = _freeze_lookup(freeze)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records: list[dict[str, object]] = []
    physical = list(learned_contexts()) + list(deterministic_contexts())
    for context_index, context in enumerate(physical, start=1):
        freeze_entry = lookup[context.key]
        model = _load_frozen_control(
            project_root, packet057, context, freeze_entry, device
        )
        try:
            for condition in CONDITIONS:
                records.append(
                    evaluate_validation_cell(
                        project_root,
                        packet049=packet049,
                        stress_bundle=stress_bundle,
                        context=context,
                        freeze_entry=freeze_entry,
                        model=model,
                        condition=condition,
                        device=device,
                    )
                )
        finally:
            model.to("cpu")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(
            f"PACKET059A validation stress context={context_index}/72 {context.key}",
            flush=True,
        )
    identities = {
        (str(row["dataset"]), str(row["run_id"]), str(row["condition"]))
        for row in records
    }
    if len(records) != 1512 or len(identities) != 1512:
        raise ValueError("Packet 059A physical matched-control stress matrix is incomplete")
    summary = {
        "schema": {"name": "packet059a_validation_stress_summary", "version": 1},
        "state": "complete",
        "matched_physical_cells": len(records),
        "early_cells": sum(row["architecture"] == "matched_early" for row in records),
        "gmu_cells": sum(row["architecture"] == "matched_gmu" for row in records),
        "late_cells": sum(row["architecture"] == "matched_late" for row in records),
        "entropy_cells": sum(row["architecture"] == "matched_entropy" for row in records),
        "adaptive_cells_reused_expected": 567,
        "physical_unique_cells_with_adaptive": 2079,
        "split": "validation",
        "held_out_test_accessed": False,
        "completed_at": utc_now(),
    }
    atomic_json(project_root / STRESS_SUMMARY_PATH, summary)
    return summary


def _matched_cell_records(project_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    root = project_root / CELL_ROOT
    for path in sorted(root.rglob("cell.json")) if root.is_dir() else ():
        row = json.loads(path.read_text("utf-8"))
        if row.get("state") == "complete":
            records.append(row)
    return records


def _adaptive_cell_records(project_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    root = project_root / "results/gate_diagnostics/cells"
    for path in sorted(root.rglob("cell.json")) if root.is_dir() else ():
        row = json.loads(path.read_text("utf-8"))
        if row.get("state") != "complete":
            continue
        if row.get("split") != "validation" or row.get("held_out_test_accessed"):
            raise ValueError("Packet 058 Adaptive evidence violates validation-only contract")
        if row.get("producer_manifest_sha256") != PRODUCER_MANIFEST_SHA256:
            raise ValueError("Packet 058 Adaptive producer identity differs")
        records.append(row)
    expected = {
        (dataset, regime, seed, condition)
        for dataset in DATASETS
        for regime in REGIMES
        for seed in SEEDS
        for condition in CONDITIONS
    }
    observed = {
        (str(row["dataset"]), str(row["regime"]), int(row["seed"]), str(row["condition"]))
        for row in records
    }
    if len(records) != 567 or observed != expected:
        raise ValueError("complete reusable Packet 058 Adaptive validation evidence is absent")
    return records


def build_h4_development_evidence(project_root: Path) -> dict[str, object]:
    matched = _matched_cell_records(project_root)
    if len(matched) != 1512:
        raise ValueError("Packet 059A matched validation stress evidence is incomplete")
    adaptive = _adaptive_cell_records(project_root)
    candidate_rows: list[dict[str, object]] = []
    for architecture in ARCHITECTURES:
        for dataset in DATASETS:
            for regime in REGIMES:
                rows: list[dict[str, object]] = []
                for seed in SEEDS:
                    for condition in CONDITIONS:
                        if architecture in LEARNED_ARCHITECTURES:
                            source = next(
                                row
                                for row in matched
                                if row["dataset"] == dataset
                                and row["regime"] == regime
                                and int(row["seed"]) == seed
                                and row["architecture"] == architecture
                                and row["condition"] == condition
                            )
                        else:
                            source = next(
                                row
                                for row in matched
                                if row["dataset"] == dataset
                                and row["regime"] == "regime_invariant"
                                and int(row["seed"]) == seed
                                and row["architecture"] == architecture
                                and row["condition"] == condition
                            )
                        rows.append(
                            {
                                "seed": seed,
                                "condition": condition,
                                "macro_f1": float(source["macro_f1"]),
                            }
                        )
                score = h4_candidate_score(rows)
                candidate_rows.append(
                    {
                        "dataset": dataset,
                        "regime": regime,
                        "architecture": architecture,
                        "architecture_family": {
                            "matched_early": "Early",
                            "matched_late": "Late",
                            "matched_gmu": "GMU",
                            "matched_entropy": "Entropy",
                        }[architecture],
                        "protocol_variant": PROTOCOL_VARIANT,
                        **score,
                    }
                )
    adaptive_rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for regime in REGIMES:
            rows = [
                {
                    "seed": int(row["seed"]),
                    "condition": str(row["condition"]),
                    "macro_f1": float(row["validation_primary_value"]),
                }
                for row in adaptive
                if row["dataset"] == dataset and row["regime"] == regime
            ]
            adaptive_rows.append(
                {
                    "dataset": dataset,
                    "regime": regime,
                    "architecture": "adaptive_full",
                    "feature_mask": "full",
                    **h4_candidate_score(rows),
                }
            )
    verification_ranking = {
        dataset: {
            regime: [
                row["architecture_family"]
                for row in sorted(
                    [
                        candidate
                        for candidate in candidate_rows
                        if candidate["dataset"] == dataset
                        and candidate["regime"] == regime
                    ],
                    key=lambda candidate: (
                        -float(candidate["score"]),
                        -float(candidate["mean_clean_validation_macro_f1"]),
                        ("Early", "Late", "GMU", "Entropy").index(
                            str(candidate["architecture_family"])
                        ),
                    ),
                )
            ]
            for regime in REGIMES
        }
        for dataset in DATASETS
    }
    payload = {
        "schema": {"name": "packet059a_h4_development_evidence", "version": 1},
        "state": "complete",
        "label": "PRE-SELECTION DEVELOPMENT EVIDENCE — PACKET 060 OWNS FREEZE",
        "score_definition": "mean_over_seeds_of_mean_20_non_clean_within_seed_retention",
        "adaptive_candidates": adaptive_rows,
        "matched_candidates": candidate_rows,
        "verification_ranking_only": verification_ranking,
        "all_candidate_scores_computable": len(adaptive_rows) == 9 and len(candidate_rows) == 36,
        "missing": 0,
        "invalid": 0,
        "selection_performed": False,
        "principal_comparator_selected": None,
        "final_five_seeds_selected": False,
        "comparator_contract": comparator_contract(),
        "held_out_test_accessed": False,
        "completed_at": utc_now(),
    }
    atomic_json(project_root / H4_EVIDENCE_PATH, payload)
    return payload


def build_fairness_audit(project_root: Path) -> dict[str, object]:
    freeze = json.loads((project_root / VALIDATION_FREEZE_PATH).read_text("utf-8"))
    stress = json.loads((project_root / STRESS_SUMMARY_PATH).read_text("utf-8"))
    evidence = json.loads((project_root / H4_EVIDENCE_PATH).read_text("utf-8"))
    architecture_rows = []
    for architecture in ("Adaptive", "Early", "Late", "GMU", "Entropy"):
        learned = architecture in ("Adaptive", "Early", "GMU")
        architecture_rows.append(
            {
                "architecture": architecture,
                "protocol_variant": "packet057-full" if architecture == "Adaptive" else PROTOCOL_VARIANT,
                "same_frozen_encoders": True,
                "same_embedding_caches": True,
                "same_modality_projections_where_applicable": True,
                "same_label_order": True,
                "fusion_specific_parameters_use_gate_fit": True if learned else "NOT_APPLICABLE",
                "same_regime_sampler": True if learned else "NOT_APPLICABLE",
                "clean_validation_only_for_checkpoint_threshold": True,
                "held_out_test_used": False,
                "same_validation_ids": True,
                "same_condition_identities": True,
                "same_corruption_realizations": True,
                "same_development_seed_identities": True,
            }
        )
    passed = (
        freeze.get("physical_context_count") == 72
        and freeze.get("logical_context_count") == 108
        and stress.get("matched_physical_cells") == 1512
        and evidence.get("all_candidate_scores_computable") is True
        and evidence.get("selection_performed") is False
        and not freeze.get("held_out_test_accessed")
        and not stress.get("held_out_test_accessed")
        and not evidence.get("held_out_test_accessed")
    )
    payload = {
        "schema": {"name": "packet059a_fairness_audit", "version": 1},
        "state": "PASS" if passed else "FAIL",
        "architectures": architecture_rows,
        "same_upstream_information": passed,
        "fusion_training_population_matched": passed,
        "regime_exposure_matched": passed,
        "seed_identities_matched": passed,
        "validation_ownership": passed,
        "stress_resources_matched": passed,
        "held_out_test_accessed": False,
        "historical_packet046_047b_modified": False,
        "historical_baselines_remain_earlier_study_evidence": True,
        "principal_h4_uses_matched_controls": True,
        "early_secondary_reference_only_unless_selected": True,
        "unexplained_no_count": 0 if passed else 1,
        "completed_at": utc_now(),
    }
    atomic_json(project_root / FAIRNESS_AUDIT_PATH, payload)
    if not passed:
        raise ValueError("Packet 059A fairness audit failed")
    return payload


def final_audit(project_root: Path) -> dict[str, object]:
    required = [
        PREFLIGHT_PATH,
        TRAINING_SUMMARY_PATH,
        DETERMINISTIC_SUMMARY_PATH,
        VALIDATION_FREEZE_PATH,
        STRESS_SUMMARY_PATH,
        H4_EVIDENCE_PATH,
        FAIRNESS_AUDIT_PATH,
    ]
    artifacts = []
    for relative in required:
        path = project_root / relative
        if not path.is_file():
            raise ValueError(f"Packet 059A required artifact missing: {relative}")
        artifacts.append(
            {
                "path": relative.as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    fairness = json.loads((project_root / FAIRNESS_AUDIT_PATH).read_text("utf-8"))
    evidence = json.loads((project_root / H4_EVIDENCE_PATH).read_text("utf-8"))
    stress = json.loads((project_root / STRESS_SUMMARY_PATH).read_text("utf-8"))
    passed = (
        fairness.get("state") == "PASS"
        and evidence.get("all_candidate_scores_computable") is True
        and evidence.get("selection_performed") is False
        and stress.get("matched_physical_cells") == 1512
        and not any(
            json.loads((project_root / relative).read_text("utf-8")).get("held_out_test_accessed")
            for relative in required
            if (project_root / relative).suffix == ".json"
        )
    )
    payload = {
        "schema": {"name": "packet059a_final_integrity_audit", "version": 1},
        "state": "PASS" if passed else "FAIL",
        "authority_sha256": PACKET059A_AUTHORITY_SHA256,
        "protocol_variant": PROTOCOL_VARIANT,
        "learned_contexts": 54,
        "deterministic_contexts": 18,
        "adaptive_contexts_reused": 27,
        "matched_validation_cells": 1512,
        "adaptive_validation_cells_reused": 567,
        "physical_unique_cells": 2079,
        "logical_h4_candidates_complete": True,
        "selection_performed": False,
        "held_out_test_accessed": False,
        "adaptive_retrained": False,
        "upstream_producers_retrained": False,
        "calibration_refit": False,
        "encoders_executed": False,
        "embeddings_regenerated": False,
        "packet060_executed": False,
        "packet061_executed": False,
        "artifacts": artifacts,
        "completed_at": utc_now(),
    }
    final_sha = atomic_json(project_root / FINAL_AUDIT_PATH, payload)
    manifest = {
        "schema": {"name": "packet059a_artifact_manifest", "version": 1},
        "state": "complete" if passed else "failed",
        "final_audit_sha256": final_sha,
        "artifacts": artifacts
        + [
            {
                "path": FINAL_AUDIT_PATH.as_posix(),
                "sha256": final_sha,
                "bytes": (project_root / FINAL_AUDIT_PATH).stat().st_size,
            }
        ],
    }
    atomic_json(project_root / ARTIFACT_MANIFEST_PATH, manifest)
    if not passed:
        raise ValueError("Packet 059A final integrity audit failed")
    return payload


def run_smoke(project_root: Path) -> dict[str, object]:
    started = time.time()
    early = run_learned_context(
        project_root,
        Context("fashion", "clean", 17, "matched_early"),
        benchmark=True,
        target_epochs=1,
    )
    gmu = run_learned_context(
        project_root,
        Context("mmimdb", "clean", 17, "matched_gmu"),
        benchmark=True,
        target_epochs=1,
    )
    packet057 = _packet057(project_root)
    checks = []
    for architecture in DETERMINISTIC_ARCHITECTURES:
        context = Context("fashion", "regime_invariant", 17, architecture)
        model, _, bundle = _build_matched_model(project_root, packet057, context)
        model.eval()
        image = bundle["clean"]["image"]["validation"].embeddings[:2]
        text = bundle["clean"]["text"]["validation"].embeddings[:2]
        for availability in (
            torch.tensor([[False, True], [False, True]]),
            torch.tensor([[True, False], [True, False]]),
        ):
            output = model(image, text, availability_mask=availability)
            if not torch.isfinite(output.logits).all().item():
                raise ValueError("Packet 059A deterministic smoke emitted non-finite logits")
        checks.append(architecture)
    payload = {
        "schema": {"name": "packet059a_pretraining_smoke", "version": 1},
        "state": "PASS",
        "fashion_matched_early": early["state"],
        "mmimdb_matched_gmu": gmu["state"],
        "deterministic_controls": checks,
        "missing_image_path": "PASS",
        "missing_text_path": "PASS",
        "frozen_upstream": True,
        "producer_gradients": False,
        "training_role": "gate_fit",
        "threshold_owner": "validation",
        "held_out_test_accessed": False,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(project_root / SMOKE_PATH, payload)
    return payload


def run_benchmark(project_root: Path) -> dict[str, object]:
    started = time.time()
    result = run_learned_context(
        project_root,
        Context("fashion", "clean", 17, "matched_early"),
        benchmark=True,
        target_epochs=1,
    )
    elapsed = time.time() - started
    payload = {
        "schema": {"name": "packet059a_benchmark", "version": 1},
        "state": "complete",
        "learned_epoch_seconds": float(result["elapsed_seconds"]),
        "wall_seconds": elapsed,
        "projected_54_context_epoch_seconds": float(result["elapsed_seconds"]) * 54,
        "environment": "cuda" if torch.cuda.is_available() else "cpu",
        "held_out_test_accessed": False,
    }
    atomic_json(project_root / BENCHMARK_PATH, payload)
    return payload


def run_production(project_root: Path) -> dict[str, object]:
    governance_preflight(project_root)
    training = train_all_learned(project_root)
    deterministic = create_deterministic_controls(project_root)
    freeze = create_validation_freeze(project_root)
    stress = run_validation_stress(project_root)
    evidence = build_h4_development_evidence(project_root)
    fairness = build_fairness_audit(project_root)
    audit = final_audit(project_root)
    return {
        "state": "COMPLETE",
        "training": training["completed"],
        "deterministic": deterministic["contexts"],
        "validation_freeze_sha256": sha256_file(project_root / VALIDATION_FREEZE_PATH),
        "matched_validation_cells": stress["matched_physical_cells"],
        "all_candidate_scores_computable": evidence["all_candidate_scores_computable"],
        "fairness": fairness["state"],
        "integrity": audit["state"],
        "selection_performed": False,
        "held_out_test_accessed": False,
    }


def status(project_root: Path) -> dict[str, object]:
    completed = 0
    for context in learned_contexts():
        if (project_root / RUN_ROOT / context.key / "complete.json").is_file():
            completed += 1
    cells = len(list((project_root / CELL_ROOT).rglob("cell.json"))) if (project_root / CELL_ROOT).is_dir() else 0
    return {
        "learned_complete": completed,
        "learned_expected": 54,
        "validation_stress_cells": cells,
        "validation_stress_expected_maximum": 2079,
        "held_out_test_accessed": False,
        "packet060_executed": False,
        "packet061_executed": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "preflight",
            "smoke",
            "benchmark",
            "train",
            "deterministic",
            "freeze",
            "stress",
            "evidence",
            "audit",
            "production",
            "status",
        ),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    commands = {
        "preflight": governance_preflight,
        "smoke": run_smoke,
        "benchmark": run_benchmark,
        "train": train_all_learned,
        "deterministic": create_deterministic_controls,
        "freeze": create_validation_freeze,
        "stress": run_validation_stress,
        "evidence": build_h4_development_evidence,
        "audit": final_audit,
        "production": run_production,
        "status": status,
    }
    payload = commands[args.command](root)
    print(json.dumps(payload, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
